"""Deterministic FTA -Infinity quality & physics gate (VFX-AX-01..10)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from vfx_studio.contracts import ERR_FTA_NEGATIVE_INFINITY_VETO, FtaGateResult
from vfx_studio.io_nvcodec import VideoProbe, probe_media


class FtaVetoError(RuntimeError):
    """Raised when deterministic FTA gate vetoes a phase commit with -Infinity."""

    def __init__(self, result: FtaGateResult) -> None:
        self.result = result
        self.error_token = ERR_FTA_NEGATIVE_INFINITY_VETO
        super().__init__(f"{ERR_FTA_NEGATIVE_INFINITY_VETO}: {result.veto_reason}")


def check_temporal_flicker(
    prev_luma: torch.Tensor,
    curr_luma: torch.Tensor,
    max_jump: float = 12.0,
) -> tuple[bool, float]:
    """Check frame-to-frame mean luma jump on 0..255 scale (VFX-AX-07)."""
    p = prev_luma.to(torch.float32)
    c = curr_luma.to(torch.float32)
    if p.max().item() <= 1.01 and c.max().item() <= 1.01:
        p = p * 255.0
        c = c * 255.0
    jump = float((c.mean() - p.mean()).abs().item())
    return (jump <= max_jump), jump


def _veto(rule_code: str, reason: str, metrics: dict[str, Any]) -> FtaGateResult:
    return FtaGateResult(
        passed=False,
        score=float("-inf"),
        veto_token=ERR_FTA_NEGATIVE_INFINITY_VETO,
        veto_reason=f"{rule_code}: {reason}",
        metrics=metrics,
    )


def evaluate_fta_gate(
    sample_frames: list[torch.Tensor] | None = None,
    media_path: str | Path | None = None,
    probe: VideoProbe | None = None,
    expected_resolution: tuple[int, int] | None = None,
    expected_fps: float | None = None,
    max_occluder_disp_px: float | None = None,
    max_warp_px: float = 0.0,
    coupled_specular_roll_enabled: bool = True,
    hf_laplacian_ratio: float | None = None,
    max_temporal_luma_jump: float | None = None,
    splice_seam_luma_jump: float | None = None,
    splice_hf_mtf_ratio: float | None = None,
    align_residual_px: float | None = None,
    boundary_halo_dip: float | None = None,
    audio_clicks: int | None = None,
    true_peak_dbtp: float | None = None,
    av_drift_ms: float | None = None,
    silence_dropouts: int | None = None,
    integrated_lufs: float | None = None,
    require_bt709_tv: bool = True,
    mtf_tolerance: float = 0.22,
) -> FtaGateResult:
    """Evaluate all active FTA -Infinity predicates and return FtaGateResult."""
    metrics: dict[str, Any] = {}

    # 1. NaN / Inf check across any supplied tensors.
    if sample_frames:
        for i, fr in enumerate(sample_frames):
            if not bool(torch.isfinite(fr).all().item()):
                return _veto("NAN_INF_DETECTED", f"non-finite pixels in frame index {i}", metrics)
        metrics["checked_frames"] = len(sample_frames)
        # Compute temporal jump from sample frames if not provided explicitly.
        if max_temporal_luma_jump is None and len(sample_frames) >= 2:
            worst = 0.0
            for i in range(1, len(sample_frames)):
                prev = sample_frames[i - 1]
                curr = sample_frames[i]
                py = 0.2126 * prev[0] + 0.7152 * prev[1] + 0.0722 * prev[2] if prev.ndim == 3 and prev.shape[0] == 3 else prev
                cy = 0.2126 * curr[0] + 0.7152 * curr[1] + 0.0722 * curr[2] if curr.ndim == 3 and curr.shape[0] == 3 else curr
                _, j = check_temporal_flicker(py, cy, max_jump=12.0)
                if j > worst:
                    worst = j
            max_temporal_luma_jump = worst

    # 2. Container & BT.709/TV colorimetry check via ffprobe (VFX-AX-02).
    if probe is None and media_path is not None and Path(media_path).suffix.lower() in (".mp4", ".mov", ".mkv"):
        probe = probe_media(media_path)
    if probe is not None:
        metrics["ffprobe"] = {
            "codec_name": probe.codec_name,
            "width": probe.width,
            "height": probe.height,
            "fps": round(probe.fps, 3),
            "nb_frames": probe.nb_frames,
            "pix_fmt": probe.pix_fmt,
            "color_space": probe.color_space,
            "color_primaries": probe.color_primaries,
            "color_transfer": probe.color_transfer,
            "color_range": probe.color_range,
        }
        if probe.nb_frames <= 0:
            return _veto("EMPTY_VIDEO_STREAM", f"nb_frames={probe.nb_frames}", metrics)
        if expected_resolution is not None and (probe.width, probe.height) != tuple(expected_resolution):
            return _veto(
                "RESOLUTION_MISMATCH",
                f"got {(probe.width, probe.height)} expected {tuple(expected_resolution)}",
                metrics,
            )
        if expected_fps is not None and abs(probe.fps - expected_fps) > 0.5:
            return _veto("FPS_MISMATCH", f"got {probe.fps:.2f} expected {expected_fps:.2f}", metrics)
        if require_bt709_tv:
            if (
                probe.color_space != "bt709"
                or probe.color_primaries != "bt709"
                or probe.color_transfer != "bt709"
                or probe.color_range != "tv"
            ):
                return _veto(
                    "VFX_AX_02_RANGE_MATRIX_VETO",
                    f"color=({probe.color_space}/{probe.color_primaries}/{probe.color_transfer}/{probe.color_range}) "
                    "must be (bt709/bt709/bt709/tv)",
                    metrics,
                )

    # 3. Foreground occluder holdout zero-tear law (VFX-AX-04).
    if max_occluder_disp_px is not None:
        metrics["max_occluder_disp_px"] = round(float(max_occluder_disp_px), 5)
        if not math.isfinite(max_occluder_disp_px) or max_occluder_disp_px > 0.25:
            return _veto(
                "VFX_AX_04_OCCLUDER_TEAR_VETO",
                f"max_occluder_disp_px={max_occluder_disp_px:.4f} > 0.25 px",
                metrics,
            )

    # 4. Coupled surface-normal specular roll law (VFX-AX-05).
    metrics["max_warp_px"] = round(float(max_warp_px), 4)
    metrics["coupled_specular_roll_enabled"] = bool(coupled_specular_roll_enabled)
    if max_warp_px > 2.0 and not coupled_specular_roll_enabled:
        return _veto(
            "VFX_AX_05_FLAT_WARP_VETO",
            f"max_warp_px={max_warp_px:.2f} > 2.0 px with coupled specular roll disabled",
            metrics,
        )

    # 5. MTF / grain high-frequency parity law (VFX-AX-06).
    if hf_laplacian_ratio is not None:
        metrics["hf_laplacian_ratio"] = round(float(hf_laplacian_ratio), 4)
        if not math.isfinite(hf_laplacian_ratio) or abs(hf_laplacian_ratio - 1.0) > mtf_tolerance:
            return _veto(
                "VFX_AX_06_MTF_GRAIN_MISMATCH_VETO",
                f"hf_laplacian_ratio={hf_laplacian_ratio:.4f} outside [{1.0 - mtf_tolerance:.2f}, {1.0 + mtf_tolerance:.2f}]",
                metrics,
            )

    # 6. Temporal flicker law (VFX-AX-07).
    if max_temporal_luma_jump is not None:
        metrics["max_temporal_luma_jump"] = round(float(max_temporal_luma_jump), 4)
        if not math.isfinite(max_temporal_luma_jump) or max_temporal_luma_jump > 12.0:
            return _veto(
                "VFX_AX_07_TEMPORAL_FLICKER_VETO",
                f"max_temporal_luma_jump={max_temporal_luma_jump:.2f} > 12.0",
                metrics,
            )

    # 7. Linear-light splice seam & dark-halo checks (VFX-AX-01, VFX-AX-10).
    if boundary_halo_dip is not None:
        metrics["boundary_halo_dip"] = round(float(boundary_halo_dip), 4)
        if not math.isfinite(boundary_halo_dip) or boundary_halo_dip > 12.0:
            return _veto(
                "VFX_AX_01_SRGB_BLEND_VETO",
                f"boundary_halo_dip={boundary_halo_dip:.2f} > 12.0 (dark sRGB halo ring detected)",
                metrics,
            )

    if splice_seam_luma_jump is not None:
        metrics["splice_seam_luma_jump"] = round(float(splice_seam_luma_jump), 4)
        if not math.isfinite(splice_seam_luma_jump) or splice_seam_luma_jump > 8.0:
            return _veto(
                "VFX_AX_10_SPLICE_SEAM_VETO",
                f"splice_seam_luma_jump={splice_seam_luma_jump:.2f} > 8.0",
                metrics,
            )

    if splice_hf_mtf_ratio is not None:
        metrics["splice_hf_mtf_ratio"] = round(float(splice_hf_mtf_ratio), 4)
        if not math.isfinite(splice_hf_mtf_ratio) or not (0.78 <= splice_hf_mtf_ratio <= 1.22):
            return _veto(
                "VFX_AX_10_SPLICE_SEAM_VETO",
                f"splice_hf_mtf_ratio={splice_hf_mtf_ratio:.4f} outside [0.78, 1.22]",
                metrics,
            )

    if align_residual_px is not None:
        metrics["align_residual_px"] = round(float(align_residual_px), 4)
        if not math.isfinite(align_residual_px) or align_residual_px > 2.0:
            return _veto(
                "VFX_AX_10_SPLICE_SEAM_VETO",
                f"align_residual_px={align_residual_px:.3f} > 2.0 px",
                metrics,
            )

    # 8. Audio mastering & transient sync checks (VFX-AX-08).
    if audio_clicks is not None:
        metrics["audio_clicks"] = int(audio_clicks)
        if int(audio_clicks) > 0:
            return _veto(
                "VFX_AX_08_AUDIO_SEAM_VETO",
                f"audio_clicks={int(audio_clicks)} > 0",
                metrics,
            )

    if true_peak_dbtp is not None:
        metrics["true_peak_dbtp"] = round(float(true_peak_dbtp), 3)
        if not math.isfinite(true_peak_dbtp) or float(true_peak_dbtp) > -1.0:
            return _veto(
                "VFX_AX_08_AUDIO_SEAM_VETO",
                f"true_peak_dbtp={true_peak_dbtp:.2f} dBTP > -1.0 dBTP",
                metrics,
            )

    if av_drift_ms is not None:
        metrics["av_drift_ms"] = round(float(av_drift_ms), 3)
        if not math.isfinite(av_drift_ms) or abs(float(av_drift_ms)) > 25.0:
            return _veto(
                "VFX_AX_08_AUDIO_SEAM_VETO",
                f"av_drift_ms={av_drift_ms:.2f} ms > 25.0 ms",
                metrics,
            )

    if silence_dropouts is not None:
        metrics["silence_dropouts"] = int(silence_dropouts)
        if int(silence_dropouts) > 0:
            return _veto(
                "VFX_AX_08_AUDIO_SEAM_VETO",
                f"silence_dropouts={int(silence_dropouts)} > 0 (dead-vacuum dropout)",
                metrics,
            )

    if integrated_lufs is not None:
        metrics["integrated_lufs"] = round(float(integrated_lufs), 3)
        if not math.isfinite(integrated_lufs):
            return _veto(
                "VFX_AX_08_AUDIO_SEAM_VETO",
                f"integrated_lufs non-finite ({integrated_lufs})",
                metrics,
            )

    # Composite finite quality score in (0, 100] rewarding tight MTF, zero seam, smooth temporal luma.
    score = 100.0
    if hf_laplacian_ratio is not None:
        score -= min(25.0, abs(hf_laplacian_ratio - 1.0) * 60.0)
    if max_temporal_luma_jump is not None:
        score -= min(20.0, max_temporal_luma_jump * 1.2)
    if splice_seam_luma_jump is not None:
        score -= min(20.0, splice_seam_luma_jump * 1.5)
    if splice_hf_mtf_ratio is not None:
        score -= min(20.0, abs(splice_hf_mtf_ratio - 1.0) * 50.0)
    if align_residual_px is not None:
        score -= min(10.0, align_residual_px * 3.0)
    if boundary_halo_dip is not None:
        score -= min(15.0, boundary_halo_dip * 0.8)
    if integrated_lufs is not None:
        score -= min(15.0, abs(integrated_lufs - (-16.0)) * 2.0)

    return FtaGateResult(
        passed=True,
        score=round(max(0.1, score), 4),
        veto_token=None,
        veto_reason=None,
        metrics=metrics,
    )

"""100% GPU-resident PyTorch CUDA smartphone/camera sensor finishing engine (AGVFX-AX-09).

Drop-in RTX 4080 replacement for CPU `realize_gpu.py` using O(1) host-RAM
streaming via `NvdecReader` + `NvencWriter` (bt709/tv, -an, +faststart, comment preserved).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vfx_studio.contracts import DEFAULT_VRAM_CEILING_MB, MAX_POST_FLUSH_VRAM_MB
from vfx_studio.io_nvcodec import NvdecReader, NvencWriter, probe_media
from vfx_studio.kernels import gaussian_blur_chw
from vfx_studio.vram_lease import DEFAULT_GPU_LOCK_PATH, VramPhaseLease, gpu_mutex, peak_rss_mb


def _probe_comment_tag(src: Path) -> str:
    try:
        pr = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format_tags=comment",
                "-of",
                "default=nw=1:nk=1",
                str(src),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return (pr.stdout or "").strip()
    except OSError:
        return ""


def _rgb_to_hsv_gpu(rgb_255: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert CHW RGB [0..255] float32 to OpenCV-compatible HSV (H [0..180], S [0..255], V [0..255])."""
    r, g, b = rgb_255[0], rgb_255[1], rgb_255[2]
    v = torch.maximum(torch.maximum(r, g), b)
    mn = torch.minimum(torch.minimum(r, g), b)
    delta = v - mn
    s = torch.where(v > 1e-6, (delta * 255.0) / v.clamp_min(1e-6), torch.zeros_like(v))
    inv_d = 1.0 / delta.clamp_min(1e-6)
    h_r = 60.0 * ((g - b) * inv_d)
    h_g = 60.0 * (2.0 + (b - r) * inv_d)
    h_b = 60.0 * (4.0 + (r - g) * inv_d)
    h = torch.where(v == r, h_r, torch.where(v == g, h_g, h_b))
    h = torch.where(delta <= 1e-6, torch.zeros_like(h), h)
    h = torch.where(h < 0.0, h + 360.0, h)
    return h * 0.5, s, v


def _hsv_to_rgb_gpu(h_half: torch.Tensor, s_255: torch.Tensor, v_255: torch.Tensor) -> torch.Tensor:
    """Convert HSV (H [0..180], S [0..255], V [0..255]) float32 back to CHW RGB [0..255]."""
    h_deg = torch.remainder(h_half * 2.0, 360.0)
    s = (s_255 * (1.0 / 255.0)).clamp(0.0, 1.0)
    c = v_255 * s
    h6 = h_deg * (1.0 / 60.0)
    x = c * (1.0 - torch.abs(torch.remainder(h6, 2.0) - 1.0))
    m = v_255 - c
    hi = h6.to(torch.int64) % 6
    z = torch.zeros_like(c)
    r = torch.where(hi == 0, c, torch.where(hi == 1, x, torch.where(hi == 4, x, torch.where(hi == 5, c, z))))
    g = torch.where(hi == 0, x, torch.where(hi == 1, c, torch.where(hi == 2, c, torch.where(hi == 3, x, z))))
    b = torch.where(hi == 2, x, torch.where(hi == 3, c, torch.where(hi == 4, c, torch.where(hi == 5, x, z))))
    return torch.stack([r + m, g + m, b + m], dim=0)


def _measure_input_stats_gpu(
    src: Path,
    nframes: int,
    fps: float,
    width: int,
    height: int,
    device: torch.device,
) -> tuple[float, float]:
    """Sample up to 12 frames using hardware-decoded NVDEC select filter to measure HSV S and clip_lo %."""
    probe = probe_media(src)
    n_samples = min(12, max(2, nframes))
    step = max(1, (max(1, nframes) - 1) // max(1, n_samples - 1))
    src_range = "tv" if probe.color_range in ("tv", "unknown", "") else "pc"
    src_matrix = "bt709" if probe.color_space in ("bt709", "unknown", "") else probe.color_space
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        str(src),
        "-vf",
        (
            f"select=not(mod(n\\,{step})),"
            f"scale=in_color_matrix={src_matrix}:in_range={src_range}:out_range=full:flags=bilinear,"
            f"format=rgb24"
        ),
        "-vsync",
        "vfr",
        "-frames:v",
        str(n_samples),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = width * height * 3
    s_vals: list[float] = []
    lo_vals: list[float] = []
    if proc.returncode == 0 and frame_bytes > 0 and len(proc.stdout) >= frame_bytes:
        got = len(proc.stdout) // frame_bytes
        for k in range(got):
            chunk = proc.stdout[k * frame_bytes : (k + 1) * frame_bytes]
            arr = np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy()
            rgb = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(2, 0, 1)
            _, s, _ = _rgb_to_hsv_gpu(rgb)
            gray = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).round()
            s_vals.append(float(s.mean().item()))
            lo_vals.append(float((gray <= 10.0).to(torch.float32).mean().item()) * 100.0)
            del rgb, s, gray
    else:
        with NvdecReader(src, device=device, enable_nvdec=True, max_frames=min(12, max(1, nframes))) as reader:
            for fr in reader.iter_frames(as_float=False, chw=True):
                rgb = fr.to(dtype=torch.float32)
                _, s, _ = _rgb_to_hsv_gpu(rgb)
                gray = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).round()
                s_vals.append(float(s.mean().item()))
                lo_vals.append(float((gray <= 10.0).to(torch.float32).mean().item()) * 100.0)
                del fr, rgb, s, gray

    in_sat = float(np.mean(s_vals)) if s_vals else 95.0
    in_lo = float(np.mean(lo_vals)) if lo_vals else 4.0
    return in_sat, in_lo


def _realize_frame_gpu(
    fr_u8: torch.Tensor,
    prev_f: torch.Tensor | None,
    t: float,
    ph: np.ndarray,
    handheld_px: float,
    zoom: float,
    base_x: torch.Tensor,
    base_y: torch.Tensor,
    inv_wm1: float,
    inv_hm1: float,
    cx_norm_base: float,
    cy_norm_base: float,
    in_sat: float,
    sat_scale: float,
    eff_lift: float,
    toe_only: bool,
    soften: float,
    ca: float,
    grain_std: float,
    cuda_gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process a single frame inside an isolated scope so all intermediates free immediately."""
    f = fr_u8.to(dtype=torch.float32)
    _, h, w = f.shape

    # 1. Organic multi-harmonic handheld breathing drift & micro-roll.
    if handheld_px > 0.0:
        dx = handheld_px * (
            0.52 * math.sin(2.0 * math.pi * 0.27 * t + ph[0])
            + 0.30 * math.sin(2.0 * math.pi * 0.61 * t + ph[1])
            + 0.18 * math.sin(2.0 * math.pi * 1.37 * t + ph[2])
        )
        dy = handheld_px * (
            0.55 * math.sin(2.0 * math.pi * 0.23 * t + ph[3])
            + 0.28 * math.sin(2.0 * math.pi * 0.73 * t + ph[4])
            + 0.17 * math.sin(2.0 * math.pi * 1.53 * t + ph[5])
        )
        ang_deg = 0.28 * (
            0.65 * math.sin(2.0 * math.pi * 0.19 * t + ph[6])
            + 0.35 * math.sin(2.0 * math.pi * 0.53 * t + ph[7])
        )
        rad = math.radians(ang_deg)
        cos_a = math.cos(rad) / zoom
        sin_a = math.sin(rad) / zoom
        ux = base_x - dx
        uy = base_y - dy
        src_x = cos_a * ux - sin_a * uy
        src_y = sin_a * ux + cos_a * uy
        gx = src_x * inv_wm1 + cx_norm_base
        gy = src_y * inv_hm1 + cy_norm_base
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        f = F.grid_sample(
            f.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=True,
        ).squeeze(0)

    # 2. Subtle 1/60s moving-pixel shutter micro-blend.
    if prev_f is not None:
        diff = (f - prev_f).abs().mean(dim=0, keepdim=True)
        mot_alpha = ((diff - 6.0) * (1.0 / 35.0)).clamp(0.0, 0.18)
        f = f * (1.0 - mot_alpha) + prev_f * mot_alpha
    next_prev = f

    # 3. Warm-cast neutralization when in_sat > 88.0 + GPU RGB<->HSV saturation scaling.
    if in_sat > 88.0:
        f = torch.stack([f[0] * 0.972, f[1] * 1.005, f[2] * 1.032], dim=0)

    f_clamped = f.clamp(0.0, 255.0)
    h_ch, s_ch, v_ch = _rgb_to_hsv_gpu(f_clamped)
    s_ch = (s_ch * sat_scale).clamp(0.0, 255.0)
    f = _hsv_to_rgb_gpu(h_ch, s_ch, v_ch)

    # 4. Filmic toe-only lift OR full lift + highlight shoulder compression.
    if toe_only:
        f = f + eff_lift * torch.exp(-f.clamp(0.0, 255.0) * (1.0 / 34.0))
    else:
        f = eff_lift + f * ((255.0 - eff_lift) / 255.0)

    fn = (f * (1.0 / 255.0)).clamp(0.0, 1.0)
    fn = torch.where(fn > 0.86, 0.86 + (fn - 0.86) * 0.82, fn)
    f = fn * 255.0

    # 5. Optional 26mm optical MTF softness + continuous lateral CA.
    if soften > 0.0:
        soft = gaussian_blur_chw(f, sigma=0.42)
        f = (1.0 - soften) * f + soften * soft
        if ca > 0.0:
            r_shift = torch.empty_like(f[0])
            r_shift[:, 1:] = (1.0 - ca) * f[0, :, 1:] + ca * f[0, :, :-1]
            r_shift[:, 0] = f[0, :, 0]
            b_shift = torch.empty_like(f[2])
            b_shift[:, :-1] = (1.0 - ca) * f[2, :, :-1] + ca * f[2, :, 1:]
            b_shift[:, -1] = f[2, :, -1]
            f = torch.stack([r_shift, f[1], b_shift], dim=0)

    # 6. Luminance-adaptive fine CMOS ISO sensor micro-grain.
    if grain_std > 0.0:
        luma = (0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2]) * (1.0 / 255.0)
        w_map = (1.15 - 0.65 * luma).unsqueeze(0)
        l_noise = torch.randn((1, h, w), device=f.device, dtype=torch.float32, generator=cuda_gen) * grain_std
        c_small = (
            torch.randn((3, max(1, h // 2), max(1, w // 2)), device=f.device, dtype=torch.float32, generator=cuda_gen)
            * (grain_std * 0.35)
        )
        c_noise = F.interpolate(
            c_small.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(0)
        f = f + (l_noise + c_noise) * w_map

    # Send compact uint8 HWC to NVENC writer (4x less D2H copy).
    out_u8_hwc = f.clamp(0.0, 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    return out_u8_hwc, next_prev


def realize_video_gpu(
    src: str | Path,
    dst: str | Path,
    profile: str = "natural_phone",
    handheld_px: float = 4.2,
    sat_target: float = 76.0,
    grain_std: float = 2.6,
    shadow_lift: float = 12.0,
    soften: float = 0.28,
    toe_only: bool = False,
    qp: int = 15,
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Execute AGVFX-AX-09 optical sensor finishing strictly on GPU with O(1) host RAM."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_media(src_p)
    w, h = int(probe.width), int(probe.height)
    fps = float(probe.fps or 24.0)
    nframes = int(probe.nb_frames)
    dev = torch.device(device)

    seed = int(hashlib.sha256(src_p.name.encode("utf-8")).hexdigest()[:8], 16)
    rng_np = np.random.default_rng(seed)
    ph = rng_np.uniform(0.0, 2.0 * math.pi, size=10)
    src_comment = _probe_comment_tag(src_p)
    zoom = 1.036 if handheld_px > 0.0 else 1.0

    t0 = time.perf_counter()
    frames_written = 0

    with gpu_mutex(lock_path):
        with VramPhaseLease(
            phase_id="realize_gpu_ax09",
            ceiling_mb=DEFAULT_VRAM_CEILING_MB,
            post_flush_max_mb=MAX_POST_FLUSH_VRAM_MB,
            device=dev,
            lock_path=lock_path,
        ) as lease:
            in_sat, in_lo = _measure_input_stats_gpu(
                src_p, nframes=nframes, fps=fps, width=w, height=h, device=dev
            )
            sat_scale = float(np.clip(sat_target / max(in_sat, 1.0), 0.50, 0.96))
            eff_lift = shadow_lift * (1.35 if in_lo > 5.0 else (1.0 if in_lo > 2.0 else 0.55))

            cx = w * 0.5
            cy = h * 0.5
            inv_wm1 = 2.0 / max(w - 1, 1)
            inv_hm1 = 2.0 / max(h - 1, 1)
            base_x = torch.arange(w, device=dev, dtype=torch.float32).view(1, w) - cx
            base_y = torch.arange(h, device=dev, dtype=torch.float32).view(h, 1) - cy
            cx_norm_base = cx * inv_wm1 - 1.0
            cy_norm_base = cy * inv_hm1 - 1.0

            cuda_gen = torch.Generator(device=dev)
            cuda_gen.manual_seed(seed)
            ca = float(min(0.35, 0.35 * (soften / 0.28))) if (soften > 0.0 and profile == "natural_phone") else 0.0
            prev_f: torch.Tensor | None = None

            # 3-stage bounded pipeline (maxsize=2 -> <= 12.4 MB in flight, overlaps NVDEC / GPU / NVENC).
            sentinel: object = object()
            in_q: queue.Queue[Any] = queue.Queue(maxsize=2)
            out_q: queue.Queue[Any] = queue.Queue(maxsize=2)
            thread_errs: list[BaseException] = []
            stop_evt = threading.Event()

            def _reader_worker() -> None:
                try:
                    with NvdecReader(src_p, device="cpu", enable_nvdec=True) as reader:
                        for fr_cpu_hwc in reader.iter_frames(as_float=False, chw=False):
                            if stop_evt.is_set():
                                break
                            while not stop_evt.is_set():
                                try:
                                    in_q.put(fr_cpu_hwc, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                except BaseException as exc:
                    thread_errs.append(exc)
                    stop_evt.set()
                finally:
                    while True:
                        try:
                            in_q.put(sentinel, timeout=0.1)
                            break
                        except queue.Full:
                            if stop_evt.is_set():
                                break

            def _writer_worker() -> None:
                nonlocal frames_written
                try:
                    with NvencWriter(
                        dst_p,
                        width=w,
                        height=h,
                        fps=fps,
                        qp=int(qp),
                        preset="p5",
                        enable_nvenc=True,
                        metadata_comment=src_comment or None,
                    ) as writer:
                        while True:
                            item = out_q.get()
                            if item is sentinel:
                                break
                            writer.write_frame(item)
                            frames_written += 1
                            del item
                except BaseException as exc:
                    thread_errs.append(exc)
                    stop_evt.set()

            rt = threading.Thread(target=_reader_worker, daemon=True)
            wt = threading.Thread(target=_writer_worker, daemon=True)
            rt.start()
            wt.start()
            try:
                i = 0
                while True:
                    item = in_q.get()
                    if item is sentinel:
                        break
                    fr_u8 = item.to(device=dev, non_blocking=False).permute(2, 0, 1).contiguous()
                    del item
                    out_u8_hwc, prev_f = _realize_frame_gpu(
                        fr_u8=fr_u8,
                        prev_f=prev_f,
                        t=float(i) / fps,
                        ph=ph,
                        handheld_px=handheld_px,
                        zoom=zoom,
                        base_x=base_x,
                        base_y=base_y,
                        inv_wm1=inv_wm1,
                        inv_hm1=inv_hm1,
                        cx_norm_base=cx_norm_base,
                        cy_norm_base=cy_norm_base,
                        in_sat=in_sat,
                        sat_scale=sat_scale,
                        eff_lift=eff_lift,
                        toe_only=toe_only,
                        soften=soften,
                        ca=ca,
                        grain_std=grain_std,
                        cuda_gen=cuda_gen,
                    )
                    out_cpu = out_u8_hwc.cpu()
                    del fr_u8, out_u8_hwc
                    while not stop_evt.is_set():
                        try:
                            out_q.put(out_cpu, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    del out_cpu
                    if stop_evt.is_set():
                        break
                    i += 1
            finally:
                try:
                    out_q.put(sentinel, timeout=1.0)
                except queue.Full:
                    pass
                rt.join(timeout=15.0)
                wt.join(timeout=30.0)
            if thread_errs:
                raise thread_errs[0]

            del prev_f, base_x, base_y, cuda_gen
            lease.check_ceiling()

        vram_peak_mb = lease.telemetry.peak_mb
        vram_post_flush_mb = lease.telemetry.post_flush_mb

    arch_sidecar = src_p.with_suffix(".arch_receipt.json")
    if arch_sidecar.is_file():
        shutil.copy2(arch_sidecar, dst_p.with_suffix(".arch_receipt.json"))

    elapsed = time.perf_counter() - t0
    out_fps = frames_written / max(elapsed, 1e-6)
    out_probe = probe_media(dst_p)
    return {
        "ok": True,
        "engine": "realize_gpu_cuda_ax09",
        "src": str(src_p),
        "dst": str(dst_p),
        "profile": profile,
        "frames": frames_written,
        "elapsed_sec": round(elapsed, 3),
        "fps": round(out_fps, 2),
        "in_sat": round(in_sat, 2),
        "sat_scale": round(sat_scale, 3),
        "in_lo_pct": round(in_lo, 2),
        "eff_lift": round(eff_lift, 2),
        "handheld_px": handheld_px,
        "grain_std": grain_std,
        "shadow_lift": shadow_lift,
        "soften": soften,
        "toe_only": bool(toe_only),
        "qp": int(qp),
        "has_audio": out_probe.has_audio,
        "color": f"{out_probe.color_space}/{out_probe.color_primaries}/{out_probe.color_transfer}/{out_probe.color_range}",
        "comment_preserved": bool(src_comment),
        "vram_peak_mb": round(vram_peak_mb, 2),
        "vram_post_flush_mb": round(vram_post_flush_mb, 2),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RTX 4080 GPU-resident AGVFX-AX-09 optical finishing engine")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--profile", default="natural_phone")
    ap.add_argument("--handheld-px", type=float, default=4.2)
    ap.add_argument("--sat-target", type=float, default=76.0)
    ap.add_argument("--grain-std", type=float, default=2.6)
    ap.add_argument("--shadow-lift", type=float, default=12.0)
    ap.add_argument("--soften", type=float, default=0.28)
    ap.add_argument("--toe-only", action="store_true")
    ap.add_argument("--qp", type=int, default=15)
    ap.add_argument("--report-json", type=Path, default=None)
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    res = realize_video_gpu(
        src=args.src,
        dst=args.dst,
        profile=args.profile,
        handheld_px=args.handheld_px,
        sat_target=args.sat_target,
        grain_std=args.grain_std,
        shadow_lift=args.shadow_lift,
        soften=args.soften,
        toe_only=args.toe_only,
        qp=args.qp,
    )
    payload = json.dumps(res, indent=2)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

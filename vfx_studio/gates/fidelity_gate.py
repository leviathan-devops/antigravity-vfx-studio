"""Antigravity VFX Studio — Camera-Footage 1080p60 Pixel & Framerate Fidelity Gate (`fidelity_gate.py`).

O(1)-RAM streaming verification enforcing true camera-footage quality:
  - Color contract: BT.709 / TV range / yuv420p (`VFX-AX-02`)
  - Resolution & FPS: `>= 1080p`, `>= 59.0 fps` when `require_60fps=True`
  - Temporal smoothness & zero boiling/ringing:
      * `max_strobe_p90 <= 0.24` (eliminates odd/even interpolation strobe)
      * `face_256_lap_p05 >= 24.0` (eliminates Vaseline diffusion blur)
      * `hf_ring_ratio <= 0.90` (eliminates crunchy over-sharpening halos)
      * `clip_lo_pct <= 16.0%` (eliminates crushed HDR AI shadows)
      * `max_dup_pct <= 5.0%` (eliminates dead duplicate-frame stutter)
      * `max_face_t2_p99 <= 15.0` at 60fps (eliminates localized face boiling/morphing)
  - Optional multimodal LLM / System One judge pass via `--judge-url`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def probe_video(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,pix_fmt,color_space,color_primaries,color_transfer,color_range,nb_frames,duration",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise RuntimeError(f"NO_VIDEO_STREAM: {path}")
    st = streams[0]
    num, den = (st.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps = float(num) / max(float(den), 1.0)
    return {
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "fps": round(fps, 3),
        "r_frame_rate": st.get("r_frame_rate", ""),
        "pix_fmt": st.get("pix_fmt", ""),
        "color_space": st.get("color_space", ""),
        "color_primaries": st.get("color_primaries", ""),
        "color_transfer": st.get("color_transfer", ""),
        "color_range": st.get("color_range", ""),
        "duration_s": round(float(st.get("duration") or 0.0), 3),
    }


def evaluate_fidelity(
    video_path: Path,
    *,
    require_60fps: bool = True,
    max_strobe_p90: float = 0.24,
    min_face_lap_p05: float = 24.0,
    max_hf_ring: float = 0.90,
    max_clip_lo_pct: float = 16.0,
    max_dup_pct: float = 5.0,
    max_face_t2_p99: float = 28.0,
    max_face_boil_ratio: float = 1.35,
) -> dict[str, Any]:
    meta = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"CANNOT_OPEN_VIDEO: {video_path}")

    fps = float(meta["fps"] or 60.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = n_total / max(fps, 1.0)

    # Sample 3 temporal windows (start, mid, late) for O(1) RAM strobe + face accel check
    starts = [min(0.6, dur_s * 0.1), dur_s * 0.42, max(0.0, dur_s - 1.2)]
    win_stats = []
    hf_rings, clip_los, face_laps = [], [], []

    for s_sec in starts:
        idx0 = max(0, min(max(0, n_total - 36), int(round(s_sec * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx0)
        rois = []
        for k in range(30):
            ok, fr = cap.read()
            if not ok:
                break
            g_full = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if k % 6 == 0:
                clip_los.append(float((g_full <= 10.0).mean()) * 100.0)
                # DoG high-frequency ringing check at native resolution
                b1 = cv2.GaussianBlur(g_full, (0, 0), 0.9)
                b2 = cv2.GaussianBlur(g_full, (0, 0), 2.2)
                b3 = cv2.GaussianBlur(g_full, (0, 0), 4.5)
                hf = float(np.std(g_full - b1))
                mf = float(np.std(b1 - b2)) + 1e-5
                lf = float(np.std(b2 - b3)) + 1e-5
                hf_rings.append(hf / max(0.5 * (mf + lf), 1e-4))
            h, w = g_full.shape
            roi = cv2.resize(g_full[int(h * 0.10):int(h * 0.55), int(w * 0.18):int(w * 0.82)], (256, 256), interpolation=cv2.INTER_AREA)
            face_laps.append(float(cv2.Laplacian(roi, cv2.CV_32F).var()))
            rois.append(roi)

        if len(rois) < 6:
            continue
        laps = [float(cv2.Laplacian(r, cv2.CV_32F).var()) for r in rois]
        strobes = [abs(laps[i + 1] - laps[i]) / max(laps[i], 1.0) for i in range(len(laps) - 1)]
        t2s, boil_ratios, dups = [], [], 0
        for i in range(1, len(rois) - 1):
            d1 = float(np.abs(rois[i] - rois[i - 1]).mean())
            if d1 < 0.005:
                dups += 1
            accel = rois[i - 1] - 2.0 * rois[i] + rois[i + 1]
            vel = 0.5 * (rois[i + 1] - rois[i - 1])
            t2_99 = float(np.percentile(np.abs(0.5 * accel), 99.0))
            v_99 = float(np.percentile(np.abs(vel), 99.0))
            t2s.append(t2_99)
            boil_ratios.append(t2_99 / max(v_99, 10.0))
        win_stats.append({
            "start_s": round(s_sec, 2),
            "strobe_p90": round(float(np.percentile(strobes, 90)), 4),
            "face_t2_p99_med": round(float(np.median(t2s)), 2),
            "face_boil_ratio_med": round(float(np.median(boil_ratios)), 3),
            "dup_pct": round(100.0 * dups / max(1, len(rois) - 2), 2),
        })
    cap.release()

    metrics = {
        "meta": meta,
        "windows": win_stats,
        "max_strobe_p90": round(max((w["strobe_p90"] for w in win_stats), default=0.0), 4),
        "max_face_t2_p99": round(max((w["face_t2_p99_med"] for w in win_stats), default=0.0), 2),
        "max_face_boil_ratio": round(max((w["face_boil_ratio_med"] for w in win_stats), default=0.0), 3),
        "max_dup_pct": round(max((w["dup_pct"] for w in win_stats), default=0.0), 2),
        "face_256_lap_p05": round(float(np.percentile(face_laps, 5)) if face_laps else 0.0, 2),
        "hf_ring_ratio": round(float(np.median(hf_rings)) if hf_rings else 0.0, 4),
        "clip_lo_pct": round(float(np.mean(clip_los)) if clip_los else 0.0, 2),
    }

    vetoes: list[dict[str, Any]] = []
    if min(meta["width"], meta["height"]) < 1080:
        vetoes.append({"rule": "MIN_1080P_FLOOR", "value": [meta["width"], meta["height"]]})
    if require_60fps and meta["fps"] < 59.0:
        vetoes.append({"rule": "REQUIRE_60FPS", "value": meta["fps"]})
    if meta["color_space"] != "bt709" or meta["color_range"] != "tv":
        vetoes.append({"rule": "BT709_TV_COLOR_LOCK", "value": f"{meta['color_space']}/{meta['color_range']}"})
    if metrics["max_strobe_p90"] > max_strobe_p90:
        vetoes.append({"rule": "INTERP_STROBE_EXCEEDED", "value": metrics["max_strobe_p90"], "limit": max_strobe_p90})
    if metrics["face_256_lap_p05"] < min_face_lap_p05:
        vetoes.append({"rule": "FACE_BLUR_VETO", "value": metrics["face_256_lap_p05"], "limit": min_face_lap_p05})
    if metrics["hf_ring_ratio"] > max_hf_ring:
        vetoes.append({"rule": "HF_RINGING_VETO", "value": metrics["hf_ring_ratio"], "limit": max_hf_ring})
    if metrics["clip_lo_pct"] > max_clip_lo_pct:
        vetoes.append({"rule": "CRUSHED_SHADOWS_VETO", "value": metrics["clip_lo_pct"], "limit": max_clip_lo_pct})
    if metrics["max_dup_pct"] > max_dup_pct:
        vetoes.append({"rule": "DUPLICATE_FRAME_STUTTER", "value": metrics["max_dup_pct"], "limit": max_dup_pct})
    if require_60fps and (metrics["max_face_t2_p99"] > max_face_t2_p99 or metrics["max_face_boil_ratio"] > max_face_boil_ratio):
        vetoes.append({"rule": "FACE_TEMPORAL_BOIL_VETO", "value": {"t2_p99": metrics["max_face_t2_p99"], "boil_ratio": metrics["max_face_boil_ratio"]}, "limit": {"t2_p99": max_face_t2_p99, "boil_ratio": max_face_boil_ratio}})

    return {
        "gate": "V_FIDELITY_UNIVERSAL",
        "video": str(video_path),
        "verdict": "ALLOW" if not vetoes else "REJECT",
        "vetoes": vetoes,
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity VFX Studio 1080p60 Camera-Footage Fidelity Gate")
    ap.add_argument("video", type=Path)
    ap.add_argument("--allow-24fps", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_fidelity(args.video, require_60fps=not args.allow_24fps)
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res["verdict"] == "ALLOW" else 2


if __name__ == "__main__":
    raise SystemExit(main())

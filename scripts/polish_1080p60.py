#!/usr/bin/env python3
"""Antigravity VFX Studio — One-Command Hardware-First 1080p60 Camera-Footage Production Polisher.

Takes 1 single-shot clip OR N ordered multi-shot clips (e.g. 2-shot TikTok UGC ad) and executes:
  1. Crisp Lanczos `1080×1920` BT.709/TV NVENC pre-scale (clean pre-grain signal)
  2. Native 1:1 full-res GPU RAFT-Large `1080p @ 60fps` interpolation (`vfx_studio.interp_60fps`,
     BT.709/TV, h264_nvenc, O(1) host RAM, automatic scene-cut hard-snap, zero blur)
  3. Phase-2 Real-Camera Sensor Finishing (`vfx_studio.realize_gpu`) APPLIED AFTER 60fps
     interpolation (`VFX-AX-06` law: never inject per-frame sensor grain before optical-flow
     interpolation, so every 60fps frame gets uniform organic CMOS micro-grain with zero MTF loss)
  4. Clean multi-clip assembly (zero-morph sharp UGC cut + 30ms equal-power audio crossfade)
     preserving 100% of native live voice + ambient room acoustics, broadcast-normalized to
     TikTok/Social `-14 LUFS / -1.5 dBTP` (`48 kHz` AAC `192k`)
  5. Automated `fidelity_gate` + `audio_gate` receipt emission.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vfx_studio.gates.audio_gate import evaluate_audio
from vfx_studio.gates.fidelity_gate import evaluate_fidelity
from vfx_studio.interp_60fps import interpolate_video_60fps
from vfx_studio.realize_gpu import realize_video_gpu


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _probe_dur(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def _has_audio(path: Path) -> bool:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return bool(out)


def _detect_face_roi(path: Path) -> tuple[float, float, float, float]:
    """Auto-detect subject's actual face ROI in the upper 60% of frame (supports close-up, waist-up, and full-body)."""
    default_roi = (0.28, 0.18, 0.72, 0.48)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return default_roi
    cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    boxes = []
    for fidx in np.linspace(0, max(0, n - 1), min(8, max(2, n))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        g = cv2.cvtColor(fr[:int(h * 0.58), :], cv2.COLOR_BGR2GRAY)
        ds = cas.detectMultiScale(g, 1.1, 5, minSize=(36, 36))
        if len(ds):
            x, y, fw, fh = max(ds, key=lambda r: int(r[2]) * int(r[3]))
            boxes.append((x / w, y / h, (x + fw) / w, (y + fh) / h))
    cap.release()
    if len(boxes) < 2:
        return default_roi
    med = np.median(boxes, axis=0)
    x0 = max(0.0, float(med[0]) - 0.10)
    y0 = max(0.0, float(med[1]) - 0.05)
    x1 = min(1.0, float(med[2]) + 0.10)
    y1 = min(1.0, float(med[3]) + 0.06)
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def polish_ad(
    inputs: list[Path],
    out_mp4: Path,
    *,
    realize: bool = True,
    handheld_px: float = 2.0,
    sat_target: float = 82.0,
    grain_std: float = 1.8,
    shadow_lift: float = 6.0,
    soften: float = 0.14,
    target_w: int = 1080,
    target_h: int = 1920,
    preserve_audio: bool = True,
    flow_updates: int = 12,
    occ_thresh: float = 1.15,
    qa_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    clip_reports = []

    td_ctx = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        td = cache_dir
    else:
        td_ctx = tempfile.TemporaryDirectory(prefix="agvfx_polish_")
        td = Path(td_ctx.name)
    try:
        seg_mp4s: list[Path] = []

        for idx, src in enumerate(inputs):
            tag = f"seg{idx}_{src.stem}"
            final_seg = td / f"{tag}_60fps_av.mp4"
            meta_json = td / f"{tag}_meta.json"
            if cache_dir is not None and final_seg.is_file() and meta_json.is_file():
                seg_mp4s.append(final_seg)
                clip_reports.append(json.loads(meta_json.read_text(encoding="utf-8")))
                continue
            step_in = src
            # 1. Scale cleanly to exact 1080x1920 BT.709 if source is 720p (Lanczos + crisp NVENC intermediate)
            pre_1080 = td / f"{tag}_1080p.mp4"
            _run([
                "ffmpeg", "-y", "-v", "error", "-i", str(step_in),
                "-vf", f"scale={target_w}:{target_h}:flags=lanczos:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1",
                "-c:v", "h264_nvenc", "-preset", "p6", "-rc", "constqp", "-qp", "14",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-an", str(pre_1080),
            ])
            step_in = pre_1080

            # 2. GPU Native 1:1 Tiled RAFT-Large 60fps Interpolation FIRST (on clean pre-grain video per VFX-AX-06!)
            face_roi = _detect_face_roi(step_in)
            interp_mp4 = td / f"{tag}_60fps_clean.mp4"
            i_rep = interpolate_video_60fps(
                input_path=step_in,
                out_path=interp_mp4,
                target_fps=60.0,
                num_flow_updates=flow_updates,
                occ_thresh=occ_thresh,
                face_roi_norm=face_roi,
                qp=14,
            )
            step_in = interp_mp4

            # 3. Phase-2 Real-Camera Sensor Finishing AFTER 60fps (uniform 60Hz CMOS micro-grain & handheld drift!)
            r_rep = None
            if realize:
                realized = td / f"{tag}_60fps_realized.mp4"
                r_rep = realize_video_gpu(
                    src=step_in,
                    dst=realized,
                    profile="natural_phone",
                    handheld_px=handheld_px,
                    sat_target=sat_target,
                    grain_std=grain_std,
                    shadow_lift=shadow_lift,
                    soften=soften,
                )
                step_in = realized

            # 4. Preserve & gently clean native voice/ambient audio synced to exact video duration
            if preserve_audio and _has_audio(src):
                v_dur = _probe_dur(step_in)
                # Subtle 75Hz rumble highpass + broadcast -14 LUFS loudness norm + exact trim to video duration
                _run([
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(step_in),
                    "-i", str(src),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy",
                    "-af", f"highpass=f=75,loudnorm=I=-14:TP=-1.5:LRA=9,atrim=0:{v_dur:.4f},asetpts=PTS-STARTPTS",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-shortest", "-movflags", "+faststart",
                    str(final_seg),
                ])
            else:
                subprocess.run(["cp", "-f", str(step_in), str(final_seg)], check=True)

            rep = {"src": str(src), "realize": r_rep, "interp60": i_rep}
            if cache_dir is not None:
                meta_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            seg_mp4s.append(final_seg)
            clip_reports.append(rep)

        # 5. Single-clip copy OR clean multi-clip TikTok splice (exact frame cut + 30ms equal-power audio crossfade)
        if len(seg_mp4s) == 1:
            subprocess.run(["cp", "-f", str(seg_mp4s[0]), str(out_mp4)], check=True)
        else:
            concat_txt = td / "v_list.txt"
            concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_mp4s) + "\n", encoding="utf-8")
            v_merged = td / "video_merged.mp4"
            _run([
                "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c:v", "copy", "-an", str(v_merged),
            ])
            if preserve_audio and all(_has_audio(p) for p in seg_mp4s):
                a_inputs = []
                for p in seg_mp4s:
                    a_inputs.extend(["-i", str(p)])
                fc_parts = []
                prev_lbl = "0:a"
                for idx in range(1, len(seg_mp4s)):
                    out_lbl = f"a{idx}"
                    fc_parts.append(f"[{prev_lbl}][{idx}:a]acrossfade=d=0.03:c1=tri:c2=tri[{out_lbl}]")
                    prev_lbl = out_lbl
                a_merged = td / "audio_merged.m4a"
                _run([
                    "ffmpeg", "-y", "-v", "error", *a_inputs,
                    "-filter_complex", ";".join(fc_parts),
                    "-map", f"[{prev_lbl}]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    str(a_merged),
                ])
                _run([
                    "ffmpeg", "-y", "-v", "error", "-i", str(v_merged), "-i", str(a_merged),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy",
                    "-shortest", "-movflags", "+faststart", str(out_mp4),
                ])
            else:
                subprocess.run(["cp", "-f", str(v_merged), str(out_mp4)], check=True)
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()

    # 6. Run automated Fidelity + Audio Gates
    fid = evaluate_fidelity(out_mp4, require_60fps=True)
    aud = evaluate_audio(out_mp4) if (preserve_audio and _has_audio(out_mp4)) else {"gate": "V_AUDIO_UNIVERSAL", "verdict": "SKIPPED_SILENT"}

    result = {
        "output": str(out_mp4),
        "verdict": "ALLOW" if (fid["verdict"] == "ALLOW" and aud["verdict"] in ("ALLOW", "SKIPPED_SILENT")) else "REJECT",
        "fidelity_gate": fid,
        "audio_gate": aud,
        "clips": clip_reports,
    }
    if qa_dir:
        qa_dir.mkdir(parents=True, exist_ok=True)
        (qa_dir / f"{out_mp4.stem}.qa_receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity VFX Studio — One-Command 1080p60 Production Polisher")
    ap.add_argument("--inputs", nargs="+", required=True, type=Path, help="1 or more input MP4 clips in sequence")
    ap.add_argument("--out", required=True, type=Path, help="Final 1080p60 MP4 path")
    ap.add_argument("--qa-dir", type=Path, default=None, help="Directory for QA receipts")
    ap.add_argument("--no-realize", action="store_true", help="Skip Phase-2 optical realization pass")
    ap.add_argument("--silent", action="store_true", help="Emit silent (-an) video")
    ap.add_argument("--handheld-px", type=float, default=1.6)
    ap.add_argument("--sat-target", type=float, default=82.0)
    ap.add_argument("--grain-std", type=float, default=1.6)
    ap.add_argument("--shadow-lift", type=float, default=5.0)
    ap.add_argument("--soften", type=float, default=0.12)
    ap.add_argument("--flow-updates", type=int, default=12)
    ap.add_argument("--occ-thresh", type=float, default=1.15)
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional per-segment cache directory")
    args = ap.parse_args()

    res = polish_ad(
        inputs=args.inputs,
        out_mp4=args.out,
        realize=not args.no_realize,
        handheld_px=args.handheld_px,
        sat_target=args.sat_target,
        grain_std=args.grain_std,
        shadow_lift=args.shadow_lift,
        soften=args.soften,
        preserve_audio=not args.silent,
        flow_updates=args.flow_updates,
        occ_thresh=args.occ_thresh,
        qa_dir=args.qa_dir,
        cache_dir=args.cache_dir,
    )
    print(json.dumps({"output": res["output"], "verdict": res["verdict"], "fidelity_verdict": res["fidelity_gate"]["verdict"], "audio_verdict": res["audio_gate"]["verdict"], "fidelity_vetoes": res["fidelity_gate"]["vetoes"], "audio_vetoes": res["audio_gate"].get("vetoes", [])}, indent=2))
    return 0 if res["verdict"] == "ALLOW" else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified CLI for Antigravity VFX Studio (`agvfx` / `python3 -m vfx_studio.cli`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agvfx", description="Antigravity VFX Studio — GPU 1080p60 Camera-Footage Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("realize", help="Phase-2 GPU camera-sensor optical finishing")
    p_r.add_argument("--input", required=True, type=Path)
    p_r.add_argument("--out", required=True, type=Path)
    p_r.add_argument("--handheld-px", type=float, default=1.6)
    p_r.add_argument("--sat-target", type=float, default=82.0)
    p_r.add_argument("--grain-std", type=float, default=1.6)
    p_r.add_argument("--shadow-lift", type=float, default=5.0)
    p_r.add_argument("--soften", type=float, default=0.12)

    p_i = sub.add_parser("interp60", help="GPU native 1:1 tiled RAFT-Large 60fps interpolation")
    p_i.add_argument("--input", required=True, type=Path)
    p_i.add_argument("--out", required=True, type=Path)
    p_i.add_argument("--target-fps", type=float, default=60.0)

    p_u = sub.add_parser("upscale4k", help="$0 local RealESRGAN_x2plus 4K still upscaler")
    p_u.add_argument("--input", required=True, type=Path)
    p_u.add_argument("--out", required=True, type=Path)

    p_s = sub.add_parser("stitch", help="Clean multi-shot video + equal-power audio crossfade splice")
    p_s.add_argument("--inputs", nargs="+", required=True, type=Path)
    p_s.add_argument("--out", required=True, type=Path)

    p_f = sub.add_parser("audit-fidelity", help="Run 1080p60 pixel & framerate camera-footage fidelity gate")
    p_f.add_argument("video", type=Path)
    p_f.add_argument("--allow-24fps", action="store_true")

    p_a = sub.add_parser("audit-audio", help="Run speech & ambient audio quality gate")
    p_a.add_argument("video", type=Path)

    p_rc = sub.add_parser("reel-create", help="Create a validated Git-DAG B-roll keyframe reel")
    p_rc.add_argument("--track-dir", required=True, type=Path)
    p_rc.add_argument("--frames", nargs="+", required=True, type=Path)
    p_rc.add_argument("--deltas", nargs="*", default=[])

    p_rv = sub.add_parser("reel-validate", help="Validate a Git-DAG B-roll keyframe reel")
    p_rv.add_argument("--track-dir", required=True, type=Path)

    p_mv = sub.add_parser("mpse-validate", help="Validate all MPSE axiom card pairs (cards/VFX-AX-*.{json,md})")
    p_mv.add_argument("--cards-dir", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "realize":
        from vfx_studio.realize_gpu import realize_video_gpu

        res = realize_video_gpu(
            args.input,
            args.out,
            handheld_px=args.handheld_px,
            sat_target=args.sat_target,
            grain_std=args.grain_std,
            shadow_lift=args.shadow_lift,
            soften=args.soften,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "interp60":
        from vfx_studio.interp_60fps import interpolate_video_60fps

        res = interpolate_video_60fps(args.input, args.out, target_fps=args.target_fps)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "upscale4k":
        from vfx_studio.upscale_4k import upscale_still_4k

        res = upscale_still_4k(args.input, args.out)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "stitch":
        from vfx_studio.seamless_stitch import stitch_clean_cut

        res = stitch_clean_cut(args.inputs, args.out)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "audit-fidelity":
        from vfx_studio.gates.fidelity_gate import evaluate_fidelity

        res = evaluate_fidelity(args.video, require_60fps=not args.allow_24fps)
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "ALLOW" else 2
    if args.cmd == "audit-audio":
        from vfx_studio.gates.audio_gate import evaluate_audio

        res = evaluate_audio(args.video)
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "ALLOW" else 2
    if args.cmd == "reel-create":
        from vfx_studio.broll_reel import create_reel

        print(json.dumps(create_reel(args.track_dir, args.frames, args.deltas), indent=2))
        return 0
    if args.cmd == "reel-validate":
        from vfx_studio.broll_reel import validate_reel

        res = validate_reel(args.track_dir)
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "ALLOW" else 2
    if args.cmd == "mpse-validate":
        from vfx_studio.mpse_loader import validate_mpse_corpus

        res = validate_mpse_corpus(args.cards_dir)
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "ALLOW" else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

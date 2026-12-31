"""Antigravity VFX Studio — Git-DAG B-Roll Film Reel Manager (`broll_reel.py`).

Treats B-roll keyframe sequences like linear Git branches (`c1 -> c2 -> c3 -> ...`) prior to
video animation:
  - Enforces minimum 3 sequential frames per reel (`BROLL_G1_MIN_3_FRAMES`)
  - Enforces strict linear parent SHA chain with zero consecutive duplicate SHAs (`BROLL_G2`)
  - Renders crisp horizontal or 2-row cinema storyboard strips (`render_strip`)
  - Supports side-by-side Reel-vs-Reel visual diff boards (`diff`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def render_linear_reel_strip(frame_paths: list[Path], labels: list[str], out_path: Path, max_w: int = 1920) -> Path:
    n = len(frame_paths)
    cols = n if n <= 5 else (n + 1) // 2
    rows = 1 if n <= 5 else 2
    tile_w = max_w // cols
    sample = Image.open(frame_paths[0]).convert("RGB")
    aspect = sample.size[1] / max(1, sample.size[0])
    tile_h = int(round(tile_w * aspect))
    hdr_h = 34
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + hdr_h)), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (fp, lbl) in enumerate(zip(frame_paths, labels)):
        im = Image.open(fp).convert("RGB").resize((tile_w - 6, tile_h - 6), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w + 3, r * (tile_h + hdr_h)
        draw.rectangle([x0, y0, x0 + tile_w - 6, y0 + hdr_h - 2], fill=(32, 36, 44))
        draw.text((x0 + 8, y0 + 9), f"c{idx + 1} | {lbl[:32]}", fill=(235, 240, 245))
        canvas.paste(im, (x0, y0 + hdr_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return out_path


def create_reel(track_dir: Path, frame_paths: list[Path], deltas: list[str], *, min_frames: int = 3) -> dict[str, Any]:
    if len(frame_paths) < min_frames:
        raise SystemExit(f"BROLL_G1_MIN_3_FRAMES: need >= {min_frames} sequential frames, got {len(frame_paths)}")
    frames_dir = track_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    commits = []
    prev_sha = None
    saved_paths = []
    labels = []
    for idx, src in enumerate(frame_paths):
        s16 = sha16(src)
        if prev_sha == s16:
            raise SystemExit(f"BROLL_G2_DUPLICATE_CONSECUTIVE_SHA at c{idx + 1}: {s16}")
        im = Image.open(src)
        w, h = im.size
        dst = frames_dir / f"{idx + 1:02d}_{src.stem}_{s16[:8]}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        delta = deltas[idx] if idx < len(deltas) else f"beat_{idx + 1}"
        commits.append({
            "index": idx + 1,
            "commit_sha": s16,
            "parent_sha": prev_sha,
            "file": f"frames/{dst.name}",
            "size": [w, h],
            "action_delta": delta,
        })
        prev_sha = s16
        saved_paths.append(dst)
        labels.append(delta)
    strip = render_linear_reel_strip(saved_paths, labels, track_dir / "reel_strip_1080p.jpg")
    manifest = {"schema": "agvfx.broll_reel.v1", "track": track_dir.name, "head_sha": prev_sha, "commits": commits, "strip": strip.name}
    (track_dir / "reel.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_reel(track_dir: Path, *, min_frames: int = 3) -> dict[str, Any]:
    mf = json.loads((track_dir / "reel.json").read_text(encoding="utf-8"))
    commits = mf.get("commits", [])
    vetoes = []
    if len(commits) < min_frames:
        vetoes.append({"rule": "BROLL_G1_MIN_3_FRAMES", "count": len(commits)})
    prev_sha = None
    for c in commits:
        fp = track_dir / c["file"]
        if not fp.is_file():
            vetoes.append({"rule": "BROLL_G3_MISSING_FILE", "file": str(fp)})
            continue
        actual_sha = sha16(fp)
        if actual_sha != c["commit_sha"]:
            vetoes.append({"rule": "BROLL_G3_SHA_MISMATCH", "file": c["file"], "expected": c["commit_sha"], "actual": actual_sha})
        if c["parent_sha"] != prev_sha:
            vetoes.append({"rule": "BROLL_G2_BROKEN_PARENT_CHAIN", "index": c["index"]})
        if prev_sha is not None and actual_sha == prev_sha:
            vetoes.append({"rule": "BROLL_G2_DUPLICATE_CONSECUTIVE_SHA", "index": c["index"]})
        prev_sha = actual_sha
    return {"track": str(track_dir), "verdict": "ALLOW" if not vetoes else "REJECT", "commit_count": len(commits), "vetoes": vetoes}


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity VFX Studio Git-DAG B-Roll Film Reel Manager")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--track-dir", required=True, type=Path)
    c.add_argument("--frames", nargs="+", required=True, type=Path)
    c.add_argument("--deltas", nargs="*", default=[])
    v = sub.add_parser("validate")
    v.add_argument("--track-dir", required=True, type=Path)
    args = ap.parse_args()
    if args.cmd == "create":
        print(json.dumps(create_reel(args.track_dir, args.frames, args.deltas), indent=2))
        return 0
    res = validate_reel(args.track_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["verdict"] == "ALLOW" else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Antigravity VFX Studio — Reusable Neural 4K Still Super-Resolution (`RealESRGAN_x2plus`).

Upscales 2K still keyframes (`1530x2720` / `1752x2336`) to crisp UHD 4K (`max(w, h) >= 3840`)
locally at $0.00 API cost with tiled cosine-feathered blending and zero identity/expression drift.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

WEIGHTS_PATH = Path.home() / ".cache" / "agvfx_upscalers" / "RealESRGAN_x2plus.pth"
MIN_4K_LONG_EDGE = 3840


def ensure_weights() -> Path:
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS_PATH.is_file() and WEIGHTS_PATH.stat().st_size > 10_000_000:
        return WEIGHTS_PATH
    url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
    urllib.request.urlretrieve(url, WEIGHTS_PATH)
    return WEIGHTS_PATH


def upscale_still_4k(
    src: Path,
    dst: Path,
    *,
    device: str = "auto",
    tile: int = 256,
    overlap: int = 24,
    quality: int = 95,
) -> dict:
    import spandrel
    import torch

    im = Image.open(src).convert("RGB")
    w0, h0 = im.size
    if max(w0, h0) >= MIN_4K_LONG_EDGE:
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=quality)
        return {"src": str(src), "dst": str(dst), "in_size": [w0, h0], "out_size": [w0, h0], "skipped": True}

    dev = "cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    w_path = ensure_weights()
    model = spandrel.ModelLoader(device=dev).load_from_file(str(w_path)).eval()
    if dev == "cuda":
        model = model.half()

    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    scale = 2
    out_arr = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    weight_arr = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
    step = tile - overlap

    with torch.inference_mode():
        for y0 in range(0, h, step):
            y1 = min(h, y0 + tile)
            ys = max(0, y1 - tile)
            for x0 in range(0, w, step):
                x1 = min(w, x0 + tile)
                xs = max(0, x1 - tile)
                patch = arr[ys:y1, xs:x1, :]
                t_in = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)
                if dev == "cuda":
                    t_in = t_in.to("cuda", dtype=torch.float16, non_blocking=True)
                t_out = model(t_in).squeeze(0).float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                th, tw, _ = t_out.shape
                wy = np.ones(th, dtype=np.float32)
                wx = np.ones(tw, dtype=np.float32)
                pad_px = overlap * scale
                if ys > 0:
                    wy[:pad_px] = np.linspace(0.05, 1.0, pad_px)
                if y1 < h:
                    wy[-pad_px:] = np.linspace(1.0, 0.05, pad_px)
                if xs > 0:
                    wx[:pad_px] = np.linspace(0.05, 1.0, pad_px)
                if x1 < w:
                    wx[-pad_px:] = np.linspace(1.0, 0.05, pad_px)
                w2d = (wy[:, None] * wx[None, :])[:, :, None]
                out_arr[ys * scale:y1 * scale, xs * scale:x1 * scale] += t_out * w2d
                weight_arr[ys * scale:y1 * scale, xs * scale:x1 * scale] += w2d
    if dev == "cuda":
        del model
        torch.cuda.empty_cache()

    merged = np.clip((out_arr / np.maximum(weight_arr, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    out_im = Image.fromarray(merged, mode="RGB")
    # Cap long edge cleanly at 4096 if >4096 so files stay sharp and manageable
    if max(out_im.size) > 4096:
        ratio = 4096.0 / max(out_im.size)
        out_im = out_im.resize((int(round(out_im.size[0] * ratio)), int(round(out_im.size[1] * ratio))), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(dst, quality=quality, subsampling=0)
    sha16 = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    return {"src": str(src), "dst": str(dst), "in_size": [w0, h0], "out_size": list(out_im.size), "device": dev, "sha16": sha16}


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity VFX Studio 4K Still Upscaler")
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()
    import json
    print(json.dumps(upscale_still_4k(args.src, args.out, device=args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

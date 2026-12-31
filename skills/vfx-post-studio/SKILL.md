---
name: vfx-post-studio
description: Hardware-first GPU 1080p60 VFX post-production pipeline — Phase-2 real-camera sensor finishing (`realize_gpu`), native 1:1 tiled RAFT-Large 60fps interpolation (`interp_60fps`), BT.709/TV hardware NVENC/NVDEC codecs, $0 local 4K still super-resolution, and the 12 Silent-Killer VFX Axiom Cards.
---

# VFX Post-Production Studio — Hardware-First GPU `1080p60` Pipeline

## One-Command End-to-End Polish (`scripts/polish_1080p60.py`)
```bash
python3 scripts/polish_1080p60.py \
  --inputs raw_videos/shot_a.mp4 raw_videos/shot_b.mp4 \
  --out final_ads/ad_final_1080p60.mp4 \
  --qa-dir qa_receipts/
```
Executes in order with `O(1)` streaming host RAM (`< 2.1 GiB` RSS), process-reentrant GPU lock (`/tmp/agvfx-gpu.lock`), and zero VRAM leaks (`<= 256 MiB` post-flush):
1. **Crisp 1080p Scaling (`bt709/tv`, NVENC)** — normalizes vertical `9:16` (`1080×1920`) or horizontal `16:9` (`1920×1080`) on the clean pre-grain source.
2. **Native 1:1 Tiled RAFT-Large `60 FPS` FIRST (`vfx_studio.interp_60fps`)** — computes bidirectional optical flow on overlapping `1080×1088` tiles with 256px raised-cosine blending, float32 BT.709 linear-light anti-ringing bicubic warping, automatic scene-cut hard-snap, and linear-light MTF sharpness preservation.
3. **Phase-2 Real-Camera Sensor Finishing AFTER `60 FPS` (`vfx_studio.realize_gpu`, `VFX-AX-06`)** — strips AI HDR oversaturation/orange cast, lifts crushed shadows, and applies uniform `60 Hz` CMOS ISO micro-grain and organic handheld breathing drift without interfering with optical-flow MTF.
4. **Native Audio Preservation & `-14 LUFS` Broadcast Mastering** — keeps authentic voice + ambient room/outdoor acoustics intact (zero destructive vocal-stem echo), trims strictly to video duration, and joins multi-shot edits with pop-free `30 ms` equal-power audio crossfades.
5. **Automated Gate Verification** — runs `fidelity_gate.py` + `audio_gate.py` and writes a machine-readable `.qa_receipt.json`.

## The 12 Silent-Killer VFX Axioms (`cards/VFX-AX-01..12.{json,md}`)
| Card | Silent Killer | Non-Negotiable Rule |
| :--- | :--- | :--- |
| `VFX-AX-01` | sRGB Gamma Blend | Linearize (`float32` BT.709 EOTF) before warp/blur/blend; OETF after |
| `VFX-AX-02` | Range / Matrix Shift | Lock `in_range=full:out_range=tv:out_color_matrix=bt709` + stream tags |
| `VFX-AX-03` | Alpha Halo | Premultiply linear alpha before spatial transforms |
| `VFX-AX-04` | Occluder Tear | Protect foreground holdouts (`hands`, `hair`, `products`) from background warp |
| `VFX-AX-05` | Flat 2D Warp | Couple surface deformation to linear-light specular response |
| `VFX-AX-06` | Plastic Skin Patch | Match high-frequency Laplacian MTF (`>= 0.78×` anchor sharpness) |
| `VFX-AX-07` | 60fps Flicker / Strobe | Forward-backward occlusion clamp + scene-cut hard-snap (`max_strobe_p90 <= 0.24`) |
| `VFX-AX-08` | Audio Seam / Silence | Preserve continuous room tone, `-14 LUFS`, `TruePeak <= -0.5 dBFS`, `AV drift <= 60 ms`, `crest [8, 24] dB` |
| `VFX-AX-09` | VRAM OOM / Host Thrash | Stream frames `O(1)` in GPU/CPU (`< 2.2 GiB` RSS), flush GPU after each stage |
| `VFX-AX-10` | Harsh Multi-Clip Seam | Match exposure/LAB color across cuts; use sharp cuts on scene changes, clamped flow only on same-scene joins |
| `VFX-AX-11` | CPU Pixel Loops | Execute optical flow and sensor grading on CUDA tensors |
| `VFX-AX-12` | Software Codec Bottleneck | Use hardware NVDEC/NVENC (`h264_nvenc`) with explicit BT.709/TV flags |

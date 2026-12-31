# Antigravity VFX Studio

> **Universal, Self-Contained AI Character, B-Roll Film Reel, Video Animation, MPSE/FTA Quality Gating & Hardware-First GPU `1080p60` Camera-Footage Production Studio**

A complete, one-click Antigravity plugin and GPU post-production studio for creating **consistent, camera-footage-grade human avatars, direct-response TikTok/Shopify UGC ads, and cinematic B-roll** using **Antigravity + Google Flow (`Nano Banana 3` + `Omni 1.2 Flash`) + Local NVIDIA GPU Post-Production (`PyTorch CUDA` + `RAFT-Large` + `NVDEC/NVENC`)**.

---

## One-Click Setup for Any Antigravity Agent

```bash
git clone https://github.com/leviathan-devops/antigravity-vfx-studio.git
cd antigravity-vfx-studio
./install.sh          # or: ./install.sh --venv (isolated Python virtualenv)
```

What `./install.sh` automatically configures in one step:
1. Installs the `antigravity-vfx-studio` Python package and `agvfx` CLI (`realize`, `interp60`, `upscale4k`, `stitch`, `audit-fidelity`, `audit-audio`, `reel-create`, `reel-validate`, `mpse-validate`).
2. Installs the complete **Antigravity Plugin** bundle (`plugin.json`, `assets/logo.svg`, always-on `rules/AGENTS.md`, and all **8 Studio Skills**) directly into `~/.gemini/config/plugins/antigravity-vfx-studio/` so every Antigravity agent gains immediate full-power workflow routing on the next turn.
3. Validates all `12` bundled MPSE axiom cards (`cards/VFX-AX-01..12`) and runs a live gate smoke test on the included showcase master.

Then paste a ready-to-run brief from **`ONBOARDING_PROMPT.md`** straight into Antigravity.

---

## Architecture Overview

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: CONSISTENT AVATAR CANON & PRODUCT ISOLATION (Nano Banana 3)     │
│  Clean Product Crop ─▶ Locked 2K/4K Avatar Canon ─▶ Multi-Ref Keyframes  │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: GIT-DAG B-ROLL FILM REELS (vfx_studio/broll_reel.py)            │
│  SHA-Locked Keyframe Commits (c1 ─▶ c2 ─▶ c3) + Motion-Bridge Pairs      │
│  + Storyboard Strip QA before spending a single video credit             │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: SINGLE-TAKE VIDEO ANIMATION (Google Flow · Omni 1.2 Flash)      │
│  1 Audited Keyframe ─▶ 10s–15s Unbroken Handheld Shot + Native Voice     │
│  + Cross-Clip Vocal Timbre Lock + Mandatory Pre-Polish Native Inspection │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: HARDWARE-FIRST GPU 1080p60 VFX PIPELINE (scripts/polish_1080p60)│
│  1) Lanczos 1080x1920 BT.709/TV NVENC Pre-Scale (clean pre-grain)        │
│  2) Native 1:1 Tiled RAFT-Large 60 FPS Interpolation (interp_60fps.py)   │
│     • Float32 BT.709 linear light, occlusion clamp, MTF preservation     │
│  3) Phase-2 Real-Camera Sensor Finishing AFTER 60fps (realize_gpu.py)    │
│     • Uniform 60Hz CMOS grain, shadow lift, neutral color (VFX-AX-06)    │
│  4) Clean Multi-Shot Cut + 30ms Equal-Power Audio Crossfade (-14 LUFS)   │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ STAGE 5: MPSE + FTA -Infinity GATES & NATIVE 10 FPS VISUAL/AUDIO AUDIT   │
│  • fta_gate.py + mpse_loader.py (VFX-AX-01..12 -Infinity vetoes)         │
│  • fidelity_gate.py (60fps, BT.709/TV, strobe, blur, ringing, boil)      │
│  • audio_gate.py (A/V sync <=60ms, TruePeak <=-0.5dBFS, crest, hiss)     │
│  • Native 10 FPS frame + audio review before shipping                    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Complete Self-Contained Repository Map

| Path | What It Contains |
| :--- | :--- |
| `install.sh` | One-click installer for Python package, `agvfx` CLI, and Antigravity plugin bundle |
| `plugin.json` + `rules/AGENTS.md` + `assets/logo.svg` | Official Antigravity Plugin manifest, always-on operating rules, and icon |
| `ONBOARDING_PROMPT.md` | Copy-paste starter prompts for UGC ad campaigns, GPU polishing, and B-roll reels |
| `HANDOVER_PLAYBOOK.md` | Step-by-step operator playbook from product URL to shipped `1080p60` ads |
| `skills/` | **8 Antigravity Skills:** `character-phenotype-studio`, `candid-broll-direction`, `broll-film-reels`, `broll-video-animation`, `vfx-post-studio`, `authenticated-flow-browser`, `fia-tensor-kernel`, `mpse-card-writing` |
| `docs/GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md` | Full 3,000+ line GPU Silicon Physics, CUDA/Triton Kernel Fusion, Adobe/Nuke First Principles, 8 Silent Killers, VRAM Leasing, Franken-Clip Splicing & Warp Physics Engineering Bible |
| `docs/VFX_OPERATOR_COMMAND_MANUAL.md` | Concise 30% visual defect field guide & multi-clip splicing quick reference |
| `docs/MPSE_AND_FTA_KERNEL_SPEC.md` | Self-contained MPSE axiom card & FTA `ValidMask` / `-Infinity` veto specification |
| `cards/` | **12 MPSE Axiom Cards (`VFX-AX-01..12.{json,md}`)** — pure JSON + Markdown pairs (zero YAML) |
| `vfx_studio/` | Complete runnable GPU Python engine (`realize_gpu`, `interp_60fps`, `upscale_4k`, `seamless_stitch`, `broll_reel`, `fta_gate`, `mpse_loader`, `vram_lease`, `kernels`, `gates/{fidelity,audio}_gate`, `cli`) |
| `scripts/polish_1080p60.py` | One-command GPU `1080p60` camera-footage master polisher + automated gate runner |
| `scripts/verify_zero_leak.py` | Repository PII/secret/path hygiene audit scanner (`--blocklist-file` supported) |
| `showcase/` | Complete worked e-commerce showcase (**Musabela Ortho Pro Plus™** — locked 48yo avatar canon `2K`+`4K`, clean product crop, 6 audited indirect-UGC keyframes across 3 distinct everyday locations/outfits, storyboard, 3 finished `1080p60` organic TikTok UGC videos, and verified QA receipts) |

---

## Everyday CLI Commands (`agvfx`)

```bash
# Polish raw AI clips into camera-footage 1080p60 (single or multi-shot)
python3 scripts/polish_1080p60.py \
  --inputs raw_videos/shot_a.mp4 raw_videos/shot_b.mp4 \
  --out final_ads/AD_FINAL_1080p60.mp4 \
  --qa-dir qa_receipts/

# Local $0 4K still upscaling (RealESRGAN_x2plus on CUDA)
agvfx upscale4k --input keyframes/hero_2k.jpg --out keyframes/hero_4k.jpg

# Build & validate a SHA-locked Git-DAG B-roll keyframe reel
agvfx reel-create --track-dir reels/scene1 --frames k1.jpg k2.jpg k3.jpg
agvfx reel-validate --track-dir reels/scene1

# Run standalone 1080p60 pixel/framerate, audio, and MPSE axiom gates
agvfx audit-fidelity showcase/final_ads_1080p60/AD1_V2_CAR_CONFESSION_1080p60.mp4
agvfx audit-audio showcase/final_ads_1080p60/AD1_V2_CAR_CONFESSION_1080p60.mp4
agvfx mpse-validate
```

### Hardware Prerequisites (For Local GPU Polishing)
- Python `3.10+`
- NVIDIA GPU (`>= 8 GB` VRAM recommended; tested on RTX 4080 `12 GB`) with CUDA-enabled PyTorch
- `ffmpeg` compiled with `h264_nvenc` / `cuda` support (`ffmpeg -encoders | grep nvenc`)

See **`HANDOVER_PLAYBOOK.md`**, **`docs/GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md`**, and **`showcase/README.md`** to dive straight in.

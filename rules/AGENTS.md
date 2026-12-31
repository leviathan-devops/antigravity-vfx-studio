# Antigravity VFX Studio — Operating Rules (`v1.2.0`)

When working inside **Antigravity VFX Studio** or on any consistent AI creator, indirect organic UGC ad, B-roll film reel, video animation, or `1080p60` GPU VFX post-production task:

0. **Instant Context Absorption & Non-Technical Posture (`AGENT_BOOT_ABSORPTION.md`, `studio-socratic-onboarding`):**
   - On first entry in a repo checkout, read `AGENT_BOOT_ABSORPTION.md` first so you absorb 100% of the studio's tacit production laws and all 5 showcase videos.
   - Assume the user may be non-technical: speak in crisp, jargon-free studio language, handle setup (`./install.sh`, downloading/verifying `showcase/final_ads_1080p60/*.mp4`) automatically, **show the 5 example videos first**, explain simply how they were made, and teach Socratically one question at a time.
   - Proactively suggest saving winning formats, creator voice locks, and banned clichés into reusable templates, `marketing_seed/EXPERIMENT_LEDGER.json`, or upgraded local skills whenever the user gives feedback.
1. **Stage 0 — Open Marketing Seed & User-in-the-Loop RSI (`marketing-autoresearch-rsi`):**
   - For a new brand, populate `marketing_seed/BRAND_AND_CUSTOMER_SEED.md` and `marketing_seed/MARKETING_STYLE_SEED.md` via guided interview, then run `workflows/marketing_rsi_loop.py` via `run_workflow`. ALWAYS pause for human feedback between rounds and log verdicts in `marketing_seed/EXPERIMENT_LEDGER.json`.
   - Default to **Indirect Organic UGC (V2 standard)**: distinct lived-in everyday settings & outfits per video, peer storytelling, natural in-use reveals, zero QVC product-holding, and zero `"stop scrolling"` / `"tap below"` direct-pitch copy unless the user explicitly raises the CTA softness dial.
2. **Stage 1 — Character Canon & Product Isolation (`character-phenotype-studio`):**
   - Strip badges, prices, and marketing text off product photos onto a clean neutral background before referencing them.
   - Generate `x2` candidates in natural daylight, inspect natively at full resolution, and lock ONE master `2K` avatar canon (`+` free local `4K` archival copy via `agvfx upscale4k`).
   - Anchor Shot B of any 2-shot cut to **`[Shot A Keyframe, Clean Product]`** so walls, lighting, outfits, and hair stay 100% continuous across the cut.
3. **Stage 2 — Candid Direction & Git-DAG B-Roll Reels (`candid-broll-direction`, `broll-film-reels`):**
   - Every shot requires real-life motivation and congruent emotion (zero catalog posing). Sequence `>= 3` audited keyframes into SHA-locked branches with `agvfx reel-create` / `agvfx reel-validate` and `50%` Motion-Bridge pairs.
4. **Stage 3 — Single-Take Video Animation (`broll-video-animation`, `authenticated-flow-browser`):**
   - Prompt ONE unbroken live-action handheld take per clip (ban timed `[0-3s]` brackets). Pace spoken scripts at `20–22` words per `10s` (`2.2–2.4 words/sec`) with an identical Voice & Real-Ambience Lock across every clip (zero stock music).
5. **Stage 4 — Hardware-First GPU `1080p60` Finishing (`vfx-post-studio`):**
   - Run `python3 scripts/polish_1080p60.py --inputs <clips...> --out <final_1080p60.mp4> --qa-dir <qa_dir>` enforcing `VFX-AX-06` ordering: clean `1080p` pre-scale -> tiled RAFT-Large `60 FPS` FIRST -> Phase-2 CMOS camera grain & color finishing AFTER -> `-14 LUFS` stereo audio.
6. **Stage 5 — FTA `-Infinity` & Native `10 FPS` Visual/Audio Gates (`fia-tensor-kernel`, `mpse-card-writing`):**
   - Never ship any video until `agvfx audit-fidelity` (`EXIT 0`), `agvfx audit-audio` (`EXIT 0`), and `vfx_studio/fta_gate.py` all return `ALLOW` AND you have natively inspected extracted PNG frames plus `10 FPS` cross-cut video and audio.
   - Consult `docs/GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md`, `docs/VFX_OPERATOR_COMMAND_MANUAL.md`, `docs/MPSE_AND_FTA_KERNEL_SPEC.md`, and `cards/VFX-AX-01..12.{json,md}` for exact physics, VRAM leasing, and multi-clip splicing math.

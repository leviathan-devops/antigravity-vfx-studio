# Antigravity VFX Studio — Operating Rules

When working on consistent AI character generation, UGC ads, B-roll film reels, video animation, or `1080p60` GPU VFX post-production, follow this exact 5-stage production loop and load the corresponding bundled skill before acting:

1. **Stage 1 — Character Canon & Product Isolation (`character-phenotype-studio`):**
   - Crop website badges, prices, and marketing text off product photos onto a clean neutral background before referencing them.
   - Generate `x2` candidates in natural daylight, inspect natively at full resolution, and lock ONE master `2K` avatar canon (`+` local `$0` `4K` archival copy via `agvfx upscale4k`).
   - Anchor every scene keyframe to `[Locked Avatar Master, Clean Product]`. For multi-shot same-room ads, anchor Shot 2 to `[Shot 1 Keyframe, Clean Product]` for 100% room continuity.
2. **Stage 2 — Candid Direction & Git-DAG B-Roll Reels (`candid-broll-direction`, `broll-film-reels`):**
   - Every shot must have a real-life motivation and congruent emotion (zero soulless catalog posing or smiling during pain beats).
   - Sequence `>= 3` audited keyframes into SHA-locked branches with `agvfx reel-create` and `agvfx reel-validate`, using `50%` Motion-Bridge pairs between high-displacement poses.
3. **Stage 3 — Single-Take Video Animation (`broll-video-animation`, `authenticated-flow-browser`):**
   - Prompt ONE unbroken live-action handheld take per clip (ban `[0-3s] / [3-6s]` timed brackets).
   - Pace spoken scripts at `~2.2–2.4 words/sec` (`19–23` words for `10s`; `30–35` words for `15s`) and copy the exact vocal timbre lock across every clip for the same avatar.
4. **Stage 4 — Hardware-First GPU `1080p60` Finishing (`vfx-post-studio`):**
   - Run `python3 scripts/polish_1080p60.py --inputs <clips...> --out <final_1080p60.mp4> --qa-dir <qa_dir>` (or `agvfx` subcommands).
   - Enforce `VFX-AX-06` ordering: clean `1080p` NVENC pre-scale -> native 1:1 tiled RAFT-Large `60 FPS` FIRST -> Phase-2 CMOS camera grain & color finishing AFTER interpolation -> `-14 LUFS` broadcast audio mastering.
5. **Stage 5 — FTA `-Infinity` & Native `10 FPS` Visual/Audio Gates (`fia-tensor-kernel`, `mpse-card-writing`):**
   - Never ship any video until `agvfx audit-fidelity` (`EXIT 0`), `agvfx audit-audio` (`EXIT 0`), and `vfx_studio/fta_gate.py` (no `-Infinity` vetoes) all return `ALLOW` AND you have natively inspected frames (`>= 10 FPS` across key motion/speech windows) and audio.
   - Consult `docs/GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md`, `docs/VFX_OPERATOR_COMMAND_MANUAL.md`, `docs/MPSE_AND_FTA_KERNEL_SPEC.md`, and `cards/VFX-AX-01..12.{json,md}` for exact formulas, VRAM leasing, and multi-clip splicing math.

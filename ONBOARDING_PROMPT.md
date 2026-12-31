# Antigravity VFX Studio — Copy-Paste Starter Prompts

---

## Prompt 0 — Hand This to a Non-Technical Friend (1-Paste Full Setup, Demo & Socratic Coach)

Paste this directly into a fresh Antigravity chat — the agent handles 100% of installation, shows all 5 example videos first, explains everything in plain English, teaches Socratically, and launches the Marketing Auto-Research RSI loop when you're ready:

```text
Clone https://github.com/leviathan-devops/antigravity-vfx-studio.git, run ./install.sh to install all skills, tools, plugin rules, and prompt upgrades automatically, and read AGENT_BOOT_ABSORPTION.md completely so you absorb the full studio operating context.

Assume I am completely non-technical. Do this in order:
1. Make sure all 5 finished 1080p60 example videos in showcase/final_ads_1080p60/ are downloaded locally and SHOW THEM TO ME FIRST (give me clickable links and offer to open them so I can watch).
2. Explain in simple, jargon-free English exactly how those 5 videos were generated from start to finish.
3. Socratically teach me one step at a time how to get the best quality and speed from this studio, and proactively suggest saving reusable templates, baselines, or improved skills whenever we discover what works.
4. When I'm ready for my own product, interview me to fill out marketing_seed/ and run the user-in-the-loop Marketing Auto-Research RSI workflow (workflows/marketing_rsi_loop.py) until I'm thrilled with the marketing angles.
```

---

## Prompt 1 — Launch User-in-the-Loop Marketing Auto-Research (Open Seed RSI)

```text
Load `marketing-autoresearch-rsi` and `studio-socratic-onboarding`. Interview me in plain English (one quick question at a time) to populate `marketing_seed/BRAND_AND_CUSTOMER_SEED.md` and `marketing_seed/MARKETING_STYLE_SEED.md` for my business, then run Round 1 of `workflows/marketing_rsi_loop.py` via `run_workflow`. Pause after the round so I can review the proposed indirect UGC angles, give feedback, log what hits into `EXPERIMENT_LEDGER.json`, and upgrade our templates and skills until I'm satisfied.
```

---

## Prompt 2 — Full Indirect Organic TikTok UGC Campaign (From a Product URL)

```text
Using the Antigravity VFX Studio 5-stage pipeline (character-phenotype-studio, candid-broll-direction, broll-video-animation, vfx-post-studio), build 3 authentic indirect organic TikTok UGC video variations (modeled after the V2 showcase — zero QVC product-holding, zero "stop scrolling" / "tap below" pitch copy) for this product:

- Product URL: <PASTE_PRODUCT_URL>
- Target Audience: <AGE / DEMOGRAPHIC / DAILY PAIN POINT>
- Marketing Angle: <MAIN RELATABLE STORY HOOK>
- Core Benefit: <KEY BENEFIT STATEMENT>

Deliverables:
1. Extract clean, text-free product photos onto a neutral background.
2. Create and lock ONE consistent human creator tailored to the audience (`2K` + free local `4K` archival copy via `agvfx upscale4k`).
3. Generate and visually audit 6 paired 2K keyframes across 3 distinct everyday locations and outfits (Shot A from `[Locked Creator]`; Shot B from `[Shot A Keyframe, Clean Product]` showing the product naturally in real use).
4. Animate 6 unbroken 10s handheld takes in Google Flow (`Omni 1.2 Flash`, 20–22 spoken words/clip, identical voice lock, natural real-world ambient audio, zero background music).
5. Polish all 3 20s ads locally on GPU with `scripts/polish_1080p60.py` (`1080p60`, `bt709/tv`, `-14 LUFS`), verify `agvfx audit-fidelity` + `agvfx audit-audio` return `ALLOW`, and inspect extracted PNGs + 10 FPS cross-cut windows natively before delivering.
```

---

## Prompt 3 — Polish Existing Raw AI Video Clips to Camera-Footage `1080p60`

```text
Use the `vfx-post-studio` skill and `scripts/polish_1080p60.py` to turn these raw AI clips into camera-footage-grade `1080p60` masters:
- Clips: <PATHS_TO_RAW_MP4S>
- Output: <OUTPUT_MP4_PATH>

Enforce VFX-AX-06 ordering (clean 1080p -> tiled RAFT-Large 60fps FIRST -> Phase-2 CMOS camera grain AFTER -> -14 LUFS broadcast audio), verify `agvfx audit-fidelity` and `agvfx audit-audio` return `ALLOW`, and inspect 10 FPS frames natively before replying.
```

---

## Prompt 4 — Build & Validate a Git-DAG B-Roll Film Reel

```text
Use `broll-film-reels` and `candid-broll-direction` to build a 5-beat silent candid B-roll reel for <SUBJECT_AND_SCENE>. Generate `50%` Motion-Bridge pairs between high-displacement poses, commit the sequence with `agvfx reel-create`, verify `agvfx reel-validate` returns `ALLOW`, and inspect `reel_strip_1080p.jpg` before animating.
```

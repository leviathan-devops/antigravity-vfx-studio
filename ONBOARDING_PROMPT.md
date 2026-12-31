# Antigravity VFX Studio — Copy-Paste Starter Prompts

After running `./install.sh` and enabling the **`antigravity-vfx-studio`** plugin inside Antigravity, paste any of the prompts below straight into a new Antigravity chat.

---

## Prompt 1 — Full E-Commerce UGC Ad Campaign (From a Product URL)

```text
Using the Antigravity VFX Studio 5-stage pipeline (character-phenotype-studio, candid-broll-direction, broll-video-animation, vfx-post-studio), build a complete TikTok Shop + Shopify UGC ad campaign for this product:

- Product URL: <PASTE_PRODUCT_URL>
- Target Audience: <AGE / DEMOGRAPHIC / DAILY PAIN POINT>
- Marketing Angle: <MAIN HOOK>
- Core Benefit: <KEY BENEFIT STATEMENT>

Deliverables:
1. Extract clean, text-free product photos onto a neutral background.
2. Create and lock ONE consistent human avatar tailored to the audience (`2K` + local `$0` `4K` archival copy via `agvfx upscale4k`).
3. Generate and visually audit 2K keyframes anchored to `[Locked Avatar, Clean Product]` (using `[Shot 1 Keyframe, Clean Product]` for any same-room 2-shot cuts).
4. Animate 3 ad variations in Google Flow (`Omni 1.2 Flash`, single unbroken takes, 2.2–2.4 words/sec pacing, identical voice lock):
   - Ad 1: Classic 15s single-shot UGC confession holding the real product
   - Ad 2: 20s 2-shot same-room problem-to-relief narrative
   - Ad 3: 20s 2-shot outdoor pattern-interrupt wear/use test
5. Polish all 3 ads locally on GPU with `scripts/polish_1080p60.py` (`1080p60`, `bt709/tv`, `-14 LUFS`), verify `agvfx audit-fidelity` + `agvfx audit-audio` return `ALLOW`, and inspect extracted `10 FPS` frames + audio natively before delivering.
```

---

## Prompt 2 — Polish Existing Raw AI Video Clips to Camera-Footage `1080p60`

```text
Use the `vfx-post-studio` skill and `scripts/polish_1080p60.py` to turn these raw AI clips into camera-footage-grade `1080p60` masters:
- Clips: <PATHS_TO_RAW_MP4S>
- Output: <OUTPUT_MP4_PATH>

Enforce VFX-AX-06 ordering (clean 1080p -> tiled RAFT-Large 60fps FIRST -> Phase-2 CMOS camera grain AFTER -> -14 LUFS broadcast audio), verify `agvfx audit-fidelity` and `agvfx audit-audio` return `ALLOW`, and inspect 10 FPS frames natively before replying.
```

---

## Prompt 3 — Build & Validate a Git-DAG B-Roll Film Reel

```text
Use `broll-film-reels` and `candid-broll-direction` to build a 5-beat silent candid B-roll reel for <SUBJECT_AND_SCENE>. Generate `50%` Motion-Bridge pairs between high-displacement poses, commit the sequence with `agvfx reel-create`, verify `agvfx reel-validate` returns `ALLOW`, and inspect `reel_strip_1080p.jpg` before animating.
```

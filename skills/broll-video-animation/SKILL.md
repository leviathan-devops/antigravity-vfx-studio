---
name: broll-video-animation
description: Universal keyframe-to-video animation playbook for Google Flow (`Omni 1.2 Flash`) covering single-take narrative continuity, native speaking lip-sync & voice locking, word-count pacing, anti-filter prompting, and mandatory native 10 FPS visual/audio verification.
---

# Video Animation Playbook (`Omni 1.2 Flash` + Native 10 FPS Audit)

## 1. Core Single-Take Animation Laws
1. **ONE Continuous Narrative Take (Zero Timed Brackets):** NEVER write `[0-3s] / [3-6s] / [6-10s]` state-machine prompts — they trigger robotic 200ms expression snaps and stone-faced transitions. Describe ONE unbroken handheld shot with organic motivated behavior.
2. **Exact Starting-Frame Lock:** Attach your audited `9:16` `2K` keyframe as the single image ingredient in Flow `/video` (`Omni 1.2 Flash`, `720p`, `9:16`, `10s` or `15s`) and anchor the prompt explicitly to the exact person, wardrobe, room, lighting, and product in the reference image.
3. **Word-Count Pacing Law (Zero Cut-Off Sentences):** Natural conversational speech runs at `~2.2–2.4 words/sec`:
   - `10s` clip -> **`19–23` words** (finishes cleanly around `8.8–9.2s` with a natural breathing settle)
   - `15s` clip -> **`30–35` words** (finishes cleanly around `13.5–14.3s`)
4. **Cross-Clip Vocal Identity Lock:** Repeat the EXACT same concise acoustic voice profile across every clip belonging to the same avatar (age, warmth, cadence, close handheld iPhone mic acoustics, natural ambient room/outdoor sound, zero background music).
5. **Product & Object Permanence Lock:** Explicitly state that held or worn products (shoes, logos, bags, watches) remain completely solid, crisp, and undistorted with zero hand/finger warping.

## 2. Storyboard-Sheet Mode vs. Single-Keyframe Mode
- **Default (`single_1ingr`):** Best for talking-head UGC, authentic dialogue, and seated/walking camera-footage takes (`0%` grid leakage).
- **2-Ingredient Storyboard Sheet (`[hero_start, clean_16x9_borderless_grid]`):** Best for silent high-displacement choreography where the camera follows 4–8 planned beats in one unbroken `10s–15s` shot (use borderless `1920×1080` grids with zero text banners).

## 3. Mandatory Pre-Polish & Post-Polish Native Inspection
Never judge generated videos by static thumbnails. Inspect EVERY clip natively with frames AND audio (`10 FPS` inspection on final `1080p60` masters) verifying:
- Natural lip-sync, breathing, and stable facial bone structure (zero jaw stretching or stock grin)
- Zero audio distortion, echo-chamber artifacts, clipping, or clipped final syllables
- Zero logo/product/hand morphing or sudden background warping
- Smooth `60 FPS` motion with zero interpolation strobe or Vaseline blur

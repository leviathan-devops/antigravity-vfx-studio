---
name: character-phenotype-studio
description: Universal consistent-character generation & multi-reference identity-lock workflow (`Nano Banana 3` via zero-burn authenticated Flow/Gemini Ultra or local API). Establishes locked master portrait anchors, product-reference isolation, proportion/wardrobe consistency, and local $0 4K neural super-resolution (`RealESRGAN_x2plus`).
---

# Character Phenotype Studio — Universal Consistent Avatar Workflow

## 1. The Identity-Lock Rule (Never Generate Characters From Scratch Per Shot)
To keep one unmistakably consistent human across multiple ads, scenes, and camera angles:
1. **Step 1 — Generate & Lock One Master Identity Anchor (`2K` `9:16` or `3:4`):**
   - Generate `x2` candidates in raw, unretouched natural daylight (zero studio ring-light HDR gloss, real pores, natural age-appropriate skin texture, relaxed warm expression, zero stock-photo 16-tooth grin).
   - Inspect both natively at full resolution and lock ONE single winner (`avatar_canon/AVATAR_CANON_MASTER_2K.jpg`).
   - Upscale an archival `4K` master locally at `$0.00` via `python3 -m vfx_studio.cli upscale4k`.
2. **Step 2 — Isolate Product / Prop References Cleanly:**
   - Before attaching a product photo (shoes, bottles, devices), crop out ALL website banners, marketing text, badges, and arrows onto a clean neutral/white background (`product_refs/product_clean_isolated.jpg`) so the image model never leaks infographic text into candid scenes.
3. **Step 3 — Multi-Ingredient Anchoring (`[Avatar Master, Clean Product Ref]`):**
   - Attach **Image 1 = Locked Avatar Master** and **Image 2 = Isolated Product Reference** for EVERY scene keyframe.
   - Keep wardrobe, hair, jewelry/watch, lighting physics, and camera lens consistent (`26mm` natural smartphone optics for UGC; `50mm/85mm` level waist-to-chest height for full-body shots — never overhead 45° angles that foreshorten legs).
   - For multi-shot ads inside the same room (e.g., pain hook -> step-in relief), anchor Shot 2 to **Shot 1's generated keyframe + Product Reference** so walls, floors, furniture, and daylight match 100%.

## 2. Anti-AI-Gloss & Real-Human Texture Checklist
Inspect every keyframe natively at full resolution before animating:
- **Real Skin & Optics:** Natural pores, authentic age-appropriate lines, soft overcast/window daylight, natural shadows — reject waxy airbrushed glow or HDR orange cast.
- **Exact Product Fidelity:** Every logo, color block, sole contour, and texture matches the real product photo (zero garbled text or hallucinated emblems).
- **Anatomy & Hands:** Clean 5-finger natural grips, natural wrist/watch placement, realistic weight distribution on floors/sidewalks.
- **Room & Wardrobe Continuity:** Exact same outfit, accessories, and architectural backdrop across shots within the same ad.

## 3. Local 4K Archival Upscaling (`$0.00`)
```bash
python3 -m vfx_studio.cli upscale4k --input keyframes/shot_01_2k.jpg --out keyframes/shot_01_4k.jpg
```

# VFX OPERATOR COMMAND MANUAL — 30% HUMAN FIELD GUIDE & SURGICAL LEXICON

> **Document Class:** Operator Field Guide & Surgical Directive Lexicon (Paired with 70% Agent Canon `cards/VFX-AX-01..12` and `vfx-post-studio/SKILL.md`)
> **Version:** `1.0.0` · **Effective Date:** `2026-12-30`
> **Target Standard:** `1080×1920` / `1920×1080 @ 60fps` · RTX 4080 (`12.45 GB` VRAM) · NVDEC/NVENC Mandatory · BT.709 Limited Range (`tv`)
> **Companion Master Reference:** [`GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md`](file://./docs/GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md)

---

## 1. How To Use This Manual (Zero Memorization Required)

You do **not** have to talk like a Hollywood colorist or memorize FFmpeg flags. Talk naturally in your normal dictated voice — **`vfx_translator` (`<decision-endpoint>` Structured Decision Router)** automatically translates your raw prose into exact VFX-Supervisor directives and `PhaseRecipe` JSON, pulling only the triggered `VFX-AX-*` laws from disk.

Use this manual for two things:
1. **Spot defects with your own eyes in 5 seconds** (Section 2: the 8 Silent Killers visual cheat sheet).
2. **Know what post-production CAN do surgically vs. when to splice multiple clips ("Franken-Clip Surgery") vs. when to re-roll raw Omni** (Sections 3–5).

```text
  YOUR RAW PROSE (Dictation)
             │
             ▼
  vfx_translator (<decision-endpoint> · ~200 ms · ZERO regex)
     ├──▶ Supervisor Directive (grounded in VFX-AX-01..12)
     └──▶ PhaseRecipe JSON ──▶ vfx-studio (RTX 4080 1080p60)
                                 ├── Phase 0: Commit A0 (once!)
                                 ├── Phase 1: Cold-Swapped Leaf Edit
                                 └── Phase 2: NVENC + FTA -Inf Gate
```

---

## 2. The 8 Silent Killers of VFX Photorealism — Visual Field Guide

When an edited clip looks "AI", "pasted", "rubbery", or "off" — match what your eyes see below to the exact silent killer and the mechanical law that fixes it:

| # | What Your Eyes See (1st-Order Symptom) | Killer Name & Axiom | Why It Broke (2nd-Order Root Cause) | What Cascades Next (3rd-Order Damage) | What the Agent Fixes |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | Dark muddy ring around blurred edges; highlights turn gray when brightened | **sRGB Gamma Blend** (`VFX-AX-01`) | Blended/blurred `uint8` sRGB pixels (`0.5^2.2 = 0.218` photons — 57% missing light!) | Downstream LAB matcher over-brightens the dark edge -> glowing double halo | Convert `uint8 -> float32` linear-light BEFORE all math; OETF AFTER |
| **2** | Black dress turns milky charcoal or crushed void; brightness pops at splice cut | **BT.709 Range / Matrix Shift** (`VFX-AX-02`) | Mixed Full (`0..255`) and Limited `tv` (`16..235`) or dropped `-colorspace bt709` | Phone players guess `bt601`, shifting skin green/orange + 10% luma jump | Lock `in_range=full:out_range=tv:out_color_matrix=bt709` + stream tags |
| **3** | Sticker cutout edge; black outline on wispy hair or silk edges | **Alpha Halo / Binary Mask** (`VFX-AX-03`) | Warped straight RGB next to black border or skipped soft `MatAnyone` alpha | Double-premultiplication bakes dark ring permanently into edge pixels | Premultiply `alpha * C_fg_lin` before warp; refine hair with soft alpha |
| **4** | Necklace chain bends like rubber; wine glass wobbles; fingers melt into dress | **Occluder Z-Order Violation** (`VFX-AX-04`) | Warped a 2D ROI without clamping foreground depth-closer objects to `0 px` | Eye spots rigid-object distortion in `<150 ms` -> instant fake-camera trigger | Subtract foreground holdout mattes (`hands`, `hair`, `necklace`, `glass`) |
| **5** | Garment or silk moves like stretched 2D Photoshop Liquify; shine stays painted on | **Unlit 2D Rubber Warp** (`VFX-AX-05`) | Shifted `(x, y)` coordinates without rolling specular highlight & contour shadow | Even exact RK4 phase lag (`83 ms`) reads as flat sticker wobble | Fuse normal-tilt `±4–6%` linear-light specular/shadow roll in same CUDA pass |
| **6** | Edited face, strap, or bust looks like smooth waxy plastic pasted on grainy footage | **MTF / Grain Collapse** (`VFX-AX-06`) | `grid_sample` / `ProPainter` / `LivePortrait` low-pass filtered out sensor grain | Sharp texture cliff exposes exact matte rectangle in 1 frame | Degrain -> Edit low-freq -> match high-freq Laplacian MTF -> Regrain |
| **7** | Still frame looks spotless, but 60fps playback buzzes/boils or flashes | **Temporal Flicker / Drift** (`VFX-AX-07`) | Independent per-frame masks/color gains or unclamped optical flow | Invisible on PNG spot checks; immediately distracts during 60fps motion | Forward-backward flow occlusion clamp + cosine sliding windows + smooth gains |
| **8** | Click at cut, dead digital silence between words, or lips/laugh off-beat | **Audio Seam / Sync Drift** (`VFX-AX-08`) | Hard-cut audio with video or stripped ambient terrace room tone | Ear catches 10 ms ambient dropout faster than the eye catches pixel flaws | `Demucs v4` stem split + untouched room-tone bed + 30–80 ms crossfades |

---

## 3. Operator Command Lexicon (Your Natural Voice -> Surgical VFX Directives)

Say it however you naturally say it. This is the exact mapping the Fractal VFX Translator (`<decision-endpoint>` System One) resolves deterministically:

| How You Say It (Raw Dictated Prose) | Active Defect / Lock Bits Fired | Triggered Canon Cards | Exact GPU Pipeline Execution |
| :--- | :--- | :--- | :--- |
| *"Her silk scarf and jacket look stiff like plastic when she laughs, don't mess up her necklace or hair"* | `rigid_surface_warp=1` · Locks: `jewelry_necklace`, `hair_strands` | `VFX-AX-01, 04, 05, 06, 09, 11` | `MACRO-VIDEO-POLISH` · Phase 1C fused RK4 ODE (`f_n=2.6 Hz`, `zeta=0.34`) + linear specular roll + holdout clamp on necklace/hair + regrain |
| *"The dress strap glitches/morphs for a second around 3.2s"* | `glitch_roi=1` · `time_span=(valid:true, 2.7..3.7s)` | `VFX-AX-01, 04, 06, 07, 12` | `MACRO-VIDEO-POLISH` · Padded ROI crop (`<20%` area) -> `ProPainter` temporal flow-inpaint -> MTF/grain parity -> NVENC `bt709/tv` |
| *"She drops into a cold neutral stone face after saying stop it, keep the warm smile"* | `micro_expression_drop=1` · Lock: `face_identity`, `eyes_teeth` | `VFX-AX-01, 03, 06, 07, 12` | `MACRO-VIDEO-POLISH` · `LivePortrait` micro-expression lift (`<=15°` envelope) OR splice warm-smile donor beat (`VFX-AX-10`) |
| *"Take her smile from clip B and the dress motion from clip A, throw away the rest"* | `multi_clip_splice=1` · Locks: `hair_strands`, `face_identity` | `VFX-AX-01, 02, 03, 04, 06, 07, 08, 10` | `MACRO-MULTI-CLIP-SPLICE` · Affine/CoTracker camera align -> premult linear soft alpha -> local LAB/luma match -> MTF/grain parity -> Z-sorted hair overlay |
| *"Lower the neckline slightly / let the thin strap slip a bit more naturally"* | `rigid_fabric=1` · Locks: `hands_fingers`, `jewelry_necklace` | `VFX-AX-04, 05, 06, 11, 12` | Local geometric micro-warp + `NVIDIA Warp` / RK4 spring cloth slide within existing skin/fabric pixel envelope (`<=15 px` local shift) |
| *"Fix the lighting and skin texture on this still photo, looks washed out"* | `color_washout=1`, `plastic_grain=1` · `media_domain=photo` | `VFX-AX-01, 02, 06, 09` | `MACRO-PHOTO-RETOUCH` (`frames=1`, skips flow/audio) -> linear-light grade + frequency-separated pore/grain restore |
| *"There's a weird click and the ocean ambiance cuts out when she stops talking"* | `audio_hiss=1` · `media_domain=audio` | `VFX-AX-08` | `MACRO-AUDIO-MASTER` -> `Demucs v4` vocal/ambient separation + continuous room-tone floor + equal-power crossfades (`-16 LUFS`, `<= -1 dBTP`) |
| *"Drop the bounce 20% and warm the specular on the previous render"* | `rigid_surface_warp=1` · `--resume-from phase1` | `VFX-AX-05, 09` | Mounts immutable Phase-0 `Commit A0` from SQLite `WorkLedger` (`0.0 s` re-decompile!) -> re-runs Phase 1 only in seconds |

---

## 4. Multi-Clip Compositional Splicing ("Franken-Clip Surgery") Playbook

This is your highest-leverage workflow hack against AI video randomness: **never wait for one miracle roll where every single body part, expression, hand, and dress strap succeeds in the same 10-second take.**

```text
  Clip A (Base Plate)     Clip B (Donor Face)     Clip C (Donor Hand/Dress)
  Great body + candles    Perfect warm smile      Clean wine glass + strap
         │                        │                         │
         └──────────────┬─────────┴────────────┬────────────┘
                        ▼                      ▼
            [Camera/CoTracker Align]   [Soft Alpha + Holdouts]
                        │                      │
                        └──────────┬───────────┘
                                   ▼
            [Linear-Light LAB + Specular + MTF/Grain Harmonize]
                                   │
                                   ▼
            [Z-Order Foreground Hair/Necklace Re-Over + Room Tone]
                                   │
                                   ▼
               [ONE Flawless 1080p60 Master · Discard Rest]
```

**5 Rules That Make Franken-Clip Splices 100% Invisible:**
1. **Lock the Camera Framing Across Takes:** Generate Clip A, B, and C from the **same keyframe / tripod framing** so affine camera registration residual stays `< 1.0 px`.
2. **Pick One Master Base Plate:** Choose the take with the best global lighting, background, and silhouette as Clip A; only borrow *localized* regions (`face/smile`, `hand/glass`, `collar/fabric`) from Clip B/C.
3. **Never Splice Across a Hard Edge in sRGB:** Every splice boundary feathers across `12–28 px` in **premultiplied linear-light float32** (`VFX-AX-01` + `VFX-AX-03`).
4. **Match Illumination & Grain to the Base Plate:** Donor clips inherit Clip A's local boundary warmth/luminance AND sensor grain sigma (`VFX-AX-06`), temporally smoothed so the seam never pulses at 60fps (`VFX-AX-07`).
5. **Re-Overlay Foreground Occluders + Keep One Audio Bed:** Foreground hair strands, necklaces, and wine glass rims from Clip A sit *on top* of the spliced donor (`VFX-AX-04`), and one unbroken ambient terrace bed runs underneath (`VFX-AX-08`).

---

## 5. Honest Geometric Envelope: Post-Production vs. Raw Generation

| Task | Post-Production (`vfx-gpu-studio`) | Multi-Clip Splice | Raw Generation (Omni / Image Gen) |
| :--- | :---: | :---: | :---: |
| Deformable-surface & cloth inertia (`VFX-MPSE-02` + specular roll) | **BEST** (exact ODE, 0 filters) | — | Avoid (inconsistent / filtered) |
| Erasing localized glitches (`<20%` frame: straps, extra fingers, pops) | **BEST** (`ProPainter` ROI) | Good fallback | Overkill (loses good acting) |
| Micro-expressions (`±15–20°`: warming smile, fixing stone-face, blinks) | **BEST** (`LivePortrait`) | **BEST** (donor take) | Only if acting totally failed |
| Subtle strap slip / slightly lower neckline (within existing geometry) | **YES** (local warp + Warp cloth) | **YES** (donor clip) | Better for large wardrobe changes |
| Swapping outfits / rendering wholly unseen geometry / 90° unseen head angle | **NO** (cannot conjure unseen pixels) | Only if donor has pixels | **REQUIRED** (must generate pixels first) |

---

## 6. Quick STT Repair Reference (Automatic — Handled Inside `vfx_translator`)

`vfx_translator/stt_repair.py` automatically normalizes common iOS/Whisper dictation garbles *before* System One `<decision-endpoint>` classification (strictly literal wire-format repair, zero semantic regex):
- `"Card Store"` / `"axiom store"` -> `Axiom Card Store` · `"fee ramp"` / `"v ram"` -> `VRAM` · `"deep grain"` -> `degrain`
- `"alpha map"` -> `alpha matte` · `"Cython script"` / `"psycho script"` -> `Psychoscript` · `"in vank"` / `"n venk"` -> `NVENC` · `"n v deck"` -> `NVDEC`
- `"pro painter"` -> `ProPainter` · `"live portrait"` -> `LivePortrait` · `"co tracker"` -> `CoTracker3` · `"sam two"` -> `SAM 2.1`

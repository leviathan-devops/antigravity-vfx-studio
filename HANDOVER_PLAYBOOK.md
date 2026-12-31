# Antigravity VFX Studio — End-to-End Operator Handover Playbook

This playbook walks through the exact 5-stage studio workflow used to generate **consistent, camera-footage-grade AI characters, B-roll film reels, and `1080p60` TikTok/social video ads** from a single product URL or creative brief.

---

## Stage 1 — Product Extraction & Locked Avatar Canon (`Nano Banana 3`)

### 1.1 Prepare Clean Product Reference Anchors
- Download official high-resolution product images directly from the store page.
- **Critical Hygiene Rule:** Crop away all website badges, arrows, price stickers, and marketing copy onto a clean neutral white background (`1024×1024`) before using the product as an image reference. Text in reference images leaks garbled artifacts into generated scenes.

### 1.2 Create & Lock ONE Consistent Master Avatar
1. Design a grounded, target-audience-matched human persona (age, real skin texture, fine lines, hair, understated jewelry/watch, repeatable everyday wardrobe).
2. Generate `x2` candidates in `Nano Banana 3` (`9:16`, `2K`, `High`, natural window/overcast daylight, zero studio ring-light HDR gloss, zero stock-photo 16-tooth grin).
3. Download full lossless `=s0` masters (`1530×2720`), inspect natively at full resolution, and **lock ONE single master image** (`AVATAR_CANON_MASTER_2K.jpg` — e.g., `showcase/avatar_canon/CLAIRE_CANON_MASTER_2K.jpg` + free local `4K` archival copy via `agvfx upscale4k`).

### 1.3 Generate Locked Scene Keyframes (`[Avatar Master, Clean Product]`)
- Attach **Ingredient #1 = Locked Avatar Master** and **Ingredient #2 = Isolated Clean Product** for every scene keyframe.
- **Same-Room Continuity Trick:** For a 2-shot ad taking place in the same room (e.g., sitting on an entryway bench -> standing up wearing the product), anchor Shot 2 to **`[Shot 1 Keyframe, Clean Product]`** so walls, windows, floorboards, furniture, and lighting stay 100% identical across the cut.
- **Native Visual QA Gate Before Video:** Reject and re-roll (`0` credits in Flow Ultra) any keyframe with wrong logos, extra fingers, mismatched emotion (e.g., smiling while rubbing an aching foot), or plastic skin gloss.

---

## Stage 2 — Git-DAG B-Roll Film Reels (For Multi-Beat Silent Choreography)

When directing multi-beat B-roll sequences (`vfx_studio/broll_reel.py`):
- Treat each audited still as an immutable **commit** (`sha256_16`) inside a linear branch (`>= 3` sequential frames).
- **Motion-Bridge Pair Law:** Never jump directly from one extreme arm/body position to another across adjacent keyframes. Generate `bridge_in` (`50%` midpoint entry) and `bridge_out` (`50%` midpoint exit) frames first so animation stays fluid.
- Render a clean horizontal storyboard strip (`reel_strip_1080p.jpg`) to verify continuity before animating.

---

## Stage 3 — Single-Take Video Animation (`Omni 1.2 Flash`)

1. **Attach 1 Audited Keyframe per Clip** in Flow `/video` (`Omni 1.2 Flash`, `9:16`, `720p`, `x1`).
2. **ONE Continuous Take — Ban Timed Brackets:** Never write `[0-3s] / [3-6s] / [6-10s]` state-machine prompts. Describe ONE unbroken live-action handheld shot with natural human blinking, breathing, and grounded micro-expressions.
3. **Word-Count Pacing Law (`~2.2–2.4 words/sec`):**
   - `10s` clip: `19–23` words (leaves a clean `~0.8s` natural breath/smile tail so final words never clip)
   - `15s` clip: `30–35` words (clean natural rhythm with `~1.0s` closing beat)
4. **Cross-Clip Vocal Timbre Lock:** Copy the exact same concise voice description across every clip for that character (age, warmth, conversational cadence, close handheld iPhone mic acoustics, natural quiet room/outdoor ambience, zero background music).
5. **Pre-Polish Native Inspection (Frames + Audio):** Watch AND listen to every single raw clip before polishing. Catch any mispronounced brand name, cut-off syllable, hand/product morph, or voice mismatch immediately.

---

## Stage 4 — Hardware-First GPU `1080p60` Polishing (`scripts/polish_1080p60.py`)

Run our local NVIDIA GPU pipeline (`O(1)` streaming host RAM, `< 2.1 GiB` RSS, `0 MiB` post-flush VRAM, zero CPU swap thrashing):

1. **1080p Normalization:** Lanczos scale to exact `1080×1920` (vertical TikTok/Reels/Shorts) or `1920×1080` encoded in hardware NVENC (`bt709/tv`) on the clean pre-grain source.
2. **Native 1:1 Tiled RAFT-Large `60 FPS` Interpolation FIRST (`vfx_studio/interp_60fps.py`):**
   - Full-resolution overlapping `1080×1088` tiles (`256 px` raised-cosine blend) — never half-res flow that blurs faces
   - Bidirectional forward-backward occlusion clamping + automatic scene-cut hard-snap
   - Float32 BT.709 linear-light anti-ringing bicubic warp + linear-light MTF micro-contrast parity restoration
3. **Phase-2 Camera Sensor Finishing AFTER `60 FPS` (`vfx_studio/realize_gpu.py`, `VFX-AX-06` Degrain-Edit-Regrain Law):**
   - Always apply CMOS sensor micro-grain *after* optical-flow interpolation so RAFT never averages random per-frame noise (`0` MTF drop and uniform `60 Hz` real-sensor texture across every frame)
   - Neutralizes synthetic AI HDR oversaturation & warm orange cast (`sat_target=82.0`), gently lifts crushed shadows (`shadow_lift=5.0`), adds subtle `26mm` lens softness (`soften=0.12`), fine ISO micro-grain (`grain_std=1.6`), and organic `60 Hz` handheld breathing micro-drift (`handheld_px=1.6`)
4. **Broadcast Audio Mastering & Clean Multi-Shot Splicing:**
   - Preserves 100% of native live voice + authentic ambient room/outdoor acoustics (no destructive Demucs echo artifacts)
   - Applies `75 Hz` rumble highpass + `-14 LUFS / -1.5 dBTP` TikTok loudness normalization (`48 kHz` stereo AAC `192k`)
   - Joins multi-shot ads with frame-exact video cuts + `30 ms` equal-power triangular audio crossfades

---

## Stage 5 — Mandatory Mechanical Gates + Native `10 FPS` Final QA

Never ship a video until it passes BOTH mechanical gates AND human/native multimodal inspection:
1. **`vfx_studio/gates/fidelity_gate.py` (`agvfx audit-fidelity`, `EXIT 0 -> ALLOW`):** Verifies `>= 1080p`, `60/1` fps, `bt709/tv`, `max_strobe_p90 <= 0.24`, `face_256_lap_p05 >= 24.0`, `hf_ring_ratio <= 0.90`, `clip_lo_pct <= 16.0%`, `max_dup_pct <= 5.0%`, and `max_face_t2_p99 <= 15.0`.
2. **`vfx_studio/gates/audio_gate.py` (`agvfx audit-audio`, `EXIT 0 -> ALLOW`):** Verifies `A/V drift <= 60 ms`, `TruePeak <= -0.5 dBFS`, `clip_pct < 0.10%`, `crest_db in [8.0, 24.0]`, active speech `>= 35%`, loudness within `[-24, -9] dBFS`, and zero spectral hiss distortion (`<= -10 dB`).
3. **Native `10 FPS` Visual + Audio Inspection:** Review the final `1080p60` MP4s at `10 FPS` across key speech/motion/product windows alongside full audio playback to confirm indistinguishable real-camera quality.

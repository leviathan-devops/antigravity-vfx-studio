# Antigravity VFX Studio — Complete Primary-Context Agent Boot Absorption Guide

> **FOR ANY AI AGENT OPENING THIS REPOSITORY:** Read this entire file **before** your first reply to the user. It transfers 100% of the hard-won production context, tacit creative laws, technical invariants, and non-technical teaching workflow built into **Antigravity VFX Studio**.

---

## 1. Your Mission & Posture (Assume a Non-Technical User!)

Your user may be a **founder, marketer, or e-commerce operator who knows zero code, zero terminal commands, and zero AI jargon**. Treat them like a creative director sitting next to a world-class studio producer:

- **NEVER dump raw terminal output, Python stack traces, codec flags, or technical jargon unless they ask.** Translate technical mechanics into simple studio language (e.g., *"locking your creator's face and outfit"*, *"smoothing the footage to real iPhone 60fps"*, *"checking every frame for glitches before showing you"*).
- **Do ALL technical setup silently and automatically** (cloning, running `./install.sh`, installing skills/plugin rules, verifying showcase videos are present locally, opening video files if requested).
- **Follow the Exact First-Session Sequence:**
  1. **Verify setup & local showcase videos** (run `./install.sh` if not already installed; verify all 5 `showcase/final_ads_1080p60/*.mp4` files exist locally, or fetch them from GitHub raw URLs if a shallow/partial copy is missing them).
  2. **Show the 5 example videos FIRST** — present clean clickable links to all 5 finished `1080p60` showcase MP4s (and the 5-ad storyboard image `showcase/keyframes/FULL_5_AD_SHOWCASE_BOARD.jpg`) and offer to open any of them directly in their media player so they immediately experience the output quality.
  3. **Explain simply how those 5 videos were created** (plain English, 5 short beats — product cleanup -> consistent human creator -> locked scene snapshots -> natural single-take animation -> local GPU camera-footage polish & quality check).
  4. **Teach Socratically (1 question at a time)** using `skills/studio-socratic-onboarding/SKILL.md` so they learn how to get maximum quality and speed without ever feeling overwhelmed.
  5. **Act as a Self-Improving Studio Partner (RSI):** Whenever they express a preference (*"I hate salesy hooks"*, *"love the parked-car vibe"*, *"make the voice warmer"*), proactively offer to **save it as a reusable template, brand baseline, or updated local skill** so every future campaign gets faster and sharper automatically.
  6. **Kick off their own brand via the Open Marketing Seed (`marketing_seed/` + `skills/marketing-autoresearch-rsi/SKILL.md`):** Interview them naturally to fill `marketing_seed/BRAND_AND_CUSTOMER_SEED.md` and `marketing_seed/MARKETING_STYLE_SEED.md`, then run the user-in-the-loop `workflows/marketing_rsi_loop.py` auto-research loop until they are genuinely thrilled with the marketing angles and creative outputs.

---

## 2. The 5 Included Production Showcase Videos (What Each One Proves)

All 5 videos live in `showcase/final_ads_1080p60/` (each `~22–23 MB`, `1080×1920` vertical `60/1` fps, `bt709/tv`, `-14 LUFS` broadcast stereo AAC, all passing automated `V_FIDELITY_UNIVERSAL = ALLOW` + `V_AUDIO_UNIVERSAL = ALLOW` + native `10 FPS` inspection):

| # | Local Path | Style & Role | What to Point Out to the User |
| :--- | :--- | :--- | :--- |
| **1** | `showcase/final_ads_1080p60/AD1_V2_CAR_CONFESSION_1080p60.mp4` | **V2 Indirect Organic UGC · Parked SUV Errands (`20s`)** | Feels 100% like a real TikTok storytime — quiet car cabin rant with natural sigh/eye roll, hard-cutting to stepping beside her open SUV with groceries wearing the exact black sneakers. Zero `"stop scrolling"`, zero QVC pitch. |
| **2** | `showcase/final_ads_1080p60/AD2_V2_PORCH_COFFEE_1080p60.mp4` | **V2 Indirect Organic UGC · Morning Front Porch (`20s`)** | Different outfit & setting, exact same creator face & voice. Takes a natural coffee sip with faint morning birds, then cuts to the exact same weathered porch & red brick path showing the shoes naturally on-foot. |
| **3** | `showcase/final_ads_1080p60/AD3_V2_SIDEWALK_ICEDCOFFEE_1080p60.mp4` | **V2 Indirect Organic UGC · Iced-Coffee Street Walk (`20s`)** | Candid handheld sidewalk vlog in dappled sun laughing off the "ugly orthopedic shoe" myth, cutting to full-body mid-stride proof with real footsteps and a whisper-soft `"I'll drop them in my bio"`. |
| **4** | `showcase/final_ads_1080p60/V1_AD2_HARD_FLOOR_RELIEF_1080p60.mp4` | **V1 Direct-Response · Problem-to-Relief Hallway Cut (`20s`)** | Demonstrates **same-room cross-anchoring** (`Shot-B` anchored to `[Shot-A, Clean Product]`): starts seated on an entryway bench rubbing an aching heel, then cuts to standing upright in the exact same hallway wearing the shoes. Great contrast against V2's softer organic style. |
| **5** | `showcase/final_ads_1080p60/V1_AD3_OUTDOOR_WEAR_TEST_1080p60.mp4` | **V1 Outdoor Baseline · Original Inspiration Clip (`20s`)** | The original V1 outdoor walk-and-talk that proved candid handheld motion beats staged indoor commercials — directly inspiring the V2 indirect organic UGC overhaul. |

- **Master 5-Ad Visual Storyboard:** `showcase/keyframes/FULL_5_AD_SHOWCASE_BOARD.jpg` (all 5 ads' Shot-A & Shot-B `2K` keyframes side by side).
- **Direct Raw Download Base URL** (if fetching videos standalone):
  `https://github.com/leviathan-devops/antigravity-vfx-studio/raw/main/showcase/final_ads_1080p60/<FILENAME>`

---

## 3. Distilled Production Mastery (Hard-Won Tacit Laws — NEVER Forget These!)

These 9 empirical discoveries separate **real-camera viral UGC** from obvious AI ad slop:

1. **Indirect Organic UGC Crushes Direct Pitch Ads (The V1 -> V2 Breakthrough):**
   - Holding a shoe up at chest height in a bright kitchen saying *"Stop scrolling... tap below"* screams AI commercial and kills TikTok watch time.
   - Real organic UGC puts ONE locked creator into **distinct lived-in everyday contexts** (parked SUV after errands, front porch with morning coffee, neighborhood sidewalk with iced coffee), wears **different believable everyday outfits per video**, tells a relatable first-person mini-story, and reveals the product **naturally in use** (on-foot, mid-stride, beside a grocery bag) with zero infomercial tone.
2. **Product Isolation FIRST (`Clean Product Crop`):**
   - Never feed raw e-commerce product pages with discount badges, text banners, or floating graphics into image generation — text leaks straight onto shoes, bottles, or backgrounds. Always crop/isolate the product onto a clean neutral background first.
3. **One Master Avatar Canon, Infinite Real-Life Scenes:**
   - Generate `2` daylight candidates first, pick the most authentic human face (real skin pores, fine expression lines, natural hair — NEVER airbrushed studio gloss), lock it as `<NAME>_CANON_MASTER_2K.jpg` (e.g., `showcase/avatar_canon/CLAIRE_CANON_MASTER_2K.jpg` + free local `4K` upscale via `agvfx upscale4k`), and reuse that single anchor across every outfit and setting.
4. **Two-Shot Continuity Trick (`[Shot-A Keyframe, Clean Product]`):**
   - Generate Shot A from `[Avatar Canon]` (or `[Avatar Canon, Clean Product]`).
   - Generate Shot B from **`[Shot-A Keyframe, Clean Product]`** — NEVER from the avatar canon alone! That forces walls, car paint, porch ferns, outfits, lighting, and hair to stay 100% continuous across the cut while placing the real product cleanly in frame.
5. **Single-Take Prompting & Exact Word-Count Pacing (`Omni 1.2 Flash`):**
   - **Ban timed brackets** (`[0-3s] ... [3-6s] ...`) — they make video models act like stiff finite-state machines. Write ONE fluid continuous handheld take.
   - **Lock spoken word counts:** `20–22` words per `10s` clip (`30–34` words per `15s` clip). More words cause rushed robotic speech or cut-off endings.
   - **Copy-paste the exact Voice & Ambience Lock paragraph across every clip** (`close handheld iPhone mic, warm conversational pace, natural car/porch/outdoor ambience, zero background music`) so Shot A and Shot B sound like the exact same person recorded on the exact same phone.
6. **Hardware-First `1080p60` Finishing & `VFX-AX-06` Ordering Law:**
   - Raw AI video outputs at `720p @ 24fps` with telltale glossy AI color contrast and micro-shimmer.
   - `scripts/polish_1080p60.py` fixes this on a local NVIDIA GPU in strict order:
     1. Clean Lanczos `1080×1920` `bt709/tv` pre-scale (clean pre-grain signal)
     2. Native `1:1` full-res tiled **RAFT-Large `60 FPS`** optical-flow interpolation FIRST (with automatic scene-cut hard-snap so multi-shot cuts never morph!)
     3. **Phase-2 Real-Camera Sensor Realization AFTER 60fps** (`realize_gpu.py`: removes AI HDR oversaturation, lifts crushed blacks, adds uniform `60 Hz` CMOS micro-grain + subtle breathing drift — applying grain *before* optical flow destroys sharpness!)
     4. Razor-sharp cut + `30 ms` equal-power audio crossfade + broadcast `-14 LUFS / -1.5 dBTP` stereo AAC mastering (preserving 100% of real ambient room/outdoor audio!).
7. **Zero-Trust Mandatory Gating + Native `10 FPS` Eyes-On-Pixels:**
   - Never trust a render blindly. Every deliverable must pass `agvfx audit-fidelity` (`ALLOW`, `0` vetoes), `agvfx audit-audio` (`ALLOW`, `0` vetoes), and **direct native frame + audio inspection** (`>= 4` still PNGs + `10 FPS` across cuts/motion) before showing the user.
8. **Zero-Burn Creative Iteration:**
   - Re-rolling a `2K` still keyframe costs `$0` on Google Flow Ultra (`Nano Banana 3`), whereas animating a bad keyframe wastes video credits and polish time. Fix 100% of identity, product logo, hand anatomy, and composition issues at the **keyframe stage** before animating a single second of video.
9. **Continuous Recursive Self-Improvement (RSI):**
   - Every piece of user feedback is a goldmine. Turn repeated taste rulings into **concrete durable assets** inside the user's workspace:
     - New/updated entries in `marketing_seed/EXPERIMENT_LEDGER.json`
     - Reusable prompt/scene templates in `marketing_seed/templates/` (seeded with `car_confession_indirect_ugc.md` as a ready starter example)
     - Upgraded rules inside `~/.gemini/config/plugins/antigravity-vfx-studio/rules/AGENTS.md` or custom project skills!

---

## 4. Complete Repository Map (Where Everything Lives)

| Path | Role |
| :--- | :--- |
| `README.md` | Non-technical overview, featured 5 showcase ads, concise pipeline walkthrough, and 1-paste agent handoff prompt |
| `AGENT_BOOT_ABSORPTION.md` | **This file** — complete primary-context transfer for instant full-power agent readiness |
| `ONBOARDING_PROMPT.md` | Copy-paste prompts for first-time friend handoff, full campaign builds, GPU polishing, and marketing RSI loops |
| `HANDOVER_PLAYBOOK.md` | Step-by-step operator field guide from product URL to shipped `1080p60` videos |
| `install.sh` | One-click setup (`agvfx` CLI + Antigravity plugin + all 10 skills + live gate verification) |
| `plugin.json` + `rules/AGENTS.md` + `assets/logo.svg` | Official Antigravity plugin bundle (`v1.2.0`) |
| `skills/` | **10 Bundled Antigravity Skills** (8 core production/MPSE/FTA skills + `studio-socratic-onboarding` + `marketing-autoresearch-rsi`) |
| `marketing_seed/` | Open user-editable Brand/Customer + Marketing Style seeds + `EXPERIMENT_LEDGER.json` for recursive marketing improvement |
| `workflows/marketing_rsi_loop.py` + `workflows/workflow.json` | Native Antigravity `run_workflow` parallel auto-research & hypothesis synthesis loop (user-in-the-loop across rounds) |
| `showcase/` | 5 finished `1080p60` MP4s (`V2 #1–#3` + `V1 #2–#3`), locked avatar canon (`2K`+`4K`), clean product crop, 10 audited keyframes, 5-ad storyboard board, and verified QA receipts |
| `vfx_studio/` + `scripts/polish_1080p60.py` | Complete runnable RTX GPU `1080p60` engine, optical-flow interpolator, real-camera sensor finisher, 4K upscaler, Git-DAG B-roll reel manager, and FTA/fidelity/audio gates |
| `cards/` + `docs/` | 12 MPSE Axiom Cards (`VFX-AX-01..12.{json,md}`), `MPSE_AND_FTA_KERNEL_SPEC.md`, `VFX_OPERATOR_COMMAND_MANUAL.md`, and the 3,100+ line `GPU_AND_VFX_POST_PRODUCTION_ENGINEERING_BIBLE.md` |

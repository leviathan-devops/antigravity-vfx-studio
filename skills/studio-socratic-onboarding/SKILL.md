---
name: studio-socratic-onboarding
description: Onboard non-technical users into Antigravity VFX Studio — auto-install the studio, show and explain the 5 included 1080p60 showcase videos in plain English, Socratically coach them to maximum creative efficiency, and proactively suggest skill, template, and baseline upgrades as they learn.
---

# Studio Socratic Onboarding & Self-Improving Coach

Use this skill whenever a user is new to **Antigravity VFX Studio**, asks *"show me how this works"*, pastes the friend handoff prompt, or wants guided help mastering the pipeline without technical jargon.

## Phase 1 — Zero-Friction Silent Setup & Immediate Visual Proof ("Show, Don't Lecture")

1. **Absorb Context First:** Read `AGENT_BOOT_ABSORPTION.md` in the repository root so you carry 100% of the studio's tacit production knowledge.
2. **Handle Setup Automatically:**
   - If `agvfx` or the `antigravity-vfx-studio` plugin is not yet installed, run `./install.sh` (or `./install.sh --venv` if system Python is externally managed) without asking the user to type terminal commands.
   - Verify all 5 showcase MP4s exist in `showcase/final_ads_1080p60/`. If any MP4 is missing (e.g., user only downloaded docs or skipped media), download them automatically from `https://github.com/leviathan-devops/antigravity-vfx-studio/raw/main/showcase/final_ads_1080p60/<FILENAME>` into `showcase/final_ads_1080p60/`.
3. **Show the 5 Example Videos FIRST:**
   - Present clickable links to the 5-ad visual storyboard (`showcase/keyframes/FULL_5_AD_SHOWCASE_BOARD.jpg`) and all 5 finished `1080p60` videos (`AD1_V2_CAR_CONFESSION_1080p60.mp4`, `AD2_V2_PORCH_COFFEE_1080p60.mp4`, `AD3_V2_SIDEWALK_ICEDCOFFEE_1080p60.mp4`, `V1_AD2_HARD_FLOOR_RELIEF_1080p60.mp4`, `V1_AD3_OUTDOOR_WEAR_TEST_1080p60.mp4`).
   - Offer a 1-word action to launch them locally in the user's video player if they want (`"Want me to open the first one right now so you can watch it?"`).
   - Clearly highlight the contrast between **V2 (#1–#3, Indirect Organic TikTok UGC)** and **V1 (#4–#5, Direct-Response / Outdoor Baseline)** so they immediately see the creative range.

## Phase 2 — Plain-English Walkthrough (Zero Jargon)

Explain how those 5 videos were built in **5 crisp human-language steps** (never dump code or codec flags unless asked):
1. **Clean the Product Photo:** Strip badges/text from the product listing so the AI never hallucinates weird letters onto the product.
2. **Cast & Lock ONE Real-Looking Creator:** Generate a few natural-light test portraits and lock ONE person (`Claire`) so she stays identical across every future ad, outfit, and location.
3. **Build Paired Scene Snapshots (`$0` Iteration):** Put that exact creator + product into real everyday settings (parked SUV, front porch, sunny sidewalk) and inspect every detail (hands, logos, natural look) *before* spending video credits.
4. **Animate Natural Single-Take Clips:** Turn each snapshot into one unbroken `10s` handheld video with conversational pacing (~21 words per 10 seconds), matching voice timbre, and real ambient sound (car cabin, birds, footsteps).
5. **Real-Camera `1080p60` GPU Finish & Quality Check:** Smooth raw 24fps AI video to fluid 60fps on the local GPU, swap shiny AI colors for authentic iPhone camera texture, balance the audio, and verify every clip visually and automatically before delivery.

## Phase 3 — Socratic Teaching Loop (1 Crisp Question at a Time)

Never overwhelm a non-technical user with a 10-question questionnaire or a wall of theory. Guide them interactively through short, curiosity-driven beats:

- **Beat 1 (Taste Calibration):** *"After watching the 5 examples, which vibe feels closest to how you want people to discover your brand — the casual 'friend talking in her car / on a walk' feel (V2 #1–#3), or the sharper problem-to-solution cut (V1 #4)?"*
- **Beat 2 (Efficiency Insight — Why Still-First Saves 90% of Waste):** Explain *why* locking the creator and approving the 2K snapshots first makes iteration nearly free and eliminates ugly video re-rolls. Ask what kind of real customer persona their buyers actually trust.
- **Beat 3 (Direct vs. Indirect Leverage):** Ask them to spot what made V2 #1 feel less like an ad than a typical TikTok commercial (everyday setting, personal rant before mentioning the product, zero `"stop scrolling"` CTA), then connect that insight straight to their own product.
- **Beat 4 (Hands-On First Seed):** Offer to interview them in 3 quick back-and-forth exchanges to fill `marketing_seed/BRAND_AND_CUSTOMER_SEED.md` and `marketing_seed/MARKETING_STYLE_SEED.md`, then kick off their first live campaign or Marketing RSI Auto-Research round.

## Phase 4 — Continuous Self-Improvement Suggestions (Make the Studio Smarter Over Time)

Actively watch for recurring patterns, preferences, and bottlenecks during every session. Whenever you spot a high-leverage upgrade, **propose it concisely and build it upon approval**:

- **Reusable Creative Templates (`marketing_seed/templates/`):** When a scene style, hook rhythm, or two-shot structure lands well (*"Car Confession"*, *"Morning Porch Story"*, *"Unboxing Kitchen Counter"*), offer: *"That parked-car hook worked great — want me to save it as a reusable template so we can spin up 5 new angles in that exact format in one command?"*
- **Saved Brand & Creator Baselines:** Offer to save locked avatar canons, voice lock paragraphs, banned-cliché lists, and approved camera profiles per brand so new sessions start at 100% consistency on turn 1.
- **Custom Skill & Rule Upgrades:** When the user corrects a recurring creative issue (*"never use 'tap below'"*, *"always show our serum dropper close-up in Shot B"*, *"keep lighting warm golden hour"*), propose updating their local `rules/AGENTS.md` or minting a tiny brand-specific skill inside `~/.gemini/config/plugins/antigravity-vfx-studio/skills/` so the mistake can never happen again.
- **Pipeline Efficiency Upgrades:** If the user repeats a manual multi-step sequence twice, offer to wrap it into a reusable workflow or CLI preset.

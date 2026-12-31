---
name: marketing-autoresearch-rsi
description: Run an autonomous, user-in-the-loop Recursive Self-Improvement (RSI) Marketing Auto-Research workflow over `marketing_seed/` (`BRAND_AND_CUSTOMER_SEED.md`, `MARKETING_STYLE_SEED.md`, `EXPERIMENT_LEDGER.json`) using Antigravity's native `run_workflow` (`workflows/marketing_rsi_loop.py`), continuously improving marketing angles, hooks, indirect UGC scripts, and studio skills until the user is satisfied.
---

# Marketing Auto-Research & User-in-the-Loop RSI Loop

Use this skill whenever the user wants to **adapt Antigravity VFX Studio to their own product, customer data, and marketing style**, run autonomous marketing research to invent higher-converting indirect UGC angles, and iteratively upgrade their creative templates and studio skills until satisfied.

## Core Design Principle (Why User-in-the-Loop Matters)

Marketing taste, brand authenticity, and customer resonance cannot be solved in a closed blind loop. This workflow pairs **parallel autonomous research (`run_workflow`)** with a **mandatory Human-in-the-Loop taste & strategy gate** between every round:

```text
  [1] Populate Open Seed (User or Guided Interview)
      marketing_seed/BRAND_AND_CUSTOMER_SEED.md + MARKETING_STYLE_SEED.md
                                │
                                ▼
  [2] Autonomous Parallel Research Round (`run_workflow`)
      workflows/marketing_rsi_loop.py fans out 4 specialist agents:
        • Customer Pain & Verbatim Language Miner
        • Indirect UGC Hook & Lived-In Setting Architect
        • Conversion & Objection-Crushing Strategist
        • Studio Skill & Template RSI Proposer
      -> Synthesizes `marketing_seed/rounds/round_<N>_proposal.md`
                                │
                                ▼
  [3] MANDATORY USER-IN-THE-LOOP GATE (Never Skip!)
      Present crisp plain-English creative proposals + optional quick 2K test keyframes.
      Ask the user: What hits? What feels too ad-like? What should we keep, tweak, or kill?
                                │
                  ┌─────────────┴─────────────┐
                  ▼                           ▼
         [User Not Yet Thrilled]     [User Satisfied!]
         Log verdict + root cause    Promote winning angles,
         into EXPERIMENT_LEDGER.json voice locks & banned clichés
         -> Upgrade local skills/    into saved templates + skills
            templates/rules          -> Move straight into full
         -> Loop back to [2]            1080p60 video production!
```

## Step-by-Step Execution Protocol

### Step 1 — Check & Populate the Open Seed (`marketing_seed/`)
1. Read `marketing_seed/BRAND_AND_CUSTOMER_SEED.md`, `marketing_seed/MARKETING_STYLE_SEED.md`, and `marketing_seed/EXPERIMENT_LEDGER.json`.
2. If any required placeholder (`<FILL_IN ...>`) is still blank, **do NOT guess** — run a quick, friendly, plain-English interview (at most 3–4 short conversational turns) covering:
   - Product URL + what makes it genuinely better than alternatives
   - Real customer demographics, daily life frustrations, and actual words/reviews customers use
   - Desired marketing style (e.g., 100% organic indirect UGC storytime vs. hybrid direct-response), CTA softness (`0` = zero CTA, `2` = whisper-soft `"link in bio"`, `5` = direct offer), and any pet-peeve ad clichés to ban forever
   - Any real customer metrics, past winning/losing ads, or TikTok/IG reference links they like
3. Write their answers cleanly into `marketing_seed/BRAND_AND_CUSTOMER_SEED.md` and `marketing_seed/MARKETING_STYLE_SEED.md`.

### Step 2 — Run One Autonomous Research Round via `run_workflow`
Determine the next round number `N` (`len(ledger["user_rounds"]) + 1`) and launch Antigravity's native workflow runner:
```text
run_workflow(
  ScriptPath="<ABS_REPO_PATH>/workflows/marketing_rsi_loop.py",
  Description="Marketing RSI Round N — parallel customer mining, indirect UGC hooks, conversion angles & skill upgrades",
  Args={"round": N, "seed_dir": "<ABS_REPO_PATH>/marketing_seed", "max_hypotheses": 3}
)
```
*(Fallback if `run_workflow` is unavailable in the user's harness: execute the exact same 4 parallel research briefs sequentially or via subagents and write `marketing_seed/rounds/round_<N>_proposal.md`.)*

### Step 3 — Mandatory User-in-the-Loop Review Gate
1. Read `marketing_seed/rounds/round_<N>_proposal.md` and present a **short, scannable plain-English briefing** to the user (zero jargon!):
   - The `3` testable indirect-UGC concepts (Setting + Outfit + 20-word Shot-A Hook + 20-word Shot-B Natural Reveal + *Why this works psychologically*)
   - Any newly discovered customer objections or verbatim phrases mined from their data/category
   - `1–2` proposed **Studio RSI Upgrades** (e.g., saving a new reusable scene template, adding a banned-cliché rule, or tuning the CTA softness dial)
2. Ask directly:
   - *"Which of these 3 concepts feel genuinely native to your customers, and what still feels too 'ad-like' or off-brand?"*
   - *"Want me to generate `$0` 2K preview keyframes for your favorite(s) before we run another research round or animate?"*
3. **NEVER start Round `N+1` without explicit user feedback from Round `N`.**

### Step 4 — Distill Feedback & Self-Improve (`EXPERIMENT_LEDGER.json` + Local Skills/Templates)
After the user responds:
1. Append a structured round record into `marketing_seed/EXPERIMENT_LEDGER.json` containing:
   - `round`, `hypotheses_tested`, `user_feedback_verbatim`, `verdict` (`KEEP` / `REFINE` / `DISCARD`), `root_cause_lesson`, and `promoted_assets`.
2. Apply any approved **RSI Upgrades** immediately:
   - Save winning structures into `marketing_seed/templates/<slug>.md`
   - Update `marketing_seed/MARKETING_STYLE_SEED.md` with newly discovered voice cues or banned clichés
   - Update local studio rules/skills if the user approved a permanent behavioral upgrade
3. Repeat Steps 2–4 until the user explicitly confirms they are happy with the angles, templates, and creative baseline — then hand the winning seed straight into the 5-stage VFX production pipeline to render `1080p60` videos!

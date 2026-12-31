"""Antigravity VFX Studio — Marketing Auto-Research & Recursive Self-Improvement (RSI) Workflow.

Executed via Antigravity's native `run_workflow` tool (uses top-level `await` — do NOT run via bare `python3`):
    run_workflow(
        ScriptPath="/abs/path/to/workflows/marketing_rsi_loop.py",
        Description="Marketing RSI Round N — parallel customer mining, indirect UGC hooks, conversion angles & skill upgrades",
        Args={"round": 1, "seed_dir": "/abs/path/to/marketing_seed", "max_hypotheses": 3}
    )

Design Law:
  - Runs ONE bounded autonomous parallel research round (`phase` + `parallel` + `with_budget`).
  - Emits `marketing_seed/rounds/round_<N>_proposal.md` + `round_<N>_proposal.json`.
  - ALWAYS returns control to the parent interactive chat so a real human reviews the proposals,
    gives taste feedback, approves/rejects skill & template upgrades, and decides whether to
    run Round N+1 or lock the winners for 1080p60 video production.
"""
import json
from pathlib import Path

round_num = int(args.get("round", 1))
seed_dir = Path(args.get("seed_dir", "marketing_seed"))
max_hypotheses = int(args.get("max_hypotheses", 3))
worker_model = str(args.get("model", "inherit"))

if not seed_dir.is_absolute():
    candidates = [Path.cwd() / seed_dir]
    for ws in (WORKSPACES or ()):
        candidates.append(Path(ws) / seed_dir)
    script_file = globals().get("__file__")
    if script_file:
        candidates.append(Path(script_file).resolve().parents[1] / seed_dir)
    seed_dir = next((c for c in candidates if c.exists()), candidates[0])

brand_file = seed_dir / "BRAND_AND_CUSTOMER_SEED.md"
style_file = seed_dir / "MARKETING_STYLE_SEED.md"
ledger_file = seed_dir / "EXPERIMENT_LEDGER.json"

phase(f"Round {round_num}: Load Open Marketing Seed")
if not brand_file.exists() or not style_file.exists():
    log(f"SEED_NOT_FOUND at {seed_dir}: pass absolute seed_dir or run from the repo directory.")
    print(json.dumps({
        "status": "NEEDS_USER_SEED_INTERVIEW",
        "round": round_num,
        "incomplete_files": [str(brand_file), str(style_file)],
        "next_action": "Pass Args={'seed_dir': '<ABS_REPO_PATH>/marketing_seed'} (or run from the repo directory), interview the user to populate BRAND_AND_CUSTOMER_SEED.md and MARKETING_STYLE_SEED.md, then re-run this workflow."
    }, indent=2))
else:
    rounds_dir = seed_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    brand_text = brand_file.read_text(encoding="utf-8")
    style_text = style_file.read_text(encoding="utf-8")
    ledger_text = ledger_file.read_text(encoding="utf-8") if ledger_file.exists() else "{}"

    missing = []
    if "<FILL_IN" in brand_text:
        missing.append(str(brand_file))
    if "<FILL_IN" in style_text:
        missing.append(str(style_file))

    if missing:
        log("SEED_INCOMPLETE: User-in-the-loop interview required before running autonomous research.")
        print(json.dumps({
            "status": "NEEDS_USER_SEED_INTERVIEW",
            "round": round_num,
            "incomplete_files": missing,
            "next_action": "Interview the user in plain English (3-4 short conversational turns) to populate BRAND_AND_CUSTOMER_SEED.md and MARKETING_STYLE_SEED.md, then re-run this workflow."
        }, indent=2))
    else:
        log(f"Loaded complete seed from {seed_dir} for Round {round_num}")

        shared_context = (
            f"=== ROUND {round_num} BRAND & CUSTOMER SEED ===\n{brand_text}\n\n"
            f"=== MARKETING STYLE & TASTE SEED ===\n{style_text}\n\n"
            f"=== EXPERIMENT LEDGER (PRIOR ROUNDS & VERDICTS) ===\n{ledger_text}\n"
        )

        research_specs = [
            (
                "Customer Pain & Verbatim Language Miner",
                {
                    "type": "object",
                    "properties": {
                        "verbatim_pain_phrases": {"type": "array", "items": {"type": "string"}},
                        "hidden_objections": {"type": "array", "items": {"type": "string"}},
                        "relatable_micro_moments": {"type": "array", "items": {"type": "string"}},
                        "research_notes": {"type": "string"}
                    },
                    "required": ["verbatim_pain_phrases", "hidden_objections", "relatable_micro_moments", "research_notes"]
                },
                f"{shared_context}\n\n"
                "TASK: Mine the exact lived-in daily frustrations, casual spoken wording, and hidden skepticism of this exact customer. "
                "If web search is available and a product URL or category is given, check real customer review phrasing in this niche. "
                "Avoid corporate marketing buzzwords completely. Return natural human phrases a 45-second TikTok viewer actually thinks in their head."
            ),
            (
                "Indirect UGC Hook & Lived-In Setting Architect",
                {
                    "type": "object",
                    "properties": {
                        "scenarios": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "setting_and_outfit": {"type": "string"},
                                    "shot_a_visual": {"type": "string"},
                                    "shot_b_natural_reveal": {"type": "string"},
                                    "why_it_feels_non_ad": {"type": "string"}
                                },
                                "required": ["title", "setting_and_outfit", "shot_a_visual", "shot_b_natural_reveal", "why_it_feels_non_ad"]
                            }
                        }
                    },
                    "required": ["scenarios"]
                },
                f"{shared_context}\n\n"
                f"TASK: Design {max_hypotheses} completely distinct, everyday, non-ad TikTok UGC scenarios for ONE consistent brand creator. "
                "CRITICAL LAWS: Each scenario MUST have a different lived-in everyday location and different natural outfit (zero studio look, zero QVC holding product up near the face, zero repeating prior rejected clichés from EXPERIMENT_LEDGER). "
                "Shot A must feel like a candid personal moment; Shot B must stay in the exact same location/outfit (`[Shot-A, Clean Product]` continuity) showing the product naturally in real use."
            ),
            (
                "Conversion & Script Pacing Strategist",
                {
                    "type": "object",
                    "properties": {
                        "script_pairs": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "angle_name": {"type": "string"},
                                    "shot_a_script_20w": {"type": "string"},
                                    "shot_b_script_20w": {"type": "string"},
                                    "cta_softness_level": {"type": "integer"},
                                    "conversion_psychology": {"type": "string"}
                                },
                                "required": ["angle_name", "shot_a_script_20w", "shot_b_script_20w", "cta_softness_level", "conversion_psychology"]
                            }
                        }
                    },
                    "required": ["script_pairs"]
                },
                f"{shared_context}\n\n"
                f"TASK: Write {max_hypotheses} tight 2-shot conversational script pairs matching the user's CTA Softness Dial and banned clichés. "
                "HARD PACING LAW: Each 10s shot MUST be strictly 19-23 spoken words (2.2-2.4 words/sec) so the speaker finishes smoothly with room for a natural laugh, breath, or glance. "
                "Honor indirect organic storytelling: earn trust through relatable struggle in Shot A, then drop the product discovery effortlessly in Shot B."
            ),
            (
                "Studio Skill & Template RSI Proposer",
                {
                    "type": "object",
                    "properties": {
                        "skill_upgrades": {"type": "array", "items": {"type": "string"}},
                        "template_candidates": {"type": "array", "items": {"type": "string"}},
                        "new_banned_cliches": {"type": "array", "items": {"type": "string"}},
                        "efficiency_tip_for_user": {"type": "string"}
                    },
                    "required": ["skill_upgrades", "template_candidates", "new_banned_cliches", "efficiency_tip_for_user"]
                },
                f"{shared_context}\n\n"
                "TASK: Audit the Brand Seed, Marketing Style Seed, and all past EXPERIMENT_LEDGER verdicts. "
                "Propose concrete Recursive Self-Improvement upgrades that make this user's personal VFX studio faster, sharper, and less prone to drift: "
                "(1) specific skill/rule additions, (2) reusable scene/voice templates worth saving, (3) newly spotted ad clichés to ban, and (4) one plain-English tip to teach the user next."
            ),
        ]

        phase(f"Round {round_num}: Parallel Marketing Auto-Research (4 Specialists)")

        async def run_research(scope):
            tracks = await parallel(
                research_specs,
                lambda item: agent(
                    item[2],
                    schema=item[1],
                    role=item[0],
                    model=worker_model,
                ),
            )
            log("Research fan-out tokens:", tokens_used(scope)["total_tokens"])
            return tracks

        research_outputs = await with_budget(
            run_research,
            max_agents=5,
            max_seconds=300,
        )

        phase(f"Round {round_num}: Synthesize Plain-English User Review Packet")
        synth_schema = {
            "type": "object",
            "properties": {
                "round": {"type": "integer"},
                "executive_summary": {"type": "string"},
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "setting_and_outfit": {"type": "string"},
                            "shot_a_script": {"type": "string"},
                            "shot_b_script": {"type": "string"},
                            "shot_a_keyframe_brief": {"type": "string"},
                            "shot_b_keyframe_brief": {"type": "string"},
                            "why_it_converts_organically": {"type": "string"}
                        },
                        "required": [
                            "id", "title", "setting_and_outfit", "shot_a_script",
                            "shot_b_script", "shot_a_keyframe_brief", "shot_b_keyframe_brief",
                            "why_it_converts_organically"
                        ]
                    }
                },
                "rsi_upgrade_suggestions": {"type": "array", "items": {"type": "string"}},
                "user_checkpoint_questions": {"type": "array", "items": {"type": "string"}},
                "markdown_report": {"type": "string"}
            },
            "required": ["round", "executive_summary", "proposals", "rsi_upgrade_suggestions", "user_checkpoint_questions", "markdown_report"]
        }

        synthesized = await agent(
            f"You are the Creative Producer presenting Round {round_num} of Marketing Auto-Research to a NON-TECHNICAL brand founder.\n\n"
            f"Merge these 4 specialist research outputs into {max_hypotheses} crystal-clear, zero-jargon, ready-to-shoot indirect UGC concepts:\n"
            f"{json.dumps(research_outputs, indent=2)}\n\n"
            "Requirements:\n"
            "1. Write `markdown_report` in warm, crisp, non-technical plain English (no code or AI jargon).\n"
            "2. Verify every Shot-A and Shot-B script is 19-23 spoken words (natural 10s pacing) and contains ZERO banned clichés.\n"
            "3. Include 2-3 sharp User-in-the-Loop checkpoint questions asking what feels authentic vs too ad-like and which concepts to preview as $0 2K keyframes first.\n"
            "4. Include 1-2 concrete Studio RSI suggestions (skills/templates/baselines to save once approved).",
            schema=synth_schema,
            role=f"Round {round_num} Producer Synthesizer",
            model=worker_model,
        )

        out_json = rounds_dir / f"round_{round_num}_proposal.json"
        out_md = rounds_dir / f"round_{round_num}_proposal.md"
        out_json.write_text(json.dumps(synthesized, indent=2), encoding="utf-8")
        out_md.write_text(synthesized["markdown_report"], encoding="utf-8")

        log(f"Wrote {out_md} and {out_json} — pausing for mandatory User-in-the-Loop review.")
        print(json.dumps({
            "status": "AWAITING_USER_FEEDBACK",
            "round": round_num,
            "proposal_markdown": str(out_md),
            "proposal_json": str(out_json),
            "proposal_count": len(synthesized["proposals"]),
            "rsi_upgrade_suggestions": synthesized["rsi_upgrade_suggestions"],
            "user_checkpoint_questions": synthesized["user_checkpoint_questions"]
        }, indent=2))

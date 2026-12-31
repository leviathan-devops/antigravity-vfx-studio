---
name: mpse-card-writing
description: Author, load, and validate canonical MPSE (Mathematical Principle & Structural Equation) axiom cards (pure .json + pure .md pair, zero YAML) used by Antigravity VFX Studio (`cards/VFX-AX-01..12` and `vfx_studio/mpse_loader.py`).
---

# MPSE Axiom Card Authoring & Validation

## Canonical Dual-File Format (Zero YAML)
Every physical law in `cards/` ships as a strict matched pair:
1. **`cards/<ID>.json`** — Machine-readable structural contract containing: `id`, `title`, `domain`, `tldr`, `equations` (or `invariants`), `veto_token`, and `failure_mode`. Pure valid JSON only.
2. **`cards/<ID>.md`** — Dense first-principles mathematical & causal chain reference (`1st-order symptom -> 2nd-order root cause -> 3rd-order cascade -> concrete GPU/VFX fix`). Pure GitHub-Flavored Markdown only (no YAML frontmatter).

## Authoring Rules
- **One Orthogonal Physical Law per Card:** Never bundle unrelated checks into one catch-all rule.
- **Quantitative Thresholds Only:** Every card must map to a measurable numeric predicate enforced in code (`vfx_studio/fta_gate.py`, `vfx_studio/gates/fidelity_gate.py`, or `vfx_studio/gates/audio_gate.py`).
- **Verify Before Committing:** Run `agvfx mpse-validate` to verify every `.json` + `.md` pair parses cleanly with matching IDs and non-empty invariants.

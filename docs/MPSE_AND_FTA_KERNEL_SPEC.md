# MPSE & FTA Kernel Specification (Self-Contained Studio Dependency)

Antigravity VFX Studio ships with **zero external framework dependencies** for its physical axiom cards (**MPSE**) and deterministic quality calculus (**FTA**). Everything runs locally in pure Python (`vfx_studio/contracts.py`, `vfx_studio/fta_gate.py`, `vfx_studio/mpse_loader.py`, and `cards/VFX-AX-01..12.{json,md}`).

---

## 1. MPSE — Mathematical Principle & Structural Equation Cards

Each physical law in `cards/` is stored as a pure, YAML-free pair:
- **`cards/VFX-AX-XX.json`** — Machine-readable structural schema (`id`, `title`, `tldr`, invariants, thresholds, veto token).
- **`cards/VFX-AX-XX.md`** — First-principles 1st/2nd/3rd-order causal chain + GPU implementation guide.

### Loaded & Validated Locally
```bash
agvfx mpse-validate
```
`vfx_studio/mpse_loader.py` enforces:
1. 1-to-1 `.json` + `.md` parity (rejects orphan cards with `MPSE_ORPHAN_JSON` / `MPSE_ORPHAN_MD`).
2. Strict JSON object schema and non-empty pure Markdown (`MPSE_YAML_FORBIDDEN` rejects YAML frontmatter).
3. Programmatic access via `from vfx_studio.mpse_loader import load_mpse_cards`.

---

## 2. FTA — Fractal Tensor Architecture Calculus (`vfx_studio/fta_gate.py`)

FTA replaces fragile average-score rubrics (where a 95% sharpness score hides a broken color matrix or 1-frame flash) with four mathematical invariants:

```text
┌──────────────────────────────────────────────────────────────────────┐
│ 1. PARENT-BEFORE-LEAF CONTAINER FREEZE                               │
│    Freeze resolution (1080×1920), fps (60/1), bt709/tv, VRAM <=10GB, │
│    and holdout masks BEFORE running any child leaf edit.             │
├──────────────────────────────────────────────────────────────────────┤
│ 2. STRATIFIED ValidMask (vfx_studio/contracts.py :: TimeSpanMask)    │
│    Missing bounds carry `valid=False` — NEVER synthetic 0.0 infill.  │
│    Avoids IEEE-754 `0.0 * -Infinity = NaN` poisoning via masking.    │
├──────────────────────────────────────────────────────────────────────┤
│ 3. Var(axis) > 0 ANTI-CLONE INVARIANT                                │
│    Rejects frozen/duplicate frames (`max_dup_pct > 5%`) and uniform  │
│    degenerate collapse across temporal windows.                      │
├──────────────────────────────────────────────────────────────────────┤
│ 4. DETERMINISTIC -Infinity HARD VETOES (evaluate_fta_gate)           │
│    Any violated physical invariant returns `score = float("-inf")`   │
│    and `ERR_FTA_NEGATIVE_INFINITY_VETO`, halting promotion at once.  │
└──────────────────────────────────────────────────────────────────────┘
```

### Active Hard `-Infinity` Veto Predicates (`vfx_studio/fta_gate.py`)

| Axiom | Veto Code | Trigger Condition |
| :--- | :--- | :--- |
| `VFX-AX-01` | `VFX_AX_01_SRGB_BLEND_VETO` | Dark sRGB halo dip `boundary_halo_dip > 12.0` |
| `VFX-AX-02` | `VFX_AX_02_RANGE_MATRIX_VETO` | Stream colorimetry != `(bt709 / bt709 / bt709 / tv)` |
| `VFX-AX-04` | `VFX_AX_04_OCCLUDER_TEAR_VETO` | Foreground holdout displacement `> 0.25 px` |
| `VFX-AX-05` | `VFX_AX_05_FLAT_WARP_VETO` | Surface warp `> 2.0 px` with coupled specular roll disabled |
| `VFX-AX-06` | `VFX_AX_06_MTF_GRAIN_MISMATCH_VETO` | High-frequency Laplacian ratio outside `[0.78, 1.22]` |
| `VFX-AX-07` | `VFX_AX_07_TEMPORAL_FLICKER_VETO` | Frame-to-frame mean luma jump `> 12.0` (0–255 scale) |
| `VFX-AX-08` | `VFX_AX_08_AUDIO_SEAM_VETO` | Clicks `> 0`, dropouts `> 0`, `TruePeak > -1.0 dBTP`, or `AV drift > 25 ms` (gate-strict) |
| `VFX-AX-10` | `VFX_AX_10_SPLICE_SEAM_VETO` | Splice seam luma jump `> 8.0`, MTF outside `[0.78, 1.22]`, or align residual `> 2.0 px` |
| Core | `NAN_INF_DETECTED` | Any non-finite float inside output GPU tensors |

When all active invariants hold, `evaluate_fta_gate()` returns a finite score in `(0, 100]` (`passed=True`, `veto_token=None`).

---
name: fia-tensor-kernel
description: Apply FIA/FTA parent-before-leaf architecture, masked ValidMask tensors, Var>0 anti-clone checks, and deterministic -Infinity hard vetoes inside VFX post-production and quality gates (`vfx_studio/fta_gate.py`).
---

# FIA / FTA Tensor Kernel (Standalone VFX Studio Edition)

## The 4 Non-Negotiable FTA Laws
1. **Parent-Before-Leaf Decomposition:** Freeze high-confluence parent containers FIRST (aspect ratio, `1080×1920` / `1920×1080` resolution, `60/1` fps cadence, `bt709/tv` colorimetry, VRAM ceiling `<= 10.0 GB`, holdout masks) before inpainting or tuning child leaf edits inside those frozen boundaries.
2. **Stratified `ValidMask` Tensors (`vfx_studio/contracts.py`):** Every optional temporal or spatial bound carries an explicit `valid: bool` bit (e.g., `TimeSpanMask(valid=False)` when no timestamps were requested). Never invent synthetic default spans or unmasked zeros when an axis is absent.
3. **`Var(axis) > 0` Anti-Clone Law:** Reject degenerate constant collapse across multi-frame or multi-cell evaluations (e.g., frozen duplicate frames `max_dup_pct > 5%`, flat zero-motion warps, or uniform scores across distinct takes).
4. **Deterministic `-Infinity` Hard Vetoes (`vfx_studio/fta_gate.py`):** Never let a high average score mask a broken physical law. Violations of `NaN/Inf`, `BT.709/TV` colorimetry (`VFX-AX-02`), foreground occluder tear `> 0.25 px` (`VFX-AX-04`), unlit flat 2D warp (`VFX-AX-05`), MTF/grain collapse (`VFX-AX-06`), temporal flicker (`VFX-AX-07`), audio clicks/dropouts (`VFX-AX-08`), or splice seam discontinuities (`VFX-AX-10`) immediately score `float("-inf")` and abort promotion.

## Usage
- Inspect `vfx_studio/fta_gate.py`, `vfx_studio/contracts.py`, and `docs/MPSE_AND_FTA_KERNEL_SPEC.md`.
- Validate all 12 coupled MPSE axiom cards via `agvfx mpse-validate`.

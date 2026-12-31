# VFX-AX-03 — Premultiplied Soft Alpha & Hair-Matte Edge Integrity Law

- **ID:** `VFX-AX-03` | **Killer Rank:** `#3` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** Premultiply `C_p = alpha * C_fg_lin` BEFORE any bilinear/bicubic warp or blur; composite via `C_out = C_p + (1 - alpha) * C_bg_lin`.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Dark "sticker" border around spliced faces, arms, straps, or hair strands; wispy hair turns jagged or opaque.
2. **2nd-Order Upstream Root Cause:** Two classic sins: (a) using raw binary `{0,1}` `SAM 2.1` masks without fractional alpha refinement (`MatAnyone`/`ViTMatte` or edge-aware soft matting), and (b) applying `grid_sample`/Gaussian blur to straight (unpremultiplied) RGB next to black matte borders.
3. **3rd-Order Downstream Cascade:** Interpolating straight foreground colors against `0` background pixels darkens edge luminance by `(1 - alpha)` twice ("double-premultiplication"), baking an unfixable dark ring around every composite boundary.

## Mechanical Detector & FTA `-Infinity` Veto
- Check boundary gradient ring energy (`|grad_boundary_out - grad_boundary_ref|`) and enforce premultiplied channel layout inside `vfx_studio/kernels.py`. Violation -> `S_total = -Infinity`.

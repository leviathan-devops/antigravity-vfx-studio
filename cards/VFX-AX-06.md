# VFX-AX-06 — Degrain-Edit-Regrain & MTF Frequency Parity Law

- **ID:** `VFX-AX-06` | **Killer Rank:** `#6` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** Decompose `I_lin = I_low + I_high` via frequency separation; edit `I_low`, match high-frequency MTF (`Laplacian variance ratio in [0.78, 1.22]`), and re-inject matched sensor film grain strictly in linear-light BEFORE final OETF encode.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Edited face, strap, or bust looks like smooth wax / airbrushed CGI pasted over noisy cinema footage.
2. **2nd-Order Upstream Root Cause:** Repeated bilinear interpolation (`grid_sample`) and neural decoders (`ProPainter`, `LivePortrait`) damp high spatial frequencies (`> 0.25 cycles/px`), stripping authentic sensor shot noise and micro-pore texture.
3. **3rd-Order Downstream Cascade:** Even with perfect color/alpha matching, a sudden spatial texture cliff reveals the exact matte boundary to the viewer in 1 frame.

## Mechanical Detector & FTA `-Infinity` Veto
- Compare high-frequency Laplacian energy inside edited ROI vs unedited reference skin/fabric ring. Drift `> 22%` -> `S_total = -Infinity`.

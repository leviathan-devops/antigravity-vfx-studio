# VFX-AX-04 — Foreground Occluder Z-Order Lock (Holdout Matte Law)

- **ID:** `VFX-AX-04` | **Killer Rank:** `#4` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** `M_safe(x, y) = M_target(x, y) * (1 - max_k M_occluder_k(x, y))` for every foreground layer `k` with `Depth(k) < Depth(target)`.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Necklace chains rubber-band during breathing/laughing, wine glass stems wobble, fingers warp when passing in front of a dress, or hair curtains bend unnaturally.
2. **2nd-Order Upstream Root Cause:** 2D displacement fields (`grid_sample`) have no concept of 3D Z-order unless foreground rigid/occluding structures (`hands_fingers`, `hair_strands`, `jewelry_necklace`, `eyes_teeth`, `rigid_bg`) are explicitly clamped to zero displacement via holdout mattes (depth + SAM 2).
3. **3rd-Order Downstream Cascade:** Even a `1.2 px` bend on a straight wine-glass stem or gold pendant chain triggers immediate subconscious uncanniness — destroying the illusion of real camera optics.

## Mechanical Detector & FTA `-Infinity` Veto
- Every `preserve_lock_mask` bit set by `vfx_translator` compiles into an explicit holdout clamp mask `M_holdout`. If displacement magnitude on `M_holdout` exceeds `0.25 px` -> `S_total = -Infinity`.

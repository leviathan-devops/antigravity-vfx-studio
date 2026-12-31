# VFX-AX-05 — Coupled Surface-Normal & Specular Light Roll Law

- **ID:** `VFX-AX-05` | **Killer Rank:** `#5` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** `N'(x,y,t) = normalize(N_0(x,y) + gamma_n * grad(u(x,y,t)))`; linear-light irradiance modulation `C_lin' = C_lin * (1 + k_roll * (dot(N', H) - dot(N_0, H)))`.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Deformable-surface or silk dress motion looks like a stretched 2D rubber texture ("Photoshop Liquify") instead of 3D physical volume moving under real candlelight.
2. **2nd-Order Upstream Root Cause:** Moving pixel coordinates `(x, y)` without updating how real light reflects off a tilted 3D curved surface (`DSINE` normal perturbation + GGX/Blinn-Phong specular roll).
3. **3rd-Order Downstream Cascade:** Even if the underlying RK4 ODE (`f_n ~ 2.6 Hz`, `zeta ~ 0.34`, `tau_lag ~ 83 ms`) matches real biomechanics, frozen specular highlights give away 2D image warping immediately.

## Mechanical Detector & FTA `-Infinity` Veto
- Any Phase-1 warp with peak displacement `> 2.0 px` MUST fuse linear-light normal-tilt specular shading in the exact same GPU kernel pass (`fused_warp_specular_grain`). Pure unlit coordinate shift -> `S_total = -Infinity`.

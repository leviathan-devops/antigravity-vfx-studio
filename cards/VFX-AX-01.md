# VFX-AX-01 — Linear-Light Compositing & Gamma Photometry Law

- **ID:** `VFX-AX-01` | **Killer Rank:** `#1` | **Layer:** `W5` Canon Axiom
- **Formal Equation:**
  `C_lin = ((C_srgb + 0.055) / 1.055)^2.4` (for `C_srgb > 0.04045`), compute `C_out_lin = alpha * C_fg_lin + (1 - alpha) * C_bg_lin`, then encode back via inverse OETF.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Dark gray/muddy fringe halos on every feathered mask edge, hair strand, or motion-blurred silhouette; candlelit specular highlights turn flat and gray when scaled.
2. **2nd-Order Upstream Root Cause:** Display-referred pixels (`sRGB` / `BT.709` `uint8`) store perceptual brightness (`gamma ~ 2.2`), NOT physical photons. Averaging pure white (`1.0`) and pure black (`0.0`) in gamma space yields `0.5` encoded -> only `0.214` physical light (`57%` missing photons!).
3. **3rd-Order Downstream Cascade:** Downstream LAB mean/variance matching tries to compensate for the darkened seam by boosting local luminance, creating a double-band bright/dark halo that triggers plastic-patch detection in Quantum Gate.

## Numerical Counterexample
- **Wrong (sRGB blend of `1.0` highlight + `0.0` shadow at `alpha=0.5`):** `0.5 -> 0.5^2.2 = 0.218` physical photons (dark band!).
- **Correct (Linear blend):** `(1.0 + 0.0) * 0.5 = 0.500` physical photons -> `0.5^(1/2.2) = 0.730` encoded (`186/255`). Exact photon conservation!

## Mechanical Detector & FTA `-Infinity` Veto
- Any Phase-1/Phase-2 CUDA/PyTorch kernel performing alpha-over, Gaussian feather, specular roll, or multi-clip splice MUST convert `uint8 -> float32 linear` BEFORE math and re-encode AFTER. Violation -> `S_total = -Infinity`.

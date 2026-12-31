# VFX-AX-10 — Multi-Clip Compositional Splicing ("Franken-Clip Surgery") Law

- **ID:** `VFX-AX-10` | **Layer:** `W5` Compositional VFX Axiom
- **Core Concept:** Generate `N` independent raw clips where Clip A nailed the face/smile, Clip B nailed the hand/glass motion, and Clip C nailed the neckline/dress physics -> align, relight, grain-match, and composite ONLY the winning semantic regions onto one master canvas in linear light while discarding every broken pixel.

## Five Mandatory Registration & Fusion Locks
1. **Geometric Camera Lock:** Estimate per-frame affine/homography registration from static background/torso anchors so Clip B's donor region rides Clip A's handheld breathing with `< 1.0 px` residual error.
2. **Premultiplied Linear Soft Alpha (`VFX-AX-01` + `VFX-AX-03`):** Feather donor boundaries across a `12–28 px` cosine transition band strictly in `float32` linear-light.
3. **Local Boundary Illumination Harmonization:** Match low-frequency linear-light luminance & chroma (`L*a*b*` or linear RGB gain/bias) across the transition ring with temporal smoothing (`VFX-AX-07`) so the seam never breathes or shifts warmth.
4. **High-Frequency MTF + Sensor Grain Parity (`VFX-AX-06`):** Preserve donor skin pores while matching high-frequency Laplacian energy and sensor grain sigma to the base plate.
5. **Foreground Occluder Z-Order + Room-Tone Bed (`VFX-AX-04` + `VFX-AX-08`):** Re-composite base-clip foreground occluders (hair, wine glass, necklace) OVER the donor layer, and keep one continuous ambient audio bed underneath.

## Mechanical Detector & FTA `-Infinity` Veto
- Boundary seam jump `> 8.0` luma units, MTF ratio outside `[0.78, 1.22]`, or temporal flicker jump `> 12.0` -> `S_total = -Infinity`.

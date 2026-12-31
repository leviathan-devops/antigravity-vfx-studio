# VFX-AX-07 — Temporal Optical-Flow Coherence & Zero-Flicker Law

- **ID:** `VFX-AX-07` | **Killer Rank:** `#7` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** Forward-backward flow consistency `||F_fwd(x) + F_bwd(x + F_fwd(x))||_2 <= tau_occ` + cosine-blended sliding temporal windows (`48–64` frames, `8`-frame overlap) + temporally smoothed color/gain curves.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Boiling mask borders, strobing skin tone, or ghosted double-edges during rapid hand/head motion at 60fps.
2. **2nd-Order Upstream Root Cause:** Running single-frame image operations (independent per-frame color stats, unsmoothed mask thresholds, or unclamped flow warps) without temporal locking.
3. **3rd-Order Downstream Cascade:** Static PNG spot-checks look clean, fooling careless audits, while actual 60fps playback looks jittery and fake.

## Mechanical Detector & FTA `-Infinity` Veto
- `vfx_studio/fta_gate.py` sweeps frame-to-frame ROI luma delta and temporal edge jitter across the ENTIRE rendered 60fps sequence. Single-frame flash/pop spike `> 12.0` -> `S_total = -Infinity`.

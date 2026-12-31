# VFX-AX-08 — Audio-Visual Transient Sync & Continuous Room-Tone Bed Law

- **ID:** `VFX-AX-08` | **Killer Rank:** `#8` | **Layer:** `W5` Canon Axiom
- **Formal Equation:** `|t_audio - t_visual| <= 25 ms`, continuous ambient floor (`Demucs v4` stem split -> untouched ambient bed + equal-power `cos/sin` crossfades on dialogue edits), integrated loudness `-18..-14 LUFS`, `TruePeak <= -1.0 dBTP`, `0` sample discontinuities.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Audible click at splice point, hollow "digital mute" between spoken phrases, or off-beat laugh impulse.
2. **2nd-Order Upstream Root Cause:** Splicing video clips with naive hard audio cuts or dropping ambient terrace/ocean room tone when cleaning dialogue.
3. **3rd-Order Downstream Cascade:** Even a 100% photorealistic 60fps splice feels synthetic the moment the ear hears a room-tone seam or 45 ms A/V offset.

## Mechanical Detector & FTA `-Infinity` Veto
- Sample-level click/pop + true-peak + A/V duration parity check (`abs(dur_v - dur_a) <= 0.025s`). Violation -> `S_total = -Infinity`.

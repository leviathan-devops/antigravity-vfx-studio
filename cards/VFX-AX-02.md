# VFX-AX-02 — BT.709 Limited-Range (`tv`) Color Matrix & Luma Parity Lock

- **ID:** `VFX-AX-02` | **Killer Rank:** `#2` | **Layer:** `W5` Canon Axiom
- **Contract:** Every 1080p60 MP4 read/written by `vfx-gpu-studio` MUST lock `scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p` and stream metadata `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv`.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Black silk evening dresses turn muddy charcoal (`Y=16` expanded to `Y=32`) or crush into flat void (`Y=0` clipped), and spliced segments pop in brightness/warmth on mobile players.
2. **2nd-Order Upstream Root Cause:** Feeding raw `bgr24` full-range (`0..255`) frames into FFmpeg without declaring `in_range=full:out_range=tv:out_color_matrix=bt709` causes FFmpeg to default to `bt601` or emit untagged streams.
3. **3rd-Order Downstream Cascade:** Mobile/browser hardware decoders guess `bt601` or double-expand `tv->pc`, causing a `6–14%` luminance jump and red-channel skin desaturation that destroys photorealism even when the GPU math was perfect.

## Mechanical Detector & FTA `-Infinity` Veto
- Post-encode `ffprobe -show_streams` verifies `color_space == "bt709"`, `color_primaries == "bt709"`, `color_transfer == "bt709"`, and `color_range == "tv"`. Any missing or mismatched tag -> `S_total = -Infinity`.

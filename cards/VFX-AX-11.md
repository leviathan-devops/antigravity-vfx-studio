# VFX-AX-11 — GPU Continuum Physics & Zero-Copy Tensor Simulation Law

- **ID:** `VFX-AX-11` | **Layer:** `W5` GPU Compute Axiom
- **Formal Principle:** On Ada Lovelace (`cc=8.9` RTX 4080, `~40 TFLOPS` FP32), arithmetic is nearly free while VRAM bandwidth and PCIe copies dominate runtime (`90%+`). Fuse multi-step pixel physics (linearize -> displacement warp -> normal-tilt specular roll -> frequency-separated grain -> OETF encode) into ONE `@torch.compile` or `@triton.jit` GPU pass (or zero-copy `NVIDIA Warp` `@wp.kernel` for coupled 2D/3D cloth/deformable-surface spring-damper & SDF collision lattices).

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** 10-second 1080p60 render takes 15 minutes on CPU or hammers system RAM/fans while GPU utilization sits at `0–5%`.
2. **2nd-Order Upstream Root Cause:** Scalar Python/NumPy loops or 8 separate unfused PyTorch ops that bounce `1080×1920` float32 tensors to/from VRAM 16 times per frame (or across PCIe to CPU OpenCV).
3. **3rd-Order Downstream Cascade:** Agents cut physics sub-stepping from `240 Hz` RK4 to `60 Hz` Euler to "save time," causing numerical blowup or jittery unnatural motion.

## Mechanical Detector & FTA `-Infinity` Veto
- Fused kernel benchmark MUST verify `>= 2×` throughput over unfused baseline (and zero CPU per-pixel loops) with `<= 2` PCIe transfers per frame (NVDEC in -> NVENC out).

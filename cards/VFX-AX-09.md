# VFX-AX-09 — VRAM Phase-Leasing & Immutable Phase-Commit Barrier Law

- **ID:** `VFX-AX-09` | **Layer:** `W5` Systems Architecture Axiom
- **Contract:** On a `12.45 GB` RTX 4080 (`12,282 MiB`), hard phase VRAM lease ceiling is **`10,240 MiB` (`10.0 GB`)**, leaving `~2.0 GB` headroom for PyTorch allocator fragmentation + NVDEC/NVENC + desktop compositor. Every phase boundary executes `del model; gc.collect(); torch.cuda.empty_cache(); torch.cuda.ipc_collect()` verifying `vram_post_flush_mb <= 256 MiB`.

## Causal Chain (1st -> 2nd -> 3rd Order)
1. **1st-Order Symptom:** Sudden `CUDA out of memory` crash on frame 312, or mysterious 10× slowdown as Windows/Linux spills tensors across PCIe into host RAM.
2. **2nd-Order Upstream Root Cause:** "Goulash loading" — mounting `SAM 2.1 + CoTracker3 + DSINE + ProPainter + LivePortrait + RAFT + Demucs` in one Python process simultaneously instead of phasing by data dependency.
3. **3rd-Order Downstream Cascade:** No durable Phase-0 `A`-bundle commit exists on disk, so every minor parameter tweak forces a full cold re-run of segmentation, tracking, and depth.

## Mechanical Detector & FTA `-Infinity` Veto
- `vfx_studio/vram_lease.py` queries `torch.cuda.max_memory_allocated()` and `torch.cuda.memory_allocated()` at every phase barrier and records them in SQLite WAL `WorkLedger`. Exceeding lease ceiling or leaking `> 256 MiB` post-flush -> `VRAM_LEASE_EXCEEDED` / `VRAM_FLUSH_LEAK`.

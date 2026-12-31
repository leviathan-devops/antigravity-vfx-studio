# VFX-AX-12 — Hardware NVDEC/NVENC Mandatory I/O & Geometric Edit Envelope Law

- **ID:** `VFX-AX-12` | **Layer:** `W5` Hardware & Scope Boundary Axiom
- **Two Hard Engineering Laws:**
  1. **Dedicated Media Silicon First (`1080p60` Standard):** Every video read uses `-hwaccel cuda` (`NVDEC`) and every video write uses `h264_nvenc` (`-preset p6 -tune hq -rc constqp bt709/tv`) by default. CPU `libx264`/`cv2.VideoCapture` is ONLY allowed behind an explicit `--allow-cpu-codec` diagnostic flag.
  2. **Photoshop-for-Video Geometric Envelope:** Post-production surgically edits *existing* pixels (localized glitch erasure `< 20%` ROI, `±15–20°` micro-expression/gaze polish, local strap/neckline micro-adjustment, deformable-surface/cloth inertia, multi-clip splicing). Conjuring wholly unseen anatomy or 90° unseen angles belongs to raw generation (or multi-clip donor generation -> `VFX-AX-10`), never post-inpainting.

## Mechanical Detector & FTA `-Infinity` Veto
- `scripts/vfx-gpu-firewall.sh` fails closed (`GPU_MEDIA_CPU_FALLBACK`, exit `1`) whenever any production file under `vfx_studio/` calls bare `libx264` or `cv2.VideoCapture` outside `--allow-cpu-codec`.

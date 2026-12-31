"""Hardware-first FFmpeg NVDEC/NVENC streaming I/O with strict BT.709/TV tagging (VFX-AX-02, VFX-AX-12)."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image

from vfx_studio.contracts import ERR_GPU_MEDIA_CPU_FALLBACK


class HardwareCodecError(RuntimeError):
    """Raised when CPU fallback video decode/encode is requested without opt-in."""

    def __init__(self, message: str) -> None:
        self.error_token = ERR_GPU_MEDIA_CPU_FALLBACK
        super().__init__(f"{ERR_GPU_MEDIA_CPU_FALLBACK}: {message}")


@dataclass(frozen=True)
class VideoProbe:
    """Video stream metadata returned by ffprobe."""

    path: str
    codec_name: str
    width: int
    height: int
    fps: float
    nb_frames: int
    duration_sec: float
    pix_fmt: str
    color_range: str
    color_space: str
    color_transfer: str
    color_primaries: str
    has_audio: bool


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 0.0
    return float(rate_str)


def probe_media(path: str | Path) -> VideoProbe:
    """Inspect a video file with ffprobe and return typed stream metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {p}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {p}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt = data.get("format", {})
    fps = _parse_rate(v_stream.get("avg_frame_rate")) or _parse_rate(v_stream.get("r_frame_rate"))
    duration = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = v_stream.get("nb_frames")
    if nb_frames_raw is not None and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif fps > 0 and duration > 0:
        nb_frames = int(round(fps * duration))
    else:
        nb_frames = 0
    return VideoProbe(
        path=str(p),
        codec_name=str(v_stream.get("codec_name", "")),
        width=int(v_stream.get("width", 0)),
        height=int(v_stream.get("height", 0)),
        fps=fps,
        nb_frames=nb_frames,
        duration_sec=duration,
        pix_fmt=str(v_stream.get("pix_fmt", "")),
        color_range=str(v_stream.get("color_range", "unknown")),
        color_space=str(v_stream.get("color_space", "unknown")),
        color_transfer=str(v_stream.get("color_transfer", "unknown")),
        color_primaries=str(v_stream.get("color_primaries", "unknown")),
        has_audio=has_audio,
    )


class NvdecReader:
    """Streaming FFmpeg NVDEC (-hwaccel cuda) reader yielding GPU RGB tensors."""

    def __init__(
        self,
        path: str | Path,
        device: str | torch.device = "cuda",
        enable_nvdec: bool = True,
        allow_cpu_codec: bool = False,
        max_frames: int | None = None,
        start_sec: float | None = None,
        duration_sec: float | None = None,
    ) -> None:
        if not enable_nvdec and not allow_cpu_codec:
            raise HardwareCodecError("NVDEC disabled without allow_cpu_codec=True opt-in.")
        self.path = Path(path)
        self.device = torch.device(device)
        self.enable_nvdec = enable_nvdec
        self.allow_cpu_codec = allow_cpu_codec
        self.max_frames = max_frames
        self.start_sec = start_sec
        self.duration_sec = duration_sec
        self.probe = probe_media(self.path)
        self.hardware_decode_used = bool(enable_nvdec)
        self.frames_read = 0
        self.bytes_read = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._frame_bytes = self.probe.width * self.probe.height * 3

    def _build_cmd(self) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if self.enable_nvdec:
            cmd += ["-hwaccel", "cuda"]
        if self.start_sec is not None:
            cmd += ["-ss", f"{self.start_sec:.6f}"]
        cmd += ["-i", str(self.path)]
        if self.duration_sec is not None:
            cmd += ["-t", f"{self.duration_sec:.6f}"]
        if self.max_frames is not None:
            cmd += ["-frames:v", str(int(self.max_frames))]
        # Explicit BT.709/TV -> full-range RGB24 conversion prevents silent BT.601 luma/chroma shifts.
        src_range = "tv" if self.probe.color_range in ("tv", "unknown", "") else "pc"
        src_matrix = "bt709" if self.probe.color_space in ("bt709", "unknown", "") else self.probe.color_space
        cmd += [
            "-vf",
            f"scale=in_color_matrix={src_matrix}:in_range={src_range}:out_range=full:flags=accurate_rnd+full_chroma_int,format=rgb24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        return cmd

    def __enter__(self) -> "NvdecReader":
        cmd = self._build_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self._frame_bytes * 2,
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.close(allow_early_stop=True)
        return False

    def close(self, allow_early_stop: bool = False) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.stdout is not None:
            proc.stdout.close()
        stderr_bytes = b""
        if allow_early_stop and proc.poll() is None:
            proc.terminate()
            if proc.stderr is not None:
                proc.stderr.close()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        else:
            if proc.stderr is not None:
                stderr_bytes = proc.stderr.read()
                proc.stderr.close()
            rc = proc.wait(timeout=30.0)
            if rc != 0:
                raise RuntimeError(
                    f"FFmpeg NVDEC reader exited {rc} on {self.path}: "
                    f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
                )

    def _read_exact(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            chunk = self._proc.stdout.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def iter_frames(self, as_float: bool = True, chw: bool = True) -> Iterator[torch.Tensor]:
        """Yield RGB frames transferred straight to self.device.

        as_float=True yields float32 in [0.0, 1.0]. chw=True yields (3, H, W).
        """
        if self._proc is None:
            raise RuntimeError("NvdecReader must be entered via 'with NvdecReader(...) as r:'")
        w, h = self.probe.width, self.probe.height
        while True:
            if self.max_frames is not None and self.frames_read >= self.max_frames:
                break
            raw = self._read_exact(self._frame_bytes)
            if len(raw) == 0:
                break
            if len(raw) != self._frame_bytes:
                raise RuntimeError(
                    f"Truncated frame from NVDEC: got {len(raw)} of {self._frame_bytes} bytes"
                )
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
            t = torch.from_numpy(arr).to(device=self.device, non_blocking=False)
            if chw:
                t = t.permute(2, 0, 1).contiguous()
            if as_float:
                t = t.to(dtype=torch.float32).mul_(1.0 / 255.0)
            self.frames_read += 1
            self.bytes_read += len(raw)
            yield t


class NvencWriter:
    """Streaming FFmpeg NVENC (h264_nvenc bt709/tv) writer from GPU RGB tensors."""

    def __init__(
        self,
        out_path: str | Path,
        width: int,
        height: int,
        fps: float = 60.0,
        qp: int = 14,
        preset: str = "p6",
        enable_nvenc: bool = True,
        allow_cpu_codec: bool = False,
        metadata_comment: str | None = None,
    ) -> None:
        if not enable_nvenc and not allow_cpu_codec:
            raise HardwareCodecError("NVENC disabled without allow_cpu_codec=True opt-in.")
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.qp = int(qp)
        self.preset = preset
        self.enable_nvenc = enable_nvenc
        self.allow_cpu_codec = allow_cpu_codec
        self.metadata_comment = metadata_comment
        self.hardware_encode_used = bool(enable_nvenc)
        self.frames_written = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._failed = False

    def _build_cmd(self) -> list[str]:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{self.width}x{self.height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            f"{self.fps:.6f}",
            "-color_range",
            "pc",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-i",
            "-",
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        ]
        if self.enable_nvenc:
            cmd += [
                "-c:v",
                "h264_nvenc",
                "-preset",
                self.preset,
                "-tune",
                "hq",
                "-rc",
                "constqp",
                "-qp",
                str(self.qp),
            ]
        elif self.allow_cpu_codec:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(self.qp)]
        else:
            raise HardwareCodecError("NVENC disabled without allow_cpu_codec=True opt-in.")

        # Explicit container + bitstream VUI tags guarantee bt709/tv survives all players & ffprobe.
        cmd += [
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-bsf:v",
            "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-an",
            "-movflags",
            "+faststart",
        ]
        if self.metadata_comment:
            cmd += ["-metadata", f"comment={self.metadata_comment}"]
        cmd.append(str(self.out_path))
        return cmd

    def __enter__(self) -> "NvencWriter":
        cmd = self._build_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.width * self.height * 3 * 2,
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self._failed = exc_type is not None
        self.close(abort=self._failed)
        return False

    def write_frame(self, frame: torch.Tensor) -> None:
        """Write one RGB frame tensor ((3, H, W) or (H, W, 3), float [0,1] or uint8)."""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("NvencWriter must be entered via 'with NvencWriter(...) as w:'")
        if frame.ndim != 3:
            raise ValueError(f"Expected 3D frame tensor, got shape {tuple(frame.shape)}")
        t = frame.detach()
        if t.shape[0] == 3 and t.shape[1] == self.height and t.shape[2] == self.width:
            t = t.permute(1, 2, 0)
        elif not (t.shape[0] == self.height and t.shape[1] == self.width and t.shape[2] == 3):
            raise ValueError(
                f"Frame shape {tuple(frame.shape)} does not match writer {self.height}x{self.width}x3"
            )
        if t.dtype.is_floating_point:
            t = t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        elif t.dtype != torch.uint8:
            t = t.clamp(0, 255).to(torch.uint8)
        cpu_bytes = t.contiguous().cpu().numpy().tobytes()
        try:
            self._proc.stdin.write(cpu_bytes)
        except BrokenPipeError as exc:
            stderr_msg = ""
            if self._proc.stderr is not None:
                stderr_msg = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"NVENC writer pipe broke on {self.out_path}: {stderr_msg}") from exc
        self.frames_written += 1

    def close(self, abort: bool = False) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if abort and proc.poll() is None:
            proc.terminate()
            if proc.stderr is not None:
                proc.stderr.close()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
            return
        stderr_bytes = b""
        if proc.stderr is not None:
            stderr_bytes = proc.stderr.read()
            proc.stderr.close()
        rc = proc.wait(timeout=60.0)
        if rc != 0:
            raise RuntimeError(
                f"FFmpeg NVENC writer exited {rc} on {self.out_path}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )


def read_image_tensor(path: str | Path, device: str | torch.device = "cuda") -> torch.Tensor:
    """Load a single PNG/JPG image as float32 CHW tensor in [0, 1] on device."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device=device, dtype=torch.float32) / 255.0


def write_image_png(frame: torch.Tensor, path: str | Path) -> Path:
    """Write a CHW or HWC RGB tensor in [0, 1] float or uint8 to a PNG file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = frame.detach()
    if t.ndim == 3 and t.shape[0] == 3:
        t = t.permute(1, 2, 0)
    if t.dtype.is_floating_point:
        t = t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    arr = t.contiguous().cpu().numpy()
    Image.fromarray(arr, mode="RGB").save(out, format="PNG")
    return out

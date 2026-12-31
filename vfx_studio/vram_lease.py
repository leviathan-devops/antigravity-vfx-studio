"""Strict GPU VRAM phase leasing and explicit teardown barrier (VFX-AX-09)."""
from __future__ import annotations

import contextlib
import fcntl
import gc
import os
import resource
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

from vfx_studio.contracts import (
    DEFAULT_VRAM_CEILING_MB,
    ERR_VRAM_FLUSH_LEAK,
    ERR_VRAM_LEASE_EXCEEDED,
    MAX_POST_FLUSH_VRAM_MB,
)

_MIB = float(1024 * 1024)
DEFAULT_GPU_LOCK_PATH = "/tmp/agvfx-gpu.lock"
_DEFAULT_LOCK: Any = object()
_GPU_LOCK_REGISTRY_ATTR = "_vfx_studio_gpu_lock_state"


def peak_rss_mb() -> float:
    """Return process high-water host RSS in MiB (Linux /proc/self/status VmHWM, fallback ru_maxrss)."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _get_shared_gpu_lock_state() -> dict[str, Any]:
    """Return canonical process-wide reentrant flock state shared across vfx_studio modules.

    Schema: {"rlock": threading.RLock(), "entries": {(thread_ident, realpath): {"fd": int, "count": int}}}
    """
    state = getattr(sys, _GPU_LOCK_REGISTRY_ATTR, None)
    if state is None:
        state = {"rlock": threading.RLock(), "entries": {}}
        setattr(sys, _GPU_LOCK_REGISTRY_ATTR, state)
    elif isinstance(state, tuple) and len(state) == 2:
        rlock, legacy_entries = state
        migrated: dict[tuple[int, str], dict[str, Any]] = {}
        tid = threading.get_ident()
        for k, v in dict(legacy_entries).items():
            if isinstance(v, dict) and "fh" in v:
                migrated[(tid, str(k))] = {
                    "fd": int(v["fh"].fileno()),
                    "count": int(v["count"]),
                    "fh": v["fh"],
                }
        state = {"rlock": rlock, "entries": migrated}
        setattr(sys, _GPU_LOCK_REGISTRY_ATTR, state)
    return state


def _acquire_reentrant_flock(lock_path: str | Path, owner_label: str = "gpu_mutex") -> tuple[tuple[int, str], int, float]:
    """Acquire or re-enter the process-wide exclusive flock keyed by (thread_ident, realpath)."""
    resolved = os.path.realpath(str(lock_path))
    state = _get_shared_gpu_lock_state()
    rlock: threading.RLock = state["rlock"]
    entries: dict[tuple[int, str], dict[str, Any]] = state["entries"]
    key = (threading.get_ident(), resolved)

    with rlock:
        existing = entries.get(key)
        if existing is not None:
            existing["count"] += 1
            return key, int(existing["fd"]), 0.0

    Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    fd = os.open(resolved, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        wait_sec = time.monotonic() - t0
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()} {owner_label}\n".encode("utf-8"))
    except BaseException:
        os.close(fd)
        raise

    with rlock:
        existing = entries.get(key)
        if existing is not None:
            existing["count"] += 1
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
            return key, int(existing["fd"]), wait_sec
        entries[key] = {"fd": fd, "count": 1}
    return key, fd, wait_sec


def _release_reentrant_flock(key: tuple[int, str]) -> None:
    """Decrement re-entrancy refcount and unlock/close FD only when depth returns to zero."""
    state = _get_shared_gpu_lock_state()
    rlock: threading.RLock = state["rlock"]
    entries: dict[tuple[int, str], dict[str, Any]] = state["entries"]
    should_close: dict[str, Any] | None = None
    with rlock:
        entry = entries.get(key)
        if entry is None:
            return
        entry["count"] -= 1
        if entry["count"] <= 0:
            should_close = entries.pop(key)
    if should_close is not None:
        fd = int(should_close["fd"])
        legacy_fh = should_close.get("fh")
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            if legacy_fh is not None:
                legacy_fh.close()
            else:
                os.close(fd)


@contextlib.contextmanager
def gpu_mutex(lock_path: str | Path | None = _DEFAULT_LOCK) -> Iterator[None]:
    """Public reentrant exclusive flock mutex backed by sys._vfx_studio_gpu_lock_state."""
    resolved = resolve_gpu_lock_path(lock_path)
    if resolved is None:
        yield
        return
    key, _fd, _wait = _acquire_reentrant_flock(resolved, owner_label="gpu_mutex")
    try:
        yield
    finally:
        _release_reentrant_flock(key)


class VramLeaseError(RuntimeError):
    """Raised when a phase exceeds its VRAM lease ceiling or leaks across flush."""

    def __init__(self, error_token: str, message: str, telemetry: dict[str, Any] | None = None) -> None:
        self.error_token = error_token
        self.telemetry = telemetry or {}
        super().__init__(f"{error_token}: {message}")


@dataclass
class VramLeaseTelemetry:
    """Measured per-phase CUDA memory statistics in MiB."""

    phase_id: str
    ceiling_mb: float
    post_flush_max_mb: float
    requested_mb: float
    baseline_allocated_mb: float = 0.0
    peak_mb: float = 0.0
    post_flush_mb: float = 0.0
    post_flush_reserved_mb: float = 0.0
    flushed: bool = False
    lock_path: str | None = None
    lock_acquired: bool = False
    lock_wait_sec: float = 0.0


def resolve_gpu_lock_path(lock_path: str | Path | None | object = _DEFAULT_LOCK) -> Path | None:
    """Resolve effective cross-session GPU mutex path (env VFX_GPU_LOCK_PATH or /tmp/agvfx-gpu.lock)."""
    if lock_path is None:
        return None
    if lock_path is _DEFAULT_LOCK:
        env_val = os.environ.get("VFX_GPU_LOCK_PATH", "").strip()
        return Path(env_val) if env_val else Path(DEFAULT_GPU_LOCK_PATH)
    raw = str(lock_path).strip()
    return Path(raw) if raw else None


class VramPhaseLease:
    """Context manager enforcing a hard CUDA memory ceiling, cross-process flock, and post-phase flush.

    Tracks process-local live CUDA allocations via torch.cuda so desktop display
    VRAM is excluded from leak detection while hard OOM ceilings still fail closed.
    An exclusive POSIX fcntl.flock prevents cross-session RTX 4080 VRAM collisions
    between vfx-gpu-studio and antigravity-vfx-studio.
    """

    def __init__(
        self,
        phase_id: str,
        ceiling_mb: float = DEFAULT_VRAM_CEILING_MB,
        post_flush_max_mb: float = MAX_POST_FLUSH_VRAM_MB,
        requested_mb: float = 0.0,
        device: str | torch.device = "cuda",
        lock_path: str | Path | None | object = _DEFAULT_LOCK,
    ) -> None:
        self.phase_id = phase_id
        self.ceiling_mb = float(ceiling_mb)
        self.post_flush_max_mb = float(post_flush_max_mb)
        self.requested_mb = float(requested_mb)
        self.device = torch.device(device)
        self.lock_path = resolve_gpu_lock_path(lock_path)
        self._lock_fd: int | None = None
        self._lock_key: tuple[int, str] | None = None
        self._owned_refs: list[Any] = []
        self.telemetry = VramLeaseTelemetry(
            phase_id=phase_id,
            ceiling_mb=self.ceiling_mb,
            post_flush_max_mb=self.post_flush_max_mb,
            requested_mb=self.requested_mb,
            lock_path=str(self.lock_path) if self.lock_path is not None else None,
        )

    def _acquire_lock(self) -> None:
        if self.lock_path is None:
            return
        key, fd, wait_sec = _acquire_reentrant_flock(self.lock_path, owner_label=self.phase_id)
        self._lock_fd = fd
        self._lock_key = key
        self.telemetry.lock_acquired = True
        self.telemetry.lock_wait_sec = wait_sec

    def _release_lock(self) -> None:
        key = self._lock_key
        if key is None:
            return
        self._lock_fd = None
        self._lock_key = None
        try:
            _release_reentrant_flock(key)
        finally:
            self.telemetry.lock_acquired = False

    def register(self, obj: Any) -> Any:
        """Register a tensor/model for deterministic reference clearing on exit."""
        self._owned_refs.append(obj)
        return obj

    def _cuda_active(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _device_index(self) -> int:
        if self.device.index is not None:
            return int(self.device.index)
        return int(torch.cuda.current_device())

    def check_ceiling(self) -> float:
        """Verify live peak CUDA memory remains within ceiling; return peak MiB."""
        if not self._cuda_active():
            return 0.0
        idx = self._device_index()
        peak_mb = torch.cuda.max_memory_allocated(idx) / _MIB
        self.telemetry.peak_mb = peak_mb
        effective_ceiling = min(self.ceiling_mb, float(DEFAULT_VRAM_CEILING_MB))
        if peak_mb > effective_ceiling:
            raise VramLeaseError(
                ERR_VRAM_LEASE_EXCEEDED,
                f"phase={self.phase_id} peak={peak_mb:.2f} MiB > ceiling={effective_ceiling:.2f} MiB",
                telemetry=self.telemetry.__dict__.copy(),
            )
        return peak_mb

    def force_flush(self) -> float:
        """Release registered objects, GC, clear CUDA allocator caches, and return live MiB."""
        self._owned_refs.clear()
        gc.collect()
        if not self._cuda_active():
            self.telemetry.post_flush_mb = 0.0
            self.telemetry.post_flush_reserved_mb = 0.0
            self.telemetry.flushed = True
            return 0.0
        idx = self._device_index()
        torch.cuda.synchronize(idx)
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        allocated_mb = torch.cuda.memory_allocated(idx) / _MIB
        reserved_mb = torch.cuda.memory_reserved(idx) / _MIB
        self.telemetry.post_flush_mb = allocated_mb
        self.telemetry.post_flush_reserved_mb = reserved_mb
        self.telemetry.flushed = True
        return allocated_mb

    def __enter__(self) -> "VramPhaseLease":
        if self.ceiling_mb > float(DEFAULT_VRAM_CEILING_MB):
            raise VramLeaseError(
                ERR_VRAM_LEASE_EXCEEDED,
                f"phase={self.phase_id} ceiling_mb={self.ceiling_mb:.2f} exceeds hardware limit "
                f"{DEFAULT_VRAM_CEILING_MB:.2f} MiB",
                telemetry=self.telemetry.__dict__.copy(),
            )
        if self.requested_mb > self.ceiling_mb:
            raise VramLeaseError(
                ERR_VRAM_LEASE_EXCEEDED,
                f"phase={self.phase_id} requested_mb={self.requested_mb:.2f} exceeds lease ceiling "
                f"{self.ceiling_mb:.2f} MiB",
                telemetry=self.telemetry.__dict__.copy(),
            )
        if not self._cuda_active():
            raise RuntimeError(f"CUDA device required for VramPhaseLease(phase={self.phase_id})")

        self._acquire_lock()
        try:
            idx = self._device_index()
            gc.collect()
            torch.cuda.synchronize(idx)
            torch.cuda.empty_cache()
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            free_mb = free_bytes / _MIB
            if self.requested_mb > 0.0 and self.requested_mb > free_mb:
                raise VramLeaseError(
                    ERR_VRAM_LEASE_EXCEEDED,
                    f"phase={self.phase_id} requested_mb={self.requested_mb:.2f} exceeds currently free "
                    f"VRAM {free_mb:.2f} MiB (total={total_bytes / _MIB:.2f} MiB)",
                    telemetry=self.telemetry.__dict__.copy(),
                )
            torch.cuda.reset_peak_memory_stats(idx)
            self.telemetry.baseline_allocated_mb = torch.cuda.memory_allocated(idx) / _MIB
        except Exception:
            self._release_lock()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            peak_mb = 0.0
            if self._cuda_active():
                idx = self._device_index()
                peak_mb = torch.cuda.max_memory_allocated(idx) / _MIB
                self.telemetry.peak_mb = peak_mb
            post_flush_mb = self.force_flush()

            # Never mask an active exception raised inside the phase body.
            if exc_type is not None:
                return False

            effective_ceiling = min(self.ceiling_mb, float(DEFAULT_VRAM_CEILING_MB))
            if peak_mb > effective_ceiling:
                raise VramLeaseError(
                    ERR_VRAM_LEASE_EXCEEDED,
                    f"phase={self.phase_id} peak={peak_mb:.2f} MiB > ceiling={effective_ceiling:.2f} MiB",
                    telemetry=self.telemetry.__dict__.copy(),
                )
            if post_flush_mb > self.post_flush_max_mb:
                raise VramLeaseError(
                    ERR_VRAM_FLUSH_LEAK,
                    f"phase={self.phase_id} post_flush={post_flush_mb:.2f} MiB > limit="
                    f"{self.post_flush_max_mb:.2f} MiB (leaked live CUDA tensors across barrier)",
                    telemetry=self.telemetry.__dict__.copy(),
                )
            return False
        finally:
            self._release_lock()

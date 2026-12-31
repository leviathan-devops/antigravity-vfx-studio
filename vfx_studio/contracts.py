"""Frozen Phase-0 Shared Interface Contracts for vfx-gpu-studio.

READ-ONLY FOR BUILD WORKERS (W1, W2, W3).
All pipeline modules (vfx_studio), Fractal VFX Translator modules (vfx_translator),
benchmarks, and mechanical firewalls compile against this single source of truth.
Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

MediaDomain = Literal["video", "photo", "audio", "multi"]
PhaseId = Literal["phase0_decompile", "phase1_leaf", "phase2_finish"]
IntensityBand = Literal["subtle", "natural", "strong"]
MacroPipeline = Literal[
    "MACRO-VIDEO-POLISH",
    "MACRO-PHOTO-RETOUCH",
    "MACRO-MULTI-CLIP-SPLICE",
    "MACRO-AUDIO-MASTER",
]

# Frozen RTX 4080 (12.45 GB) hardware lease ceiling & post-flush leak bar
DEFAULT_VRAM_CEILING_MB: int = 10240
MAX_POST_FLUSH_VRAM_MB: int = 256

# Canonical orthogonal defect bits (11 bits — includes multi_clip_splice)
CANONICAL_DEFECT_BITS: tuple[str, ...] = (
    "glitch_roi",
    "rigid_surface_warp",
    "rigid_fabric",
    "micro_expression_drop",
    "gaze_drift",
    "plastic_grain",
    "edge_halo",
    "color_washout",
    "cadence_stutter",
    "audio_hiss",
    "multi_clip_splice",
)

# Canonical foreground / identity preservation locks (6 bits)
CANONICAL_PRESERVE_LOCKS: tuple[str, ...] = (
    "hands_fingers",
    "hair_strands",
    "jewelry_necklace",
    "eyes_teeth",
    "rigid_bg",
    "face_identity",
)

# Frozen error tokens (exited nonzero by mechanical predicates & firewall)
ERR_VRAM_LEASE_EXCEEDED = "VRAM_LEASE_EXCEEDED"
ERR_VRAM_FLUSH_LEAK = "VRAM_FLUSH_LEAK"
ERR_GPU_MEDIA_CPU_FALLBACK = "GPU_MEDIA_CPU_FALLBACK"
ERR_FTA_NEGATIVE_INFINITY_VETO = "FTA_NEGATIVE_INFINITY_VETO"
ERR_VFX_PHASE_COMMIT_UNCONSUMED = "VFX_PHASE_COMMIT_UNCONSUMED"
ERR_VFX_REGEX_INTENT_FORBIDDEN = "VFX_REGEX_INTENT_FORBIDDEN"
ERR_VFX_TRANSLATOR_UNGROUNDED = "VFX_TRANSLATOR_UNGROUNDED"
ERR_FROZEN_BASELINE_TAMPERED = "FROZEN_BASELINE_TAMPERED"
ERR_WORKER_PHANTOM_DELIVERY = "WORKER_PHANTOM_DELIVERY"


@dataclass(frozen=True)
class TimeSpanMask:
    """FTA ValidMask for temporal bounds: valid=False when operator gave no timestamps."""

    valid: bool
    start_sec: float | None = None
    end_sec: float | None = None
    beat_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VfxIntentTensor:
    """Typed output of a structured VFX Translation / Direction Engine."""

    raw_prompt: str
    repaired_prompt: str
    is_vfx_request: bool
    media_domain: MediaDomain
    active_defect_mask: dict[str, bool]
    preserve_lock_mask: dict[str, bool]
    intensity: IntensityBand
    physics_feel: str
    time_span: TimeSpanMask
    triggered_axioms: list[str]
    system_one_latency_ms: float
    system_one_http_calls: int = 1
    backend_model: str = "gemini-decision-2"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["time_span"] = self.time_span.to_dict()
        return d


@dataclass(frozen=True)
class PhaseRecipe:
    """Deterministic Phase-Commit execution recipe compiled from VfxIntentTensor."""

    shot_id: str
    macro_pipeline: MacroPipeline
    resolution: tuple[int, int] = (1080, 1920)
    fps: float = 60.0
    vram_ceiling_mb: int = DEFAULT_VRAM_CEILING_MB
    enable_nvdec: bool = True
    enable_nvenc: bool = True
    phase0_extractors: list[str] = field(default_factory=list)
    phase1_leaf_ops: list[str] = field(default_factory=list)
    preserve_locks: list[str] = field(default_factory=list)
    fta_veto_checks: list[str] = field(default_factory=list)
    triggered_axioms: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    supervisor_directive: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolution"] = list(self.resolution)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhaseRecipe":
        res = data.get("resolution", [1080, 1920])
        return cls(
            shot_id=str(data["shot_id"]),
            macro_pipeline=data["macro_pipeline"],
            resolution=(int(res[0]), int(res[1])),
            fps=float(data.get("fps", 60.0)),
            vram_ceiling_mb=int(data.get("vram_ceiling_mb", DEFAULT_VRAM_CEILING_MB)),
            enable_nvdec=bool(data.get("enable_nvdec", True)),
            enable_nvenc=bool(data.get("enable_nvenc", True)),
            phase0_extractors=list(data.get("phase0_extractors", [])),
            phase1_leaf_ops=list(data.get("phase1_leaf_ops", [])),
            preserve_locks=list(data.get("preserve_locks", [])),
            fta_veto_checks=list(data.get("fta_veto_checks", [])),
            triggered_axioms=list(data.get("triggered_axioms", [])),
            params=dict(data.get("params", {})),
            supervisor_directive=str(data.get("supervisor_directive", "")),
        )


@dataclass(frozen=True)
class FtaGateResult:
    """Result of deterministic FTA -Infinity quality & physics gate."""

    passed: bool
    score: float  # Finite float on pass, float("-inf") on hard veto
    veto_token: str | None = None
    veto_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["score"] = "-Infinity" if self.score == float("-inf") else self.score
        return d


@dataclass(frozen=True)
class PhaseCommitManifest:
    """Immutable on-disk commit record persisted in SQLite WAL WorkLedger."""

    shot_id: str
    phase_id: PhaseId
    commit_sha256: str
    parent_commit_sha256: str | None
    artifacts: dict[str, str]
    vram_peak_mb: float
    vram_post_flush_mb: float
    elapsed_sec: float
    hardware_codec_used: bool
    fta_score: float
    fta_veto_reason: str | None = None
    consumed_by: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fta_score"] = "-Infinity" if self.fta_score == float("-inf") else self.fta_score
        return d

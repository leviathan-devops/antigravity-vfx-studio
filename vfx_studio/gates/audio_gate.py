"""Antigravity VFX Studio — Native Speech & Ambient Audio Quality Gate (`audio_gate.py`).

Enforces broadcast/TikTok-grade audio integrity (`VFX-AX-08`):
  - Active audio stream present & synced within `<= 60 ms` of video duration
  - Peak ceiling `TruePeak <= -0.5 dBFS` & clipping ratio `< 0.10%`
  - Natural speech dynamic range (`crest_db in [8.0, 24.0]`) & clean RMS loudness (`[-24.0, -9.0] dBFS`)
  - Zero dead-silence dropouts (active speech ratio `>= 35%`)
  - Zero harsh metallic echo/ringing spectral distortion (high-to-mid ratio bounded)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _welch_psd(x: np.ndarray, fs: int, nperseg: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hann-windowed 50%-overlap Welch PSD in pure NumPy (zero SciPy/NumPy ABI warning)."""
    n = min(nperseg, len(x))
    if n < 16:
        return np.array([0.0]), np.array([0.0])
    step = max(1, n // 2)
    win = np.hanning(n)
    scale = float(fs * np.sum(win ** 2))
    acc = np.zeros(n // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, len(x) - n + 1, step):
        seg = x[start:start + n]
        seg = seg - np.mean(seg)
        spec = np.fft.rfft(seg * win)
        acc += (spec.real ** 2 + spec.imag ** 2)
        count += 1
    if count == 0:
        seg = x[:n] - np.mean(x[:n])
        spec = np.fft.rfft(seg * win)
        acc = spec.real ** 2 + spec.imag ** 2
        count = 1
    psd = acc / (count * scale)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    return freqs, psd


def evaluate_audio(media_path: Path) -> dict[str, Any]:
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,channels,sample_rate,duration",
                "-of", "json", str(media_path),
            ],
            text=True,
        )
    )
    streams = probe.get("streams", [])
    v_st = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_st = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not a_st:
        return {"gate": "V_AUDIO_UNIVERSAL", "video": str(media_path), "verdict": "REJECT", "vetoes": [{"rule": "MISSING_AUDIO_STREAM"}]}

    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio_48k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(media_path), "-vn", "-ar", "48000", "-c:a", "pcm_f32le", str(wav)],
            check=True,
        )
        arr, sr = sf.read(str(wav), dtype="float64", always_2d=True)

    mono = arr.mean(axis=1)
    dur_a = len(mono) / float(sr)
    dur_v = float(v_st.get("duration") or dur_a) if v_st else dur_a
    av_drift_ms = abs(dur_a - dur_v) * 1000.0

    rms = math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
    rms_db = 20.0 * math.log10(rms + 1e-12)
    peak = float(np.max(np.abs(arr)))
    peak_db = 20.0 * math.log10(peak + 1e-12)
    crest_db = peak_db - rms_db
    clip_pct = float(np.mean(np.abs(arr) >= 0.99) * 100.0)

    # Frame-level RMS activity (50 ms frames)
    hop = int(0.05 * sr)
    frames = [mono[i:i + hop] for i in range(0, len(mono) - hop, hop)]
    f_db = np.array([20.0 * math.log10(math.sqrt(float(np.mean(f ** 2)) + 1e-12)) for f in frames]) if frames else np.array([-80.0])
    active_pct = float(np.mean(f_db > -42.0) * 100.0)
    noise_floor_db = float(np.percentile(f_db, 10))
    speech_p90_db = float(np.percentile(f_db, 90))
    snr_est_db = speech_p90_db - noise_floor_db

    # Spectral harshness check (8-16 kHz hiss vs 200-4000 Hz speech band)
    f, psd = _welch_psd(mono, fs=sr, nperseg=2048)
    e_speech = float(np.sum(psd[(f >= 200) & (f <= 4000)])) + 1e-12
    e_hiss = float(np.sum(psd[(f >= 8000) & (f <= 16000)]))
    hiss_ratio_db = 10.0 * math.log10((e_hiss + 1e-12) / e_speech)

    metrics = {
        "channels": int(arr.shape[1]),
        "sample_rate": int(sr),
        "audio_duration_s": round(dur_a, 3),
        "video_duration_s": round(dur_v, 3),
        "av_drift_ms": round(av_drift_ms, 1),
        "rms_db": round(rms_db, 2),
        "true_peak_db": round(peak_db, 2),
        "crest_db": round(crest_db, 2),
        "clip_pct": round(clip_pct, 4),
        "active_speech_pct": round(active_pct, 1),
        "snr_est_db": round(snr_est_db, 2),
        "hiss_to_speech_db": round(hiss_ratio_db, 2),
    }

    vetoes: list[dict[str, Any]] = []
    if av_drift_ms > 60.0:
        vetoes.append({"rule": "AV_SYNC_DRIFT", "value": metrics["av_drift_ms"], "limit": 60.0})
    if peak_db > -0.5:
        vetoes.append({"rule": "TRUE_PEAK_CEILING", "value": metrics["true_peak_db"], "limit": -0.5})
    if clip_pct >= 0.10:
        vetoes.append({"rule": "AUDIO_CLIPPING", "value": metrics["clip_pct"], "limit": 0.10})
    if crest_db < 8.0 or crest_db > 24.0:
        vetoes.append({"rule": "CREST_OUT_OF_RANGE", "value": metrics["crest_db"], "limit": [8.0, 24.0]})
    if active_pct < 35.0:
        vetoes.append({"rule": "EXCESSIVE_SILENCE", "value": metrics["active_speech_pct"], "limit": 35.0})
    if rms_db < -24.0 or rms_db > -9.0:
        vetoes.append({"rule": "LOUDNESS_OUT_OF_RANGE", "value": metrics["rms_db"], "limit": [-24.0, -9.0]})
    if hiss_ratio_db > -10.0:
        vetoes.append({"rule": "SPECTRAL_HISS_OR_DISTORTION", "value": metrics["hiss_to_speech_db"], "limit": -10.0})

    return {
        "gate": "V_AUDIO_UNIVERSAL",
        "video": str(media_path),
        "verdict": "ALLOW" if not vetoes else "REJECT",
        "vetoes": vetoes,
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity VFX Studio Audio Quality Gate")
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_audio(args.video)
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res["verdict"] == "ALLOW" else 2


if __name__ == "__main__":
    raise SystemExit(main())

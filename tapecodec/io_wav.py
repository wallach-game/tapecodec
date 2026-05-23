"""WAV I/O — 16-bit PCM, mono or stereo, with clip-safe normalization."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


INT16_MAX = 32767


def write_wav(path: str | Path, signal: np.ndarray, sample_rate: int) -> None:
    """Write `signal` to a 16-bit WAV. Shape (N,) → mono, (N, 2) → stereo."""
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim == 1:
        channels = 1
        interleaved = sig
    elif sig.ndim == 2 and sig.shape[1] == 2:
        channels = 2
        interleaved = sig.reshape(-1)  # already interleaved L,R,L,R when row-major (N,2)
    else:
        raise ValueError(f"signal must be 1-D mono or (N,2) stereo, got shape {sig.shape}")

    peak = np.max(np.abs(interleaved))
    if peak > 0.95:
        interleaved = interleaved * (0.95 / peak)

    pcm = np.clip(interleaved * INT16_MAX, -INT16_MAX, INT16_MAX).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (signal, sample_rate). Stereo signals are shape (N, 2)."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        sample_rate = w.getframerate()
        sample_width = w.getsampwidth()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    if sample_width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / INT16_MAX
    elif sample_width == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483647
    elif sample_width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    else:
        raise ValueError(f"unsupported sample width {sample_width}")

    if channels == 1:
        return pcm, sample_rate
    return pcm.reshape(-1, channels), sample_rate


def make_stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Interleave two mono signals into a (N, 2) stereo array, padding the shorter."""
    n = max(len(left), len(right))
    if len(left) < n:
        left = np.concatenate([left, np.zeros(n - len(left), dtype=left.dtype)])
    if len(right) < n:
        right = np.concatenate([right, np.zeros(n - len(right), dtype=right.dtype)])
    return np.stack([left, right], axis=1).astype(np.float32)

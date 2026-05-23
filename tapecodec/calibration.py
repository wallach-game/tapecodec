"""Generate a calibration tone WAV to set deck record levels."""

from __future__ import annotations

import numpy as np

from tapecodec import io_wav


def make_calibration(sample_rate: int = 48000, duration: float = 30.0) -> np.ndarray:
    """Generate a tone sequence: 1 kHz @ -3 dBFS for level setting + band sweep."""
    out = []
    t = np.arange(int(15 * sample_rate)) / sample_rate
    out.append(np.sin(2 * np.pi * 1000 * t) * 0.707)  # -3 dBFS

    from scipy.signal import chirp as _chirp
    t2 = np.arange(int(15 * sample_rate)) / sample_rate
    out.append(_chirp(t2, f0=100, t1=15, f1=12000, method="log") * 0.5)

    sig = np.concatenate(out).astype(np.float32)
    return sig


def write_calibration(path: str, sample_rate: int = 48000) -> None:
    sig = make_calibration(sample_rate)
    io_wav.write_wav(path, sig, sample_rate)

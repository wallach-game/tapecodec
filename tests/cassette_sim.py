"""Simulate the impairments a real cassette deck adds to audio.

Used by tests/test_noise.py and as a CLI tool for shell experiments:

    python -m tests.cassette_sim input.wav output.wav --snr 35 --flutter 0.002
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.signal import butter, sosfilt


def bandlimit(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Tape frequency response: HP ~80 Hz, LP ~12 kHz, gentle slopes."""
    sos_hp = butter(2, 80, btype="high", fs=sample_rate, output="sos")
    sos_lp = butter(4, 12000, btype="low", fs=sample_rate, output="sos")
    return sosfilt(sos_lp, sosfilt(sos_hp, signal))


def add_hiss(signal: np.ndarray, snr_db: float, rng) -> np.ndarray:
    sig_power = np.mean(signal ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10))
    return signal + rng.normal(0, np.sqrt(noise_power), size=len(signal)).astype(np.float32)


def add_hum(signal: np.ndarray, sample_rate: int, amplitude: float = 0.003) -> np.ndarray:
    t = np.arange(len(signal)) / sample_rate
    hum = (np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 100 * t)
           + 0.1 * np.sin(2 * np.pi * 150 * t))
    return signal + (amplitude * hum).astype(np.float32)


def apply_wow_flutter(signal: np.ndarray, sample_rate: int,
                      wow_rate: float = 1.5, wow_depth: float = 0.001,
                      flutter_rate: float = 12.0, flutter_depth: float = 0.0008,
                      rng=None) -> np.ndarray:
    """Modulate the effective sample rate slowly (wow) and quickly (flutter).

    `depth` is fractional, e.g. 0.001 = ±0.1% speed variation.
    """
    rng = rng or np.random.default_rng(0)
    n = len(signal)
    t = np.arange(n) / sample_rate
    wow_phase = rng.uniform(0, 2 * np.pi)
    flut_phase = rng.uniform(0, 2 * np.pi)
    drift = (wow_depth * np.sin(2 * np.pi * wow_rate * t + wow_phase)
             + flutter_depth * np.sin(2 * np.pi * flutter_rate * t + flut_phase))
    # Integrate drift to get a time-warping function: out[i] = signal at warped index.
    src_index = np.cumsum(1.0 + drift)
    src_index = src_index - src_index[0]
    src_index = np.clip(src_index, 0, n - 1.001)
    i0 = src_index.astype(np.int64)
    frac = src_index - i0
    return ((1 - frac) * signal[i0] + frac * signal[i0 + 1]).astype(np.float32)


def add_dropouts(signal: np.ndarray, sample_rate: int, n_dropouts: int = 3,
                 min_ms: float = 5.0, max_ms: float = 30.0, rng=None) -> np.ndarray:
    """Brief amplitude dips, modeling oxide flake / azimuth glitches."""
    rng = rng or np.random.default_rng(1)
    out = signal.copy()
    for _ in range(n_dropouts):
        dur = int(rng.uniform(min_ms, max_ms) * sample_rate / 1000)
        if dur <= 0 or dur >= len(out):
            continue
        start = int(rng.uniform(0, len(out) - dur))
        gain = rng.uniform(0.05, 0.25)
        # Smooth ramp in/out to avoid generating a click that confuses the chirp matched filter.
        ramp = min(dur // 4, int(0.002 * sample_rate))
        env = np.full(dur, gain, dtype=np.float32)
        if ramp > 0:
            env[:ramp] = np.linspace(1.0, gain, ramp)
            env[-ramp:] = np.linspace(gain, 1.0, ramp)
        out[start:start + dur] *= env
    return out


def simulate_cassette(signal: np.ndarray, sample_rate: int,
                      snr_db: float = 35.0,
                      wow_depth: float = 0.0005,
                      flutter_depth: float = 0.0008,
                      hum_amp: float = 0.003,
                      n_dropouts: int = 3,
                      seed: int = 0) -> np.ndarray:
    """Apply the full chain. `signal` may be mono or (N, 2) stereo.

    Defaults reflect a typical good consumer deck (±0.05% wow / ±0.08% flutter,
    35 dB SNR). Override per call for high-end or cheap decks.
    """
    rng = np.random.default_rng(seed)
    if signal.ndim == 2:
        return np.stack([
            simulate_cassette(signal[:, c], sample_rate, snr_db, wow_depth,
                              flutter_depth, hum_amp, n_dropouts, seed=seed + c)
            for c in range(signal.shape[1])
        ], axis=1)

    x = signal.astype(np.float32)
    x = bandlimit(x, sample_rate)
    x = apply_wow_flutter(x, sample_rate, wow_depth=wow_depth,
                          flutter_depth=flutter_depth, rng=rng)
    x = add_hum(x, sample_rate, amplitude=hum_amp)
    x = add_dropouts(x, sample_rate, n_dropouts=n_dropouts, rng=rng)
    x = add_hiss(x, snr_db=snr_db, rng=rng)
    x = np.tanh(x * 1.05) / np.tanh(1.05)
    return x.astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--snr", type=float, default=35.0, help="dB")
    p.add_argument("--wow", type=float, default=0.0005, help="fractional, ±0.05%% default")
    p.add_argument("--flutter", type=float, default=0.0008, help="fractional, ±0.08%% default")
    p.add_argument("--hum", type=float, default=0.003)
    p.add_argument("--dropouts", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from tapecodec import io_wav
    sig, sr = io_wav.read_wav(args.input)
    out = simulate_cassette(sig, sr, snr_db=args.snr,
                            wow_depth=args.wow, flutter_depth=args.flutter,
                            hum_amp=args.hum, n_dropouts=args.dropouts, seed=args.seed)
    io_wav.write_wav(args.output, out, sr)
    print(f"wrote {args.output}: SNR={args.snr} dB, "
          f"wow=±{args.wow*100:.3f}%, flutter=±{args.flutter*100:.3f}%, "
          f"hum={args.hum}, {args.dropouts} dropouts")


if __name__ == "__main__":
    main()

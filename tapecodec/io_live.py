"""Live audio playback / record via PortAudio (sounddevice)."""

from __future__ import annotations

import numpy as np

from tapecodec import io_wav


def play_signal(signal: np.ndarray, sample_rate: int, device: str | None = None) -> None:
    """Block until playback finishes."""
    import sounddevice as sd  # local import: optional dep
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    sd.play(sig, samplerate=sample_rate, device=device)
    sd.wait()


def record(seconds: float, sample_rate: int = 48000, channels: int = 2,
           device: str | None = None) -> np.ndarray:
    """Block until `seconds` of audio captured. Returns (N, channels) float32."""
    import sounddevice as sd
    n = int(seconds * sample_rate)
    buf = sd.rec(n, samplerate=sample_rate, channels=channels, device=device, dtype="float32")
    sd.wait()
    return buf if channels > 1 else buf.reshape(-1)


def play_wav(path: str, device: str | None = None) -> None:
    sig, sr = io_wav.read_wav(path)
    play_signal(sig, sr, device=device)


def record_to_wav(path: str, seconds: float, sample_rate: int = 48000,
                  channels: int = 2, device: str | None = None) -> None:
    sig = record(seconds, sample_rate=sample_rate, channels=channels, device=device)
    io_wav.write_wav(path, sig, sample_rate)


def play_and_record(signal: np.ndarray, sample_rate: int,
                     pre_silence: float = 0.5, post_silence: float = 1.0,
                     in_device: str | None = None,
                     out_device: str | None = None) -> np.ndarray:
    """Simultaneously play `signal` and record from line-in. Returns the recording.

    Used by the `loopback` self-test: connect line-out → line-in with a cable to
    exercise the full DAC→ADC path with no cassette involved.
    """
    import sounddevice as sd
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    # Add silence to both ends so the recording captures the signal even if
    # the playback/record streams don't start in perfect lockstep.
    pad_pre = np.zeros((int(pre_silence * sample_rate), sig.shape[1]), dtype=np.float32)
    pad_post = np.zeros((int(post_silence * sample_rate), sig.shape[1]), dtype=np.float32)
    padded = np.concatenate([pad_pre, sig, pad_post], axis=0)
    # sd.playrec takes a single `device` arg; for distinct in/out use a tuple.
    if in_device is None and out_device is None:
        device = None
    elif in_device == out_device:
        device = in_device
    else:
        device = (in_device, out_device)
    recorded = sd.playrec(padded, samplerate=sample_rate,
                          channels=sig.shape[1],
                          device=device,
                          dtype="float32")
    sd.wait()
    return recorded if sig.shape[1] > 1 else recorded.reshape(-1)

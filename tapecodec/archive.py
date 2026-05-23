"""Cassette → high-quality archival capture.

For preserving original cassette audio (music, voice recordings, historical
material). Distinct from the data-storage mode: here we want bit-perfect capture
of whatever the deck plays back, in a lossless format suitable for long-term
preservation.

Defaults are FLAC, 24-bit, 96 kHz, stereo — the standard for cultural-heritage
audio archives (IASA-TC 04 baseline).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np


def record_archive(
    output_path: str | Path,
    *,
    side_a: float | None = None,
    side_b: float | None = None,
    sample_rate: int = 96000,
    bit_depth: int = 24,
    device: str | None = None,
    metadata: dict | None = None,
) -> None:
    """Record cassette tape to lossless FLAC. Either captures a single duration
    (`side_a` minutes only, no pause) or both sides with a pause for flipping.

    Writes <output>.flac and <output>.metadata.json.
    """
    import sounddevice as sd
    import soundfile as sf

    output = Path(output_path)
    flac_path = output.with_suffix(".flac")
    meta_path = output.with_suffix(".metadata.json")

    if side_a is None:
        raise ValueError("must specify --side-a duration in minutes")

    subtype = {16: "PCM_16", 24: "PCM_24"}.get(bit_depth)
    if subtype is None:
        raise ValueError(f"unsupported bit_depth {bit_depth}")

    sides = []
    print(f"Press Play on the deck, then ENTER to start capturing side A ({side_a} min)...", end="", flush=True)
    input()
    started_a = dt.datetime.now().isoformat(timespec="seconds")
    sig_a = sd.rec(int(side_a * 60 * sample_rate),
                   samplerate=sample_rate, channels=2, device=device, dtype="float32")
    sd.wait()
    sides.append(("A", started_a, sig_a))

    if side_b is not None:
        print(f"Flip the tape, press Play, then ENTER to start side B ({side_b} min)...", end="", flush=True)
        input()
        started_b = dt.datetime.now().isoformat(timespec="seconds")
        sig_b = sd.rec(int(side_b * 60 * sample_rate),
                       samplerate=sample_rate, channels=2, device=device, dtype="float32")
        sd.wait()
        sides.append(("B", started_b, sig_b))

    # Concatenate sides with a 1-second silent marker between them.
    silence = np.zeros((sample_rate, 2), dtype=np.float32)
    parts = []
    for i, (_label, _ts, sig) in enumerate(sides):
        if i > 0:
            parts.append(silence)
        parts.append(sig)
    combined = np.concatenate(parts, axis=0)
    sf.write(str(flac_path), combined, sample_rate, subtype=subtype)

    full_meta = {
        "format": "FLAC",
        "bit_depth": bit_depth,
        "sample_rate": sample_rate,
        "channels": 2,
        "sides": [
            {"label": label, "captured_at": ts, "duration_seconds": len(sig) / sample_rate}
            for (label, ts, sig) in sides
        ],
        "side_separator": "1 second silence between sides",
        "user_metadata": metadata or {},
    }
    meta_path.write_text(json.dumps(full_meta, indent=2))

    total_min = combined.shape[0] / sample_rate / 60
    size_mb = flac_path.stat().st_size / (1024 * 1024)
    print(f"wrote {flac_path} ({size_mb:.1f} MB, {total_min:.1f} min)")
    print(f"wrote {meta_path}")

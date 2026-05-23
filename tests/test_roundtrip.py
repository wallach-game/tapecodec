import os
import numpy as np
import pytest

from tapecodec import framing, modulation


def test_modulation_roundtrip_clean():
    params = modulation.OFDMParams(constellation_bits=4)
    bits = np.random.RandomState(0).randint(0, 2, size=params.bits_per_symbol * 5, dtype=np.uint8)
    sig = modulation.modulate(bits, params)
    recovered = modulation.demodulate(sig, 5, params)
    assert np.array_equal(recovered, bits)


def test_modulation_roundtrip_qpsk():
    params = modulation.OFDMParams(constellation_bits=2)
    bits = np.random.RandomState(1).randint(0, 2, size=params.bits_per_symbol * 8, dtype=np.uint8)
    sig = modulation.modulate(bits, params)
    recovered = modulation.demodulate(sig, 8, params)
    assert np.array_equal(recovered, bits)


def test_side_roundtrip_small():
    payload = os.urandom(2000)
    sha = b"\x00" * 32
    sig = framing.encode_side(
        payload, side_index=1, total_sides=1, side_offset=0,
        original_size=len(payload), sha256_full=sha,
        sample_rate=48000, constellation_bits=4, rs_k=204, compressed=False,
    )
    decoded = framing.decode_side(sig, sample_rate=48000)
    assert decoded.payload_bytes == payload
    assert decoded.header.side_index == 1
    assert decoded.header.total_sides == 1


def test_file_roundtrip_single_side():
    data = os.urandom(5000)
    signals, headers = framing.encode_file(
        data, sample_rate=48000, constellation_bits=4, rs_k=204,
        side_minutes=10.0, compress=True,
    )
    # Small payloads get split into 2 channel-sides so the stereo WAV uses both
    # channels; bigger payloads use more.
    assert len(signals) >= 1
    decoded_sides = [framing.decode_side(s, sample_rate=48000) for s in signals]
    recovered = framing.decode_sides(decoded_sides)
    assert recovered == data

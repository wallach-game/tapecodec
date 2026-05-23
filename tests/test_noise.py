"""Verify full encode→cassette-sim→decode survives realistic deck conditions."""

import os
import numpy as np
import pytest

from tapecodec import framing, io_wav
from tests import cassette_sim


@pytest.fixture
def small_payload():
    return os.urandom(8000)


def _roundtrip_through_sim(payload, *, constellation_bits, sim_kwargs, sr=48000):
    signals, _ = framing.encode_file(
        payload,
        sample_rate=sr,
        constellation_bits=constellation_bits,
        rs_k=204,
        side_minutes=10.0,
        compress=False,
    )
    decoded_sides = []
    for sig in signals:
        sim = cassette_sim.simulate_cassette(sig, sr, **sim_kwargs)
        decoded_sides.append(framing.decode_side(sim, sample_rate=sr))
    return framing.decode_sides(decoded_sides)


@pytest.mark.parametrize("snr_db", [40, 35])
def test_qpsk_through_clean_tape(small_payload, snr_db):
    """QPSK with no flutter/wow, just bandlimit + hiss — should always survive."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=2,
        sim_kwargs=dict(snr_db=snr_db, wow_depth=0, flutter_depth=0,
                        hum_amp=0, n_dropouts=0),
    )
    assert result == small_payload


def test_qpsk_through_high_end_deck(small_payload):
    """QPSK through a high-end deck (±0.03% wow, ±0.05% flutter, low hum, occasional dropout)."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=2,
        sim_kwargs=dict(snr_db=40, wow_depth=0.0003, flutter_depth=0.0005,
                        hum_amp=0.002, n_dropouts=2),
    )
    assert result == small_payload


def test_qpsk_through_good_deck(small_payload):
    """QPSK through a typical good deck (±0.05% wow, ±0.08% flutter)."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=2,
        sim_kwargs=dict(snr_db=35, wow_depth=0.0005, flutter_depth=0.0008,
                        hum_amp=0.003, n_dropouts=4),
    )
    assert result == small_payload


# 16-QAM through cassette only works because chirp-anchored resampling removes
# wow before demod. If that pipeline regresses, these will catch it.

def test_qam16_through_clean_tape(small_payload):
    """16-QAM with no wow — establishes a baseline."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=4,
        sim_kwargs=dict(snr_db=40, wow_depth=0, flutter_depth=0,
                        hum_amp=0, n_dropouts=0),
    )
    assert result == small_payload


def test_qam16_through_wow_only_high_end(small_payload):
    """16-QAM through high-end-deck wow alone — works thanks to chirp resampling."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=4,
        sim_kwargs=dict(snr_db=45, wow_depth=0.0003, flutter_depth=0,
                        hum_amp=0, n_dropouts=0),
    )
    assert result == small_payload


def test_qam16_through_flutter_only_high_end(small_payload):
    """16-QAM through high-end-deck flutter alone."""
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=4,
        sim_kwargs=dict(snr_db=45, wow_depth=0, flutter_depth=0.0005,
                        hum_amp=0, n_dropouts=0),
    )
    assert result == small_payload


# Combined wow + flutter at "good deck" specs still overwhelms 16-QAM; the
# documented recommendation is --robust (QPSK) for real tape. This is an
# expected gap, not a regression.
@pytest.mark.xfail(reason="combined wow+flutter exceeds resampling budget; use --robust on real tape")
def test_qam16_through_good_deck(small_payload):
    result = _roundtrip_through_sim(
        small_payload,
        constellation_bits=4,
        sim_kwargs=dict(snr_db=38, wow_depth=0.0005, flutter_depth=0.0008,
                        hum_amp=0.003, n_dropouts=3),
    )
    assert result == small_payload

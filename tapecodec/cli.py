"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tapecodec import calibration, framing, io_wav, modulation, sync


def cmd_encode(args: argparse.Namespace) -> None:
    data = Path(args.input).read_bytes()
    print(f"input: {len(data):,} bytes", file=sys.stderr)

    constellation_bits = 2 if args.robust else 4

    signals, headers = framing.encode_file(
        data,
        sample_rate=args.sample_rate,
        constellation_bits=constellation_bits,
        rs_k=args.rs_k,
        side_minutes=args.side_minutes,
        compress=not args.no_compress,
    )
    print(f"{len(signals)} channel-side(s); "
          f"compressed: {headers[0].compressed_size * len(signals):,} bytes",
          file=sys.stderr)

    # Pair channel-sides into stereo WAVs (one physical tape side per WAV).
    prefix = Path(args.output_prefix)
    if args.mono:
        wav_paths = []
        for i, sig in enumerate(signals, start=1):
            p = prefix.with_name(f"{prefix.name}_side{i:02d}.wav")
            io_wav.write_wav(p, sig, args.sample_rate)
            wav_paths.append(str(p))
    else:
        wav_paths = []
        for phys_idx, pair_start in enumerate(range(0, len(signals), 2), start=1):
            left = signals[pair_start]
            right = signals[pair_start + 1] if pair_start + 1 < len(signals) else np.zeros_like(left)
            stereo = io_wav.make_stereo(left, right)
            p = prefix.with_name(f"{prefix.name}_side{phys_idx:02d}.wav")
            io_wav.write_wav(p, stereo, args.sample_rate)
            wav_paths.append(str(p))

    manifest = {
        "original_size": headers[0].original_size,
        "sha256": headers[0].sha256_full.hex(),
        "total_channel_sides": len(signals),
        "stereo": not args.mono,
        "sample_rate": args.sample_rate,
        "constellation_bits": constellation_bits,
        "rs_k": args.rs_k,
        "compressed": not args.no_compress,
        "wavs": wav_paths,
    }
    manifest_path = prefix.with_name(prefix.name + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(wav_paths)} WAV file(s) and manifest: {manifest_path}", file=sys.stderr)

    for p, h in zip(wav_paths, headers):
        duration_s = sum(len(s) for s in signals[:1]) / args.sample_rate
        print(f"  {p}  side {h.side_index}/{h.total_sides}  "
              f"~{duration_s:.1f}s  payload={h.compressed_size:,}B", file=sys.stderr)


def cmd_decode(args: argparse.Namespace) -> None:
    decoded_all = []
    for wav_path in args.wavs:
        sig, sr = io_wav.read_wav(wav_path)
        print(f"  {wav_path}: {len(sig)/sr:.1f}s @ {sr} Hz, "
              f"{'stereo' if sig.ndim==2 else 'mono'}", file=sys.stderr)
        channels = [sig] if sig.ndim == 1 else [sig[:, 0], sig[:, 1]]
        for ch_idx, channel in enumerate(channels):
            # Skip silent channels (used for odd-count stereo padding).
            if np.max(np.abs(channel)) < 0.001:
                continue
            try:
                d = framing.decode_side(channel, sample_rate=sr)
                print(f"    channel {ch_idx}: side {d.header.side_index}/{d.header.total_sides}  "
                      f"errors_corrected={d.bit_errors_corrected}",
                      file=sys.stderr)
                decoded_all.append(d)
            except Exception as e:
                print(f"    channel {ch_idx}: DECODE FAILED — {e}", file=sys.stderr)

    if not decoded_all:
        print("no sides decoded", file=sys.stderr)
        sys.exit(1)

    plain = framing.decode_sides(decoded_all)
    Path(args.output).write_bytes(plain)
    print(f"wrote {len(plain):,} bytes to {args.output}", file=sys.stderr)


def cmd_inspect(args: argparse.Namespace) -> None:
    sig, sr = io_wav.read_wav(args.wav)
    print(f"file: {args.wav}")
    print(f"  duration: {len(sig)/sr:.2f}s @ {sr} Hz")
    print(f"  channels: {1 if sig.ndim==1 else sig.shape[1]}")
    channels = [sig] if sig.ndim == 1 else [sig[:, 0], sig[:, 1]]
    for i, ch in enumerate(channels):
        peak = np.max(np.abs(ch))
        rms = np.sqrt(np.mean(ch.astype(np.float64) ** 2))
        print(f"  channel {i}: peak={20*np.log10(max(peak,1e-9)):.1f} dBFS, "
              f"rms={20*np.log10(max(rms,1e-9)):.1f} dBFS")
        chirp_at = sync.find_chirp(ch, sr)
        if chirp_at < 0:
            print(f"    sync chirp: NOT FOUND")
            continue
        print(f"    sync chirp: data starts at sample {chirp_at} ({chirp_at/sr:.2f}s)")
        try:
            d = framing.decode_side(ch, sample_rate=sr)
            h = d.header
            print(f"    header: side {h.side_index}/{h.total_sides}  "
                  f"constellation={h.payload_constellation_bits}b/sym  "
                  f"rs_k={h.rs_k_payload}  compressed={h.compressed}")
            print(f"    payload: {h.compressed_size:,}B  errors_corrected={d.bit_errors_corrected}")
            print(f"    sha256: {h.sha256_full.hex()}")
        except Exception as e:
            print(f"    header decode FAILED: {e}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    calibration.write_calibration(args.output, sample_rate=args.sample_rate)
    print(f"wrote calibration tone to {args.output}", file=sys.stderr)
    print("  15s @ 1 kHz -3 dBFS (set deck level to 0 VU here)", file=sys.stderr)
    print("  15s log sweep 100 Hz → 12 kHz (check frequency response)", file=sys.stderr)


def cmd_play(args: argparse.Namespace) -> None:
    from tapecodec import io_live
    io_live.play_wav(args.wav, device=args.device)


def cmd_record(args: argparse.Namespace) -> None:
    from tapecodec import io_live
    io_live.record_to_wav(
        args.output,
        seconds=args.duration * 60,
        sample_rate=args.sample_rate,
        channels=2,
        device=args.device,
    )
    print(f"recorded {args.duration} min to {args.output}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tapecodec",
                                description="Encode/decode files as OFDM audio for cassette tape.")
    sub = p.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("encode", help="encode a file to one or more WAV files (one per tape side)")
    p_enc.add_argument("input")
    p_enc.add_argument("output_prefix",
                       help="prefix; outputs <prefix>_side01.wav, ..., <prefix>.manifest.json")
    p_enc.add_argument("--robust", action="store_true",
                       help="use QPSK instead of 16-QAM (half density, more noise-tolerant)")
    p_enc.add_argument("--side-minutes", type=float, default=45.0,
                       help="usable minutes per physical tape side (default 45 for C-90)")
    p_enc.add_argument("--no-compress", action="store_true",
                       help="skip zstd compression (use for pre-compressed input)")
    p_enc.add_argument("--sample-rate", type=int, default=48000)
    p_enc.add_argument("--rs-k", type=int, default=204,
                       help="RS data bytes per 255-byte codeword (lower=more FEC, default 204)")
    p_enc.add_argument("--mono", action="store_true",
                       help="one OFDM stream per WAV (halves density vs default stereo)")
    p_enc.set_defaults(func=cmd_encode)

    p_dec = sub.add_parser("decode", help="decode WAV(s) back to the original file")
    p_dec.add_argument("output")
    p_dec.add_argument("wavs", nargs="+", help="one WAV per tape side; any order")
    p_dec.set_defaults(func=cmd_decode)

    p_ins = sub.add_parser("inspect", help="show diagnostics for a WAV")
    p_ins.add_argument("wav")
    p_ins.set_defaults(func=cmd_inspect)

    p_cal = sub.add_parser("calibrate", help="generate a level-setting tone WAV")
    p_cal.add_argument("output")
    p_cal.add_argument("--sample-rate", type=int, default=48000)
    p_cal.set_defaults(func=cmd_calibrate)

    p_play = sub.add_parser("play", help="play a WAV through the soundcard")
    p_play.add_argument("wav")
    p_play.add_argument("--device", default=None)
    p_play.set_defaults(func=cmd_play)

    p_rec = sub.add_parser("record", help="record from the soundcard to a WAV")
    p_rec.add_argument("output")
    p_rec.add_argument("--duration", type=float, required=True, help="minutes")
    p_rec.add_argument("--sample-rate", type=int, default=48000)
    p_rec.add_argument("--device", default=None)
    p_rec.set_defaults(func=cmd_record)

    p_lb = sub.add_parser("loopback",
                          help="self-test: play encoded audio out and record it back in")
    p_lb.add_argument("--size", type=int, default=4096,
                      help="test payload bytes (default 4096)")
    p_lb.add_argument("--robust", action="store_true",
                      help="test in QPSK mode (otherwise 16-QAM)")
    p_lb.add_argument("--sample-rate", type=int, default=48000)
    p_lb.add_argument("--in-device", default=None,
                      help="sounddevice input device name or index")
    p_lb.add_argument("--out-device", default=None,
                      help="sounddevice output device name or index")
    p_lb.add_argument("--save-capture", default=None,
                      help="save the recorded audio to this WAV file for inspection")
    p_lb.set_defaults(func=cmd_loopback)

    p_arc = sub.add_parser("archive",
                           help="preserve original cassette audio (24-bit 96 kHz FLAC)")
    p_arc.add_argument("output", help="basename; writes <output>.flac and <output>.metadata.json")
    p_arc.add_argument("--side-a", type=float, required=True,
                       help="duration of side A in minutes")
    p_arc.add_argument("--side-b", type=float, default=None,
                       help="duration of side B in minutes (omit for one-side only)")
    p_arc.add_argument("--sample-rate", type=int, default=96000,
                       help="default 96000; use 48000 if your soundcard can't do 96 kHz")
    p_arc.add_argument("--bit-depth", type=int, default=24, choices=[16, 24])
    p_arc.add_argument("--device", default=None)
    p_arc.add_argument("--title", default=None)
    p_arc.add_argument("--note", default=None,
                       help="free-text note (e.g. tape brand, deck model, source)")
    p_arc.set_defaults(func=cmd_archive)

    p_web = sub.add_parser("web", help="launch the browser-based control UI")
    p_web.add_argument("--host", default="127.0.0.1",
                       help="bind address (default 127.0.0.1; use 0.0.0.0 for LAN)")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.set_defaults(func=cmd_web)

    return p


def cmd_web(args: argparse.Namespace) -> None:
    from tapecodec import web
    print(f"tapecodec web UI on http://{args.host}:{args.port}", file=sys.stderr)
    web.serve(host=args.host, port=args.port)


def cmd_loopback(args: argparse.Namespace) -> None:
    """End-to-end self-test: encode → playrec line-out↔line-in → decode → verify."""
    import hashlib
    import os
    import tempfile
    from tapecodec import io_live

    payload = os.urandom(args.size)
    sha = hashlib.sha256(payload).hexdigest()
    print(f"test payload: {args.size:,} bytes, sha={sha[:16]}...", file=sys.stderr)

    constellation_bits = 2 if args.robust else 4
    signals, _ = framing.encode_file(
        payload,
        sample_rate=args.sample_rate,
        constellation_bits=constellation_bits,
        rs_k=204,
        side_minutes=999.0,
        compress=False,
    )
    if len(signals) != 1:
        print("loopback test data must fit in one side; reduce --size", file=sys.stderr)
        sys.exit(1)

    print(f"encoded → {len(signals[0])/args.sample_rate:.1f}s of audio "
          f"({'QPSK' if args.robust else '16-QAM'})", file=sys.stderr)
    print("connect line-out to line-in. starting playback+capture...", file=sys.stderr)

    stereo = io_wav.make_stereo(signals[0], np.zeros_like(signals[0]))
    recorded = io_live.play_and_record(
        stereo, sample_rate=args.sample_rate,
        in_device=args.in_device, out_device=args.out_device,
    )

    # Diagnostics on what came back.
    peak = float(np.max(np.abs(recorded)))
    print(f"recorded peak: {20*np.log10(max(peak,1e-9)):.1f} dBFS", file=sys.stderr)
    if peak < 0.01:
        print("ERROR: nothing audible on input — check cable and input source selection",
              file=sys.stderr)
        sys.exit(2)
    if peak > 0.99:
        print("WARNING: input is clipping; lower output level", file=sys.stderr)

    if args.save_capture:
        io_wav.write_wav(args.save_capture, recorded, args.sample_rate)
        print(f"saved capture to {args.save_capture}", file=sys.stderr)

    # Decode whichever channel has signal.
    channels = [recorded] if recorded.ndim == 1 else [recorded[:, 0], recorded[:, 1]]
    decoded = None
    for i, ch in enumerate(channels):
        if np.max(np.abs(ch)) < 0.01:
            continue
        try:
            d = framing.decode_side(ch, sample_rate=args.sample_rate)
            print(f"channel {i}: decoded, errors_corrected={d.bit_errors_corrected}",
                  file=sys.stderr)
            decoded = d
            break
        except Exception as e:
            print(f"channel {i}: decode failed — {e}", file=sys.stderr)

    if decoded is None:
        print("LOOPBACK FAILED — no channel decoded", file=sys.stderr)
        sys.exit(3)

    try:
        recovered = framing.decode_sides([decoded])
    except ValueError as e:
        print(f"LOOPBACK FAILED — {e}", file=sys.stderr)
        sys.exit(4)

    if recovered == payload:
        print(f"LOOPBACK OK — {args.size:,} bytes recovered byte-identical", file=sys.stderr)
    else:
        print("LOOPBACK FAILED — recovered data differs from original", file=sys.stderr)
        sys.exit(5)


def cmd_archive(args: argparse.Namespace) -> None:
    from tapecodec import archive
    meta = {}
    if args.title:
        meta["title"] = args.title
    if args.note:
        meta["note"] = args.note
    archive.record_archive(
        args.output,
        side_a=args.side_a,
        side_b=args.side_b,
        sample_rate=args.sample_rate,
        bit_depth=args.bit_depth,
        device=args.device,
        metadata=meta,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

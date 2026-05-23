# tapecodec

Store arbitrary files on cassette tape, and archive original cassette audio for preservation.

Two distinct modes:

- **data mode** (`encode` / `decode`): turn any file into an OFDM audio signal and decode it back. With Reed-Solomon FEC + byte interleaving, survives realistic cassette noise, wow, flutter, and dropouts. ~7 MB per C-90 in stereo QPSK on a good deck.
- **archive mode** (`archive`): high-quality preservation capture of music/voice tapes. 24-bit / 96 kHz FLAC, stereo, with a metadata sidecar (date, deck, source notes). For preserving historical recordings without alteration.

## Install

```
cd tapecodec
python3 -m venv .venv
.venv/bin/pip install -e .
# For ~30× faster Reed-Solomon, also build the C extension:
.venv/bin/pip install cython setuptools
(cd /tmp && pip download --no-deps --no-binary=:all: reedsolo -d rs && \
   tar xzf rs/reedsolo-*.tar.gz && cd reedsolo-* && \
   /path/to/.venv/bin/python setup.py --cythonize build_ext --inplace && \
   cp creedsolo*.so /path/to/.venv/lib/python*/site-packages/)
```

System packages needed: `libfftw3`, `portaudio`, `libsndfile`. On Arch: `pacman -S fftw portaudio libsndfile`.

## Quick start — data mode

```sh
# Encode a file. Default is stereo 16-QAM (high-density). --robust is QPSK (recommended for tape).
tapecodec encode myfile.tar.zst out --robust
# Plays back out_side01.wav, out_side02.wav, ... and out.manifest.json

# Record from your tape deck (any decent audio interface, line-in)
tapecodec record captured.wav --duration 45  # minutes

# Decode the captured WAVs (any order — manifest stitches by side index)
tapecodec decode recovered.bin captured.wav [more_sides.wav ...]

# Inspect a WAV (diagnostics)
tapecodec inspect captured.wav

# Generate a calibration tone to set deck levels
tapecodec calibrate calib.wav
```

## Quick start — archival mode

```sh
# Capture an entire cassette (sides A and B) to 24-bit/96k FLAC + metadata
tapecodec archive my_old_tape --side-a 30 --side-b 30 \
    --title "Grandma's recital 1972" --note "Tape: TDK SA-X 90 / Deck: Nakamichi CR-7A / Dolby B"
```

It will prompt before each side so you can press Play on the deck at the right time.

## Deck settings

### Data mode (encode/decode) — critical

You're using the deck as a digital channel, so the goal is **flat, linear, undecoded reproduction**.

| Control          | Setting                                                              |
|------------------|----------------------------------------------------------------------|
| Dolby NR         | **OFF** (B/C/S — all off) on both record and play                    |
| MPX filter       | OFF if available                                                     |
| HX Pro           | OFF if available                                                     |
| Bias / EQ        | Match the tape type (Type I = Normal, Type II = CrO₂, Type IV = Metal). If your deck has auto-calibration, run it on a blank section. |
| Record level     | Use `tapecodec calibrate` → record the 1 kHz tone at **0 VU** (or ~-6 dBFS peak going in). Then play it back through the deck while inspecting; you want no clipping, both channels balanced within 1 dB. |
| Source/Tape switch | Set to **TAPE** while recording (monitor what the heads are reading, not the input) |
| Tape type        | Type II (chrome/cobalt) is best — wider HF response, lower noise. Type IV (metal) also great. Type I works but cuts top end. |
| Auto reverse     | Disable — switching mid-payload corrupts the stream                  |

**Why Dolby off:** Dolby NR is a level-dependent compander tuned for music spectra. Our OFDM signal has flat noise-like spectrum across the whole band, which confuses the Dolby decoder and adds nonlinear distortion that wrecks 16-QAM.

**Why no auto-reverse:** the moment of reversal injects a click and a silence gap that loses sync and several seconds of payload.

### Archive mode (preserving original cassette audio)

Here the goal is **bit-perfect reproduction of what's actually on the tape**, with the same NR setting that was used during recording.

| Control          | Setting                                                              |
|------------------|----------------------------------------------------------------------|
| Dolby NR         | **Match the original recording.** If the tape was made with Dolby B, play back with Dolby B. If unknown but it sounds dull on flat playback, try Dolby B; if it sounds harsh, no NR. |
| MPX filter       | OFF (only useful for FM broadcast off-air recordings)                |
| Bias/EQ          | Match tape type as labeled on the cassette shell                     |
| Playback level   | Set so loudest passages peak around **-6 dBFS** in the capture (leave headroom — no clipping ever). Use the FLAC's 24-bit depth for dynamic range. |
| Azimuth          | If your deck has manual azimuth adjustment, peak it on a high-frequency passage; misaligned azimuth permanently loses HF content. |
| Cleanliness      | Clean the heads + capstan + pinch roller with isopropyl alcohol before each session — old tapes shed oxide and a dirty head wrecks HF response. |

If you have a Dolby **expander** (separate unit) the same rule applies: enable it on playback only if the tape was encoded with the matching Dolby type. Save the FLAC with NR applied — modern Dolby-decoding plugins are rare, so doing it once at capture time with a real hardware decoder is the high-quality path.

## Capacity (per C-90 tape, stereo, both sides)

| Mode                | Per side | Per C-90 | Notes                                        |
|---------------------|----------|----------|----------------------------------------------|
| `--robust` (QPSK)   | ~3.5 MB  | ~7 MB    | Recommended for real cassettes               |
| Default (16-QAM)    | ~7 MB    | ~14 MB   | Needs a very clean signal path; sensitive to wow |

zstd compression is applied by default (`--no-compress` to skip), so text, code, and uncompressed binaries effectively get 2–5× more.

## How it works (one paragraph)

The data is zstd-compressed, Reed-Solomon encoded RS(255,204) → 20% parity, byte-interleaved across all RS blocks (so a tape dropout becomes scattered single-byte errors per block), mapped to QPSK or 16-QAM symbols, modulated as OFDM (~360 active subcarriers from 800 Hz to 9 kHz, 23 Hz spacing, 2048-point FFT with 512-sample cyclic prefix) at ~19 OFDM symbols/sec. A 200 ms 500→10 kHz linear chirp at the start of each side anchors timing via matched filtering. A short resync chirp every 1 second re-anchors timing through tape wow. Stereo encodes two independent OFDM streams (L and R) for 2× density. Each tape side carries a self-contained header (RS-protected) describing its position in a multi-side file plus a SHA-256 of the original file for verification.

## Roadmap / not implemented

- Automatic block markers via long silences so the deck's tape-search / APSS / AMS can fast-forward to specific blocks
- Adaptive constellation per subcarrier (use 16-QAM on clean bins, QPSK on noisy ones)
- Auto-resampling based on initial+final chirp timing to compensate for tape speed offset

## Troubleshooting

- **decode says "no sync chirp found"** — your capture might be too quiet (peak well under -12 dBFS) or way too loud (clipping). Re-record with calibrated levels.
- **decode fails with "sha256 mismatch"** but lots of errors corrected — too much damage for the FEC. Use `--robust`, or play back with cleaner deck settings (Dolby off, head cleaned, no auto-reverse).
- **only one side decodes** — check `tapecodec inspect each.wav` to see which channels have signal vs noise. A silent channel means the deck didn't record/play that channel.

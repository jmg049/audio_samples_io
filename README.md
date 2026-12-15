<div align="center">

# audio_samples_io

## Fast and simple audio reading and writing in Rust

<img src="logo.png" title="AudioSamples Logo -- Ferrous' Mustachioed Cousin From East Berlin, Eisenhaltig" width="200"/>

[![Crates.io][crate-img]][crate] [![Docs.rs][docs-img]][docs] [![License: MIT][license-img]][license] [![DOI][doi-img]][doi]
</div>

Rust crate providing audio file I/O utilities and helpers.

`audio_samples_io` is the I/O layer of the AudioSamples ecosystem. It builds on top of the representations provided by `audio_samples` to provide reading, writing, and streaming for WAV, FLAC, AIFF, Ogg Opus, Ogg Vorbis, MP3 and AAC files.

## The AudioSamples Ecosystem


```text
audio_samples
├── core types, signal generation, DSP, analysis
├── audio_samples_io
│   └── file I/O: read and write WAV, FLAC, AIFF, Opus, Vorbis, MP3 and AAC
├── audio_samples_python
│   └── python bindings via PyO3
├── audio_samples_streaming
│   └── streaming pipeline, device I/O, rodio, async
└── audio_samples_ml
    └── STT and TTS integrations
```

| Crate | What it provides | Start here if... |
|---|---|---|
| [`audio_samples`](https://crates.io/crates/audio_samples) | `AudioSamples<T>`, core types, signal generation, DSP, analysis | You need in-memory audio representations or signal processing primitives |
| [`audio_samples_io`](https://crates.io/crates/audio_samples_io) | Read and write WAV, FLAC, AIFF, Opus, Vorbis, MP3 and AAC files | You need to load or save audio files with minimal setup |
| [`audio_samples_python`](https://crates.io/crates/audio_samples_python) | Python bindings via PyO3 and NumPy interop | You want to use the library from Python or integrate with Python workflows |
| [`audio_samples_streaming`](https://crates.io/crates/audio_samples_streaming) | Chunk-based streaming, real-time device I/O, async pipelines | You need real-time audio processing or streaming pipelines |
| [`audio_samples_ml`](https://crates.io/crates/audio_samples_ml) | Speech-to-text (STT) and text-to-speech (TTS) integrations | You want to integrate transcription or synthesis into your audio pipeline |

## Formats

Every format is read and written through the same functions. Reading finds the format from the file's first bytes, falling back to the extension; writing takes it from the extension or from `WriteOptions::format`.

| Format | Extensions | Read | Write | Feature |
|---|---|---|---|---|
| WAV (RIFF, RF64, BW64) | `.wav` | 8- to 32-bit PCM, 32- and 64-bit float, A-law, mu-law, IMA and Microsoft ADPCM; tags and cue points | 8- to 32-bit PCM, 32- and 64-bit float; tags and cue points | always |
| FLAC | `.flac` | 1 to 32 bits, up to 8 channels, seeking | 16 or 24 bits, levels 0 to 8, MD5 | always |
| AIFF, AIFF-C | `.aiff`, `.aif`, `.aifc` | Big- and little-endian PCM, 32- and 64-bit float | PCM and float | always |
| Ogg Opus | `.opus`, `.ogg` | Any channel count, at the rate it was written at | Mono or stereo at 8, 12, 16, 24 or 48 kHz, any bit rate | `opus` (default) |
| Ogg Vorbis | `.ogg`, `.oga` | Any rate and channel count, gapless, chained streams, sample-exact seeking | Any rate, 1 to 255 channels, quality or bit rate; `WriteOptions::codec(Codec::Vorbis)` | `vorbis` (default) |
| MP3 | `.mp3`, `.mp2`, `.mp1` | MPEG-1, 2 and 2.5, Layers I, II and III, free format; gapless; length from the Xing, Info or VBRI header; sample-exact seeks; ID3 and APE tags skipped | Layer III, mono or stereo at the nine MPEG rates, constant, average or variable bit rate, with an Info frame and LAME tag for gapless reads | `mp3` (default) |
| AAC in MP4, ADTS | `.m4a`, `.mp4`, `.aac` | AAC-LC up to 93 channels, HE-AAC and HE-AAC v2 with the `he-aac` feature; gapless from MP4; fragmented MP4; the sound of video files; sample-exact seeks | AAC-LC, 1 to 6 or 8 channels at the AAC rates up to 96 kHz, constant bit rate or quality; MP4 records the delay for gapless reads | `aac` (default) |

Opus is coded through the pure-Rust [`ruopus`](https://crates.io/crates/ruopus) codec. Writing Opus takes audio at 8, 12, 16, 24 or 48 kHz, coded at that rate; audio at any other rate, such as 44.1 kHz, is an error, not resampled. Reading gives back the rate the file was written at, with exactly the frames written; `ReadOptions::opus_rate` picks another decode rate.

Vorbis is coded through the pure-Rust [`ruvorbis`](https://crates.io/crates/ruvorbis) codec, with this crate's own Ogg layer. Reads are gapless (the encoder's lead-in and padding are removed using the granule positions, so a file written from `n` frames reads back as `n` frames), channels come out in WAVE order, and chained files read as one stream when every link has the same rate and channel count. Reading picks Opus or Vorbis from the file's contents, whatever the extension; writing `.ogg` gives Opus unless `WriteOptions::codec(Codec::Vorbis)` asks for Vorbis.

MP3 is coded through the pure-Rust [`rump3`](https://crates.io/crates/rump3) codec. Reads are gapless: the encoder delay and padding a LAME, ffmpeg or `rump3` file records are removed, so a read gives exactly the samples that were encoded, as ffmpeg and soundfile do (`ReadOptions::gapless(false)` keeps them). Large files decode on several threads, with the same samples as on one. Writing takes one or two channels at 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz; other audio is an error, not resampled or downmixed. `Bitrate::Constant` takes the nearest MPEG bit rate, `Bitrate::Average` is average bit rate and `Bitrate::Quality` is VBR on LAME's `-V` scale; `WriteOptions::complexity` sets the encoder's effort. ID3 tags are skipped, not yet read or written.

AAC is coded through the pure-Rust [`ruaac`](https://crates.io/crates/ruaac) codec, with this crate's own MP4 and ADTS layers. MP4 reads are gapless: the encoder delay and padding the file records are removed, so a file written from `n` frames reads back as `n` frames. An ADTS (`.aac`) file has nowhere to record them, so its reads include the encoder's delay of 1024 samples and its padding, as in other readers; write `.m4a` unless something needs a bare stream. HE-AAC and HE-AAC v2 files need the `he-aac` feature, and are an error that names it without; with it they read at their full rate and in stereo, also where the file does not say that it is one. The feature is in neither `default` nor `full`, because some patents on HE-AAC decoding appear to be in force in the United States into late 2027: see [`ruaac`'s README](https://github.com/jmg049/ruaac#patents) before you ship a product with it. Channels come out in WAVE order. Writing takes 1 to 6 or 8 channels at the AAC sample rates; other audio is an error, not resampled or downmixed. Tags are not read or written yet, nor is ALAC in MP4.

## Quick start

Install via:

```bash
cargo add audio_samples_io
```

```rust,no_run
use std::time::Duration;

use audio_samples::{AudioSamples, sample_rate, sine_wave};
use audio_samples_io::{Encoding, ReadOptions, WriteOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Write a tone, then read it back.
    let tone = sine_wave::<f32>(440.0, Duration::from_secs(10), sample_rate!(44100), 0.5)?;
    audio_samples_io::write("tone.wav", &tone)?;
    let back: AudioSamples<'static, f32> = audio_samples_io::read("tone.wav")?;

    // What a file holds, without decoding it.
    let info = audio_samples_io::info("tone.wav")?;
    println!("{info}");

    // Two seconds from the one-second mark, as librosa's offset and duration would give.
    let clip: AudioSamples<'static, f32> =
        audio_samples_io::read_with("tone.wav", &ReadOptions::new().frames(44_100..132_300))?;

    // A 16-bit FLAC file of the float audio.
    audio_samples_io::write_with("tone.flac", &back, &WriteOptions::new().encoding(Encoding::Pcm16))?;
    println!("{} frames in the clip", clip.samples_per_channel());
    Ok(())
}
```

| Task | Functions |
|---|---|
| Read a whole file, or part of it | `read`, `read_with` (`ReadOptions`), `read_from` (any `Read + Seek`) |
| Write a whole file | `write`, `write_with` (`WriteOptions`), `write_to` (any `Write`) |
| Inspect a file | `info`, `info_with` |
| Stream from a file or source | `open_stream`, `open_stream_with`, `open_stream_from` (an `AudioReader`) |
| Stream to a file or destination | `create_stream`, `create_stream_with`, `create_stream_to` (an `AudioWriter`) |

## Benchmarks

Checkout the [wav benchmark summary](./benches/wav_benchmark_summary.md) doc for a comparison against [Hound](https://crates.io/crates/hound) and [libsndfile](https://libsndfile.github.io/libsndfile/). Check out [flac benchmark summary](./benches/flac_benchmark_summary.md)

To run the benchmarks (Criterion) reading and writing.

```bash
cargo bench --bench wav_rw
cargo bench --bench flac_rw
```

Streamed reads of WAV, AIFF, FLAC and Ogg Opus, from a path and from memory, at several chunk sizes:

```bash
cargo bench --bench streamed_read
```

MP3 reads, streamed reads, seeks and writes against `rump3` called directly (`ASIO_MP3_BENCH_DIR` points it at a folder of MP3 files):

```bash
cargo bench --bench mp3_rw
```

AAC the same, against `ruaac` (`ASIO_AAC_BENCH_DIR` points it at a folder of M4A files):

```bash
cargo bench --bench aac_rw
```

I have included a small benchmark reported binary for collating benchmarks to a markdown file

```bash
cargo run --bin benchmark_reporter --features benchmark_reporting
```

## Output files

- `benchmark_report.md` — Markdown summary generated by the reporter binary
- `benchmark_results.csv` — Detailed CSV export of benchmark rows (times in μs)
- `benchmark_summary.csv` — Executive summary CSV

## License

MIT License

---

## Contributing

Contributions are welcome. Please open an issue or submit a pull request on
[GitHub](https://github.com/jmg049/audio_samples_io).

`cargo test --features full,he-aac` runs the tests. The NumPy tests need a Python with NumPy
inside the test binary, so `cargo test` lists them as ignored. Run them with
`./numpy_tests.sh` (Linux). It uses `.venv/bin/python`, or the Python named by `PYTHON`.
Make that environment with `uv venv && uv pip install numpy`.

## Citing

If you use AudioSamples in research, please cite:

```bibtex
@inproceedings{geraghty2026audio,
  author    = {Geraghty, Jack and Golpayegani, Fatemeh and Hines, Andrew},
  title     = {Audio Made Simple: A Modern Framework for Audio Processing},
  booktitle = {Proceedings of the ACM Multimedia Systems Conference 2026},
  series    = {MMSys '26},
  year      = {2026},
  pages     = {436--442},
  numpages  = {7},
  isbn      = {9798400724817},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {Hong Kong},
  url       = {https://doi.org/10.1145/3793853.3799811},
  doi       = {10.1145/3793853.3799811}
}
```

[crate]: https://crates.io/crates/audio_samples_io  
[crate-img]: https://img.shields.io/crates/v/audio_samples_io?style=for-the-badge&color=009E73&label=crates.io

[docs]: https://docs.rs/audio_samples_io  
[docs-img]: https://img.shields.io/badge/docs.rs-online-009E73?style=for-the-badge&labelColor=gray

[license-img]: https://img.shields.io/crates/l/audio_samples_io?style=for-the-badge&label=license&labelColor=gray  
[license]: https://github.com/jmg049/audio_samples_io/blob/main/LICENSE
[doi-img]: https://img.shields.io/badge/DOI-10.1145%2F3793853.3799811-009E73?style=for-the-badge&labelColor=gray
[doi]: https://doi.org/10.1145/3793853.3799811

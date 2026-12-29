# Changelog

All notable changes to this project will be documented in this file.

## 0.5.2

### Changed

- `wav::FormatCode` parses from a string with `FromStr` (`"pcm".parse::<FormatCode>()`) instead of `TryFrom<&str>`.

### Fixed

- On Windows, reading a file through the NumPy path (as `audio_samples_python` does) started past the file's first bytes for every format but WAV, so Ogg Opus, Ogg Vorbis, MP3, AAC and some FLAC and AIFF reads failed or decoded the wrong data. A positioned read moves the file position there; the file is now rewound before a format reads on from its position.

## 0.5.1

### Fixed

- Builds on musl targets (`*-linux-musl`). `pthread_t` is a pointer there, and the threaded readers and writers did not compile.

## 0.5.0

Requires audio_samples 4.0.

### Changed (breaking)

The 0.5 types: one description of a file (`AudioInfo`), container and codec as separate enums (`Format`, `Codec`), one error type with the same variants under every feature set, and one reader and one writer trait implemented by every streamed reader and writer.

| 0.4 | 0.5 |
|---|---|
| `info(path) -> BaseAudioInfo` | `info(path) -> AudioInfo` |
| `BaseAudioInfo::file_type` (`FileType`) | `AudioInfo::format` (`Format`) and `AudioInfo::codec` (`Codec`) |
| `BaseAudioInfo::channels: u16` | `AudioInfo::channels: NonZeroU32`, as in `audio_samples` |
| `BaseAudioInfo::total_samples` (all channels) | `AudioInfo::frames: Option<u64>` (per channel; `None` when the header leaves it out) |
| `BaseAudioInfo::duration` | `AudioInfo::duration() -> Option<Duration>` |
| `BaseAudioInfo::bits_per_sample: u16` | `AudioInfo::bits_per_sample: Option<u16>` (stored precision of PCM, float and lossless codecs) |
| `BaseAudioInfo::sample_type: SampleType` | `AudioInfo::sample_type: ValidatedSampleType` |
| `BaseAudioInfo::byte_rate`, `block_align`, `bytes_per_sample` | `AudioInfo::bitrate`; `WavDetails::block_align` in `AudioInfo::details` |
| `AudioFileMetadata::specific_info() -> impl AudioInfoMarker` | `AudioInfo::details: FormatDetails` (`Wav`, `Flac`, `Aiff`, `Opus`) |
| `AudioIOError::Io` | `Error::Io` |
| `AudioIOError::CorruptedData { description, details, position }` | `Error::Malformed(Box<Malformed>)`: `format`, `offset`, `what`, `source` |
| `AudioIOError::WavError(e)`, `FlacError(e)` | `Error::Malformed` or `Error::Unsupported`, with `e` as `source()` |
| `AudioIOError::UnsupportedFormat(String)` | `Error::Unsupported(Box<Unsupported>)` |
| `AudioIOError::MissingFeature(String)`, `missing_feature` | `Error::FeatureDisabled { format, feature }` |
| `AudioIOError::SeekError(String)`; a read buffer of the wrong channel count or rate (was `AudioSamples(Parameter)`) | `Error::InvalidInput(Box<str>)` |
| `AudioIOError::EndOfStream(String)` | `Error::Malformed` |
| `AudioIOError::AudioSamples(e)` | `Error::Core(Box<e>)` |
| `AudioStreamReader` and `AudioStreamRead` | `AudioReader`: `info()`, `position()`, `seek(frame)`, `read_into(buffer, frames)`, `remaining()` |
| `current_frame()`, `seek_to_frame(usize)`, `read_frames_into` | `position() -> u64`, `seek(u64)`, `read_into` |
| `total_frames()` of `usize::MAX` for an unknown length | `info().frames` of `None` |
| `AudioStreamWriter` and `AudioStreamWrite` | `AudioWriter`: `write(audio)`, `frames_written() -> u64`, `flush()`, `finish(self) -> W` |
| `finalize(&mut self)`, `is_finalized()` | `finish(self)`, which gives back the destination |
| `AudioFileMetadata`, `AudioInfoMarker`, `SpecificAudioInfo`, `AudioFileWrite`, `SupportsSampleTypes` | `info(path)` and `AudioReader::info` |
| `wav::ExtendedFormatInfo::try_new` was a `const fn` | an ordinary `fn` |

The error is 24 bytes (it was about 80), so the `Result` of every streamed read is smaller; the payloads of the rarer variants are boxed. Errors raised inside a format's reader or writer name that format (`Error::format()`).

The WAV and AIFF stream writers no longer print a warning in debug builds when dropped without being finalised. The FLAC stream writer still finishes the stream on drop.

`.ogg` and `.oga` paths are written as Ogg Opus. They were refused.

The 0.5 functions and options: one function per task, each with a `_with` form that takes options and, where it makes sense, a form for sources and destinations other than paths.

| 0.4 | 0.5 |
|---|---|
| `write_with(writer, &audio, FileType)` | `write_to(writer, &audio, &WriteOptions::new().format(Format::..))` (the name `write_with` now takes a path and options) |
| `write_with_writer_options(writer, &audio, FileType, opts)` | `write_to(writer, &audio, &opts.format(..))` |
| `write_with_options(path, &audio, opts)` | `write_with(path, &audio, &opts)` |
| `write_as::<U, _, _>(path, &audio, opts)` | `write_with(path, &audio, &opts.encoding(Encoding::..))` |
| `write_flac_file_as::<U, _, _>(path, &audio, opts, level, md5)` | `write_with(path, &audio, &opts.encoding(..).flac_level(n).flac_md5(md5))` |
| `write_with_metadata(path, &audio, &meta)`, `write_with_metadata_to` | `write_with` / `write_to` with `WriteOptions::wav_metadata(meta)` |
| `WriteOptions { write_buf_capacity: n }` | `WriteOptions::new().buffer_bytes(n)`; `WriteOptions` is a builder |
| `peek_native_type(path)` | `info(path)?.sample_type` |
| `open(path)` (a `Box<dyn AudioFile>`) | `read`, `info` or `open_stream` |
| `open_streamed`, `open_streamed_flac`, `open_streamed_opus`, `open_streamed_any` | `open_stream(path)` (any format, a `StreamedAudioReader`) |
| `open_streamed_opus_with_options(path, OpusReadOptions { sample_rate })` | `open_stream_with(path, &ReadOptions::new().opus_rate(hz))` |
| `open_streamed_reader`, `open_streamed_flac_reader`, `open_streamed_opus_reader(_with_options)` | `open_stream_from(reader, &ReadOptions)`, or the format's own `new` |
| `create_streamed::<_, T>(path, channels: u16, rate: u32)` | `create_stream::<_, T>(path, channels: NonZeroU32, rate: NonZeroU32)` |
| `create_streamed_with_options` | `create_stream_with(path, channels, rate, &opts)` |
| `create_streamed_with(writer, channels, rate, FileType)` | `create_stream_to(writer, channels, rate, &WriteOptions::new().format(..))` |
| `create_streamed_flac`, `create_streamed_aiff`, `create_streamed_opus` (and their `_writer` forms), `create_streamed_writer` | `create_stream` / `create_stream_to`, or the format's own writer type |
| `create_streamed_sink` | `wav::WavSink::new` |
| `opus::OpusReadOptions` | `ReadOptions::opus_rate` |
| features `wav`, `flac`, `aiff` | removed; the three formats are always built |
| `default = ["wav"]`, `full` with `colored` | `default = ["opus"]`; `full = ["opus", "flac-parallel"]` |

FLAC compression: `WriteOptions::flac_level` defaults to level 0, as `CompressionLevel::default()` and every 0.4 write did.

### Added

- Ogg Vorbis, read and written, through the `ruvorbis` codec and this crate's own Ogg layer (`ogg` module), behind the `vorbis` feature, which is in `default` and `full`. Reads are gapless (lengths exact from the granule positions of the first and last pages; `info` reads the last page instead of decoding), chained streams read as one when the links agree in rate and channels, other multiplexed streams are skipped, channels come out in WAVE order with a `ChannelLayout`, and seeks are sample-exact (granule bisection). Writing takes `WriteOptions::codec(Codec::Vorbis)` for `.ogg`; `Bitrate::Quality` maps 0 to 1 onto Vorbis quality -1 to 10, `Average` and `Constant` onto ruvorbis's bit rate control, and `WriteOptions::complexity` onto its effort setting; no `Seek` is needed. New items: `StreamedVorbisFile`, `StreamedVorbisWriter`, `write_vorbis`, `FormatDetails::Vorbis(VorbisDetails)`, and `Vorbis` variants of `StreamedAudioReader` and `StreamedAudioWriter`.
- Reading an Ogg file picks Opus or Vorbis from its first packets, so `read("x.ogg")` opens both; a file holding another codec (FLAC, Speex) is `Unsupported` naming it. Without the `opus` feature, `.ogg` writes Vorbis.
- `Format`, the container (`Wav`, `W64`, `Aiff`, `Caf`, `Au`, `Flac`, `Ogg`, `Mp3`, `Mp4`, `Adts`, `Matroska`, `WavPack`, `Sphere`, `Raw`), with `Format::detect` (from a file's first bytes), `from_extension`, `from_path`, `extension`, `name` and `FromStr` with a real error (`ParseFormatError`). `Codec` (`Pcm`, `Float`, `ALaw`, `MuLaw`, `ImaAdpcm`, `MsAdpcm`, `Flac`, `Opus`, `Vorbis`, `Mp3`, `Aac`, `Alac`, `WavPack`) with `name`, `is_lossless` and `FromStr`. Both are `#[non_exhaustive]`; formats named here that this build does not read give `Error::Unsupported` naming them.
- `AudioInfo`: format, codec, sample rate, channels, channel layout, frames, sample type, bits per sample, bit rate and per-format `FormatDetails` (`WavDetails`, `FlacDetails`, `AiffDetails`, `OpusDetails`). Returned by `info` and by every reader's `AudioReader::info`, which agree.
- `ChannelLayout`, a WAVE channel mask: the mask of a `WAVE_FORMAT_EXTENSIBLE` file, the default layouts the FLAC format and the WAVE specification define for 1 to 8 channels, and mono or stereo for AIFF and Opus.
- `AudioReader`, implemented by `StreamedWavFile`, `StreamedFlacFile`, `StreamedAiffFile`, `StreamedOpusFile` and `StreamedAudioReader`; `AudioWriter`, implemented by `StreamedWavWriter`, `WavSink`, `StreamedFlacWriter`, `StreamedAiffWriter`, `StreamedOpusWriter` and `StreamedAudioWriter`.
- `Error::malformed`, `unsupported`, `invalid_input` and `format`.
- `read_with`, `read_from`, `info_with`, `write_with` (path and options), `write_to`, `open_stream`, `open_stream_with`, `open_stream_from`, `create_stream`, `create_stream_with` and `create_stream_to`: every format through one set of functions.
- `ReadOptions`: `frames(range)` reads part of a file, giving the same samples as the same slice of a full read and decoding only what it needs (WAV reads the byte range directly; FLAC, AIFF and Opus seek, then decode); `format` reads a file as a named format whatever its bytes or name say; `opus_rate`.
- `WriteOptions`: `format`, `codec`, `encoding` (`Encoding::Pcm8` to `Float64`, converted block by block), `bitrate` (`Bitrate::Constant`, `Average` or `Quality`, one shape for every lossy codec; Opus maps quality 0 to 1 onto 16 to 160 kb/s per channel), `flac_level`, `flac_md5`, `wav_metadata` and `buffer_bytes`.
- `read_from` and `open_stream_from` find the format of any `Read + Seek` source from its first bytes.
- MP3 through the `rump3` codec, read and written, behind the new `mp3` feature (in `default` and `full`, as `opus` is: the default build reads and writes every format the crate has, and `rump3` has no dependencies). Reads: MPEG-1, 2 and 2.5, Layers I, II and III, free format; ID3v2 tags at the start and ID3v1, APEv2, Lyrics3 and appended ID3v2 tags at the end are skipped; garbage between frames is skipped. Gapless by default: the encoder delay and padding from the LAME tag (or VBRI header) are removed with the decoder's delay, so reads give exactly the samples encoded, as ffmpeg does; `ReadOptions::gapless(false)` keeps every decoded sample. `info` takes the length from the Xing, Info or VBRI header without decoding, and lists frame headers where there is none; a frame count the stream's bytes cannot hold is not believed. `mp3::StreamedMp3File` reads any `Read + Seek` source in blocks with sample-exact seeks (equal to a read from the start, bit for bit); frame ranges equal the same slice of a full read. Whole reads return the samples in the file's interleaved order, as WAV reads do, and files of 512 KiB or more decode on several threads (`set_thread_limit` applies), equal bit for bit to a decode on one thread. A damaged frame reads as silence; a stereo stream's mono frames are put on both channels; a stream that turns from mono to stereo is an error. Writes: Layer III, mono or stereo at the nine MPEG sample rates (others are `Error::Unsupported`, never resampled or downmixed), with an Info frame and LAME tag (frame count, seek table, delay and padding) so that this crate, ffmpeg and mpg123 read back exactly the frames written; `mp3::StreamedMp3Writer` writes to any `Write + Seek` and leaves the Info frame out when the destination cannot report its position. `Bitrate::Constant` takes the nearest MPEG bit rate, `Average` is ABR, `Quality(q)` is VBR quality `round(9 (1 - q))` on LAME's `-V` scale; the default is 128 kb/s constant (64 for mono, half below 32 kHz). `FormatDetails::Mp3` (`Mp3Details`: version, layer, mode, VBR, encoder delay, padding, encoder name, whether reads are gapless), `MpegVersion`, `Mp3ChannelMode`; `StreamedAudioReader::Mp3` and `StreamedAudioWriter::Mp3`. NumPy reads take MP3 files.
- AAC through the `ruaac` codec, read and written, behind the new `aac` feature (in `default` and `full`), in MP4 (`.m4a`, `.mp4`) and ADTS (`.aac`). Reads: AAC-LC with up to 93 channels in WAVE order, and HE-AAC and HE-AAC v2 with the new `he-aac` feature, which is in neither `default` nor `full` because some patents may be in force (without it such a file is an error that names the feature); fragmented MP4; the first AAC track of a video file; gapless from the edit list or `iTunSMPB`; sample-exact seeks; longer AAC-LC files on several threads. Writes: 1 to 6 or 8 channels at the AAC rates, at a constant bit rate or a quality; MP4 files record the encoder delay and exact length, so a read gives back the frames written, while an ADTS file cannot and reads back with the delay of 1024 samples and the padding. `StreamedAacFile`, `StreamedAacWriter`, `FormatDetails::Aac`.
- `ReadOptions::gapless` and `WriteOptions::complexity` (effort of lossy encoders that have the setting: MP3 and Vorbis).
- Ogg Opus (`.opus`) through the `ruopus` codec, behind the new `opus` feature. `read`, `write`, `info`, `open_stream`, `create_stream` and their other forms handle Opus. The new `opus` module has `OpusFile` (whole-file reads), `write_opus`, `StreamedOpusFile` (streamed reads with seeking) and `StreamedOpusWriter` (streamed writes to any `Write`, no `Seek` needed). `StreamedAudioReader` and `StreamedAudioWriter` have `Opus` variants. Opus files convert to the requested sample type. Writing takes mono or stereo audio at 8, 12, 16, 24 or 48 kHz, coded at that rate with no resampling (`opus::OPUS_INPUT_RATES`), through `write`, `write_opus`, `StreamedOpusWriter` and the `create_stream*` functions. Any other rate is an error that names the accepted rates and says to resample first. Reads use the rate in the file header when it is 8, 12, 16, 24 or 48 kHz, so a file written at 16 kHz reads back at 16 kHz with exactly the frames written. A header with any other rate (other encoders often record 44.1 kHz, or 0 for unknown) reads at 48 kHz, the rate Opus defines. `opus::OpusReadOptions` picks the decode rate instead, through `OpusFile::open_with_read_options` and `from_bytes_with_options`, `StreamedOpusFile::with_options` and `ReadOptions::opus_rate`. `info`, lengths, and the streamed reader's `sample_rate`, positions and seeks all use the decode rate; `OpusFile::sample_rate` and `StreamedOpusFile::sample_rate` report it, and `OpusFileInfo::input_sample_rate` gives the rate in the header. `StreamedOpusWriter::flush` flushes the writer; flushing does not change the file.
- AIFF: `StreamedAiffWriter` writes an AIFF file (AIFF-C for floats) a block of frames at a time and fills in the header on `finish`. `create_stream` and its other forms write AIFF through the new `StreamedAudioWriter::Aiff` variant. Its output is byte for byte the same as `write_aiff`.
- WAV: the streamed writers can write LIST/INFO tags and cue points. `StreamedWavWriter::set_metadata` takes a `WavMetadata` at any point before `finish`. `WavSink::with_metadata` takes one when the sink is made, and needs a known frame count. Both write the metadata after the audio and count it in the RIFF size, and their output is byte for byte the same as `write_to` with `WriteOptions::wav_metadata`. `WavMetadata` and `InfoMetadata` implement `PartialEq` and `Eq`.

- WAV: `StreamedWavFile` streams IMA and Microsoft ADPCM data, which it refused. It reads and decodes one block at a time and gives the same samples as a whole-file read, through `read_into`, `samples()`, `frames()` and `windows()`, with and without `Seek`. A seek into the middle of a block decodes that block from its start. A final block cut short is dropped, as in a whole-file read.

### Fixed
- Readers return errors instead of panicking, hanging or over-allocating on malformed, truncated and hostile files. A seeded fuzz test (`tests/hostile_input.rs`) feeds every reader entry point truncated, corrupted and extreme-valued files of every format and encoding, and fails on any panic, any allocation over 256 MiB and any case that runs longer than 20 seconds. What it found and what changed:
  - FLAC: the parallel whole-file decoder (files of 512 KiB and more, and `read_pyarray`) trusted the frame numbers in frame headers to divide the output between threads, so a file with forged numbers made it write outside its buffer. It now checks that each range starts after the one before and inside the output, and decodes in sequence otherwise.
  - FLAC: a frame with more or fewer channels than STREAMINFO, residual partitions that do not divide the block evenly, wasted bits as many as the sample's bits, or a sample size outside 1 to 32 bits are errors (`InvalidChannelCount`, `RicePartitionOverflow`, `ExcessiveWastedBits`, `InvalidBitsPerSample`). They panicked, or left the channels of a frame with different lengths.
  - FLAC: `read` and `FlacFile` allocated what STREAMINFO's sample count asked for before decoding, so a small file claiming billions of samples asked for terabytes. The buffer now starts at four samples per byte of frames and grows as the frames prove they hold more; `read_pyarray` does the same. The streamed reader sizes its buffers by the largest frame FLAC allows instead of STREAMINFO's maximum frame size, and reads metadata block bodies only as far as the file holds them.
  - FLAC: stereo decorrelation of damaged samples overflowed (a panic in debug builds); it wraps, as release builds did.
  - WAV: a `fmt ` chunk whose channels, sample size and rate overflow the block align or byte rate is rejected instead of panicking. `StreamedWavFile::seek_to_frame` to a frame past any possible file size is an error. A chunk size placeholder resolved through `ds64` no longer overflows.
  - AIFF: a `COMM` chunk whose frame size or byte rate do not fit `BaseAudioInfo`'s fields is rejected; `info` and `base_info` panicked on it.
  - Writers: WAV and AIFF writers return an error for audio with more than 65535 channels, a frame size or byte rate that the header cannot hold, or (AIFF, `build_wav_header`) more than 4 GiB of data. They wrote wrapped values into the header. `wav_data_len` and `wav_file_len` saturate instead of overflowing.
  - `flac::lpc::autocorrelation` with more lags than samples read outside the slice; lags at or past the length are 0. `quantize_lpc_coefficients` rejects a precision outside 1 to 15. `find_best_lpc_order` on no samples returns order 0 instead of panicking.
  - `read_pyarray` on a FLAC file cut short indexed past the decoded samples.
  - The header and chunk parsers read every field through checked splits instead of indexing: WAV `fmt `, `bext`, `cue `, `smpl`, `fact`, `LIST`/`INFO` and `ds64`, FLAC metadata blocks (`StreamInfo`, `SeekTable`, `VorbisComment`, `Picture`, `FlacMetadata::parse`), the WAV, AIFF and FLAC header walks, and format detection. Clippy's `indexing_slicing` lint is denied in these modules and functions. A cue or smpl chunk that declares more records than it holds is an error on 32-bit targets too, where the size computation could wrap. `FmtChunk::Extended` built by hand from fewer than 16 bytes reads as all zeros instead of panicking.
  - Streamed readers hold a source's read count to the buffer they passed. A `Read` implementation that claimed more bytes than it was given could make the WAV reader convert past its buffer.
  - FLAC: `flac::frame::encode_frame`, `encode_frame_from_channels` and `flac::subframe::encode_subframe` check their arguments and return an error for 0 or more than 8 channels, channels of different lengths, a block of 0 or more than 65535 samples, a sample size outside 4 to 24 bits or a sample outside it, an LPC order above 32, a coefficient precision outside 1 to 15 when LPC is tried, and a frame number of 2^36 or more. They panicked or wrote a corrupt frame. 32-bit samples are refused because their residuals can need 33 bits. `flac::rice::plan_residual_coding` takes the block size from the residuals it is given and uses one partition when no partition order in the range divides the block; it indexed past the residuals or planned a parameter of 0 for every partition.
- The crate builds with the `flac` feature alone; `error::bytes_at` was compiled only with `wav` or `aiff`.
- FLAC: files whose STREAMINFO gives a total length of 0 (unknown, as a FLAC written to a pipe may) read in full. `StreamedFlacFile` read nothing from them; it now reads to the end of the frames. Its `info().frames` is `None` until a read or seek reaches the end, as for a forward-only WAV of unknown size, and the real count from then on. Seeking works by decoding forward, and a seek past the end is an error that leaves the position at the end. `FlacFile`, `read` and `info` find the length from the last frame, so they report the right length and duration.
- FLAC: `FlacFile::total_samples` counted one channel only; it counts every channel, as `base_info` does, so `samples_per_channel` is right for multi-channel files.
- WAV: `WavFile::open` rejected files larger than 2 GiB.
- `read_pyarray` reads AIFF files. It returned "Unsupported file format".
- WAV and AIFF streamed readers lost part of a frame when the source returned fewer bytes than asked, as a `BufReader` does. A file could lose frames and have its channels swapped from there on. This affects `read_frames_into`, `samples()`, `frames()` and `windows()`, with and without `Seek`.
- WAV, AIFF and FLAC streamed readers open and read sources that return a few bytes at a time, and retry interrupted reads.
- After a failed read or seek, the streamed readers' position matches the next frame read. WAV and AIFF `read_frames_into` can be repeated without losing data.
- AIFF: `StreamedAiffFile::new_forward_only` could read the unused bytes before the samples as audio when the `SSND` offset is not zero.
- WAV: the streamed reader read A-law and mu-law bytes as 16-bit PCM, so the samples were wrong and only half of them were read. It decodes them as a whole-file read does.
- WAV: Microsoft ADPCM decoding could overflow on damaged data, which panics in a debug build. The adaptive step size is now capped, and the prediction is computed in 64 bits.
- WAV: `read`, `read_pyarray` and `read_pyarray_native` read A-law and mu-law samples as 16-bit PCM when the file has a chunk after its `data` chunk, so they returned wrong samples and read that chunk as audio. They now decode them. The NumPy fallback path also decodes A-law, mu-law and ADPCM data instead of copying the raw bytes.
- WAV: `info` and `parse_wav_header_streaming` report the decoded sample count for ADPCM files (it was 0) and read the longer `fmt ` chunk of Microsoft ADPCM files, which they rejected.

### Changed
- A read opens the file once. `read`, `info`, `open_stream` and the other functions that take a path read the file's first 4 KiB with one positioned read, find the format from those bytes, and parse the header from the same bytes; the format was found with a separate open and read before. A WAV `info` or `open_stream` call makes one open and one read where it made two or three opens.
- `read_pyarray` finds the format from the file's contents, falling back to the extension, as `read` does. It went by the extension alone, so a FLAC file named `.wav` failed.
- Cargo.toml declares `rust-version = "1.95"`, the lowest Rust that builds the crate. The dependencies `audio_samples` 4.0, `non-empty-slice` 0.6 and `non-empty-iter` 0.3 set it.
- The NumPy tests are ignored by plain `cargo test`, with a reason that names `./numpy_tests.sh`. That script runs them against a Python that has NumPy. When NumPy is missing, they now fail. Before, they passed without checking anything.
- `StreamedAudioWriter` is `#[non_exhaustive]`, as `StreamedAudioReader` is, so a `match` on it outside this crate needs a `_` arm. Later formats can then be added without breaking such code.
- `read_into` decodes into the buffer's own memory in every streamed reader (WAV, FLAC, AIFF and Opus), also when a read changes the buffer's length, such as the last short one. Repeated reads do not allocate, and a buffer shortened by a short read grows back without allocating. Memory is allocated only when the buffer grows past what it has held, or when its samples cannot be written in place (interleaved storage, or borrowed samples that would have to grow).
- Library code has no `unwrap`, `expect` or `unreachable!`. WAV, AIFF and RF64 header fields are read with a bounds check that returns `Error::Malformed` when the data ends early. A FLAC frame encoder given a channel count it was not built for returns `InvalidChannelCount`.
- Clippy denies `unwrap_used`, `expect_used`, `panic`, `unreachable`, `todo` and `unimplemented` (set in `.cargo/config.toml`). `clippy.toml` allows unwrap, expect and panic in unit tests, and each file under `tests/` allows them with a file-level attribute.

## 0.4.0

Requires audio_samples 3.0. `read_frames_into` and `read_into` reject a buffer
whose channel count or sample rate differs from the file's (see *Fixed*).

### Fixed
- `read_frames_into` (WAV, FLAC and AIFF, seekable and forward-only) and `read_into` accept a one-channel buffer made with `zeros_multi`, so the documented streaming pattern `zeros_multi(channels, block, sample_rate)` works for mono files; they returned an error. The buffer keeps its layout.
- `read_frames_into` and `read_into` return an error, and leave the buffer and the stream position unchanged, when the buffer's channel count or sample rate differs from the file's. A mono buffer used to receive a stereo file's samples as one long channel, a buffer with another channel count could be filled with mis-assigned samples, and the buffer kept its own sample rate. AIFF `read_into` no longer replaces the buffer's layout.
- FLAC: `write_flac` scaled I24 samples to 32 bits before encoding, so files decoded to wrong values or failed to decode.
- FLAC: float input truncated to 24 bits and now rounds, so decoded audio encodes back to the same integers. `u8` uses the crate's `u8` to 24-bit conversion.
- WAV: `create_streamed::<u8>` wrote 16-bit samples; it writes 8-bit samples.
- WAV: the header parser accepted RF64 without a `ds64` chunk.
- WAV: writing more than 4 GiB returns an error instead of a header with wrapped sizes.
- FLAC: decoding failed with a CRC error or returned wrong samples when a Rice quotient ended at the last bit of the 64-bit read buffer, because the buffer was shifted by 64 bits.
- WAV: `parse_wav_header_streaming` left the reader at the stream end (instead of the first audio byte) for files with a ragged or over-declared `data` chunk
- WAV: streaming writer wrote an 8-byte bits-per-sample value into the 2-byte fmt chunk field, corrupting every file produced by `StreamedWavWriter`/`create_streamed`
- WAV: tolerate real-world/streaming files — over-declared RIFF/`data` size fields (including the `0xFFFFFFFF` placeholder written by streaming encoders) are clamped to the bytes actually present, and a ragged `data` chunk decodes its whole frames instead of erroring
- Streaming: `AudioStreamReader` now exposes `num_channels()`, allowing `Box<dyn AudioStreamReader>` callers to allocate read buffers without a separate `info()` call (eliminating the probe → drop → reopen two-pass latency)

### Added
- `write_as` writes a WAV or FLAC file of another sample type block by block, without a copy of the signal.
- `write_flac_file_as` does the same for a FLAC file, and can leave out the MD5 signature.
- `set_thread_limit` and `thread_limit` set and read the limit on the threads of file transfers and decodes, alongside `AUDIO_SAMPLES_IO_THREADS`.

### Changed
- `DEFAULT_WRITE_BUF_CAPACITY` is 256 bytes, enough for a header. Samples go straight to the destination, or through a 64 KiB stack buffer when their memory is not the file's layout.
- FLAC: files carry the MD5 signature of the audio. `write_flac_without_md5` leaves it out.
- FLAC: levels use the conventional block sizes, LPC orders and partition ranges, and `qlp_precision` follows the block size, so levels 2 and 3 produce different frames. The encoder uses windowed LPC analysis, and output sizes are close to the reference encoder's at each level.
- FLAC: with `flac-parallel`, `write_flac` encodes whole frames in parallel instead of subframes.
- Writes to a path no longer truncate an existing file first; they overwrite it and cut it to length, which keeps its pages and avoids the flush btrfs does when a file truncated to zero is closed. Streamed writes shrink the existing file to one byte for the same reason.
- WAV saves of 8 MiB or more on tmpfs fill the file through a mapping from up to 8 threads, which is faster than one `write`. Pages are populated first, so a full filesystem returns the usual error.
- Whole-file FLAC reads use positioned reads through small windows instead of a mapping, which is faster and keeps far fewer pages resident beyond the output.
- Reads of 1.5 MiB or more that are in the page cache use up to 8 short-lived threads, since threads slow a read from the device, and FLAC files of 512 KiB or more decode on up to 8. Whole-file FLAC writes work out the MD5 on one extra thread. They follow the process's CPU affinity; `AUDIO_SAMPLES_IO_THREADS` sets the limit, and `1` keeps all work on the calling thread. Only one such transfer runs at a time.
- Rust `read()` of WAV reads into memory directly for every sample type instead of mapping the file.
- Integer to float conversion uses AVX2 where available, with the same values as `ConvertFrom`. 24-bit samples pack and unpack with SSSE3.
- FLAC: `StreamedFlacFile` decodes through a small sliding window, keeps an index of decoded frames and bisects by frame header on seek, so seeking no longer decodes from the start.
- WAV and FLAC streaming readers write directly into a caller's buffer without intermediate copies.

### Removed
- Dead `format_conversion` module (never compiled into the crate); transcoding is covered by `read()` + `write()`

### Changed
- Docs: FLAC streaming examples now compile — they import the `AudioStreamRead`/`AudioStreamReader` traits their method calls require

### Added
- `flac::write_flac_without_md5`, `StreamedWavWriter::new_u8`, `CompressionLevel::window_parts`.
- Dependency: `libc` on Linux.
- `benches/python_io_bench.py`: reads and writes against other Python libraries on Linux, macOS and Windows, warm and cold, with fsync and CPU time.
- `StreamedWavFile::new_forward_only`/`StreamedAiffFile::new_forward_only`/`StreamedFlacFile::new` (relaxed): decode wav/flac/aiff incrementally over a plain `Read` source (no `Seek` required) — for network transports and other non-seekable streams. `seek_to_frame`/`reset` (and the `AudioStreamReader`/`AudioStreamRead` trait impls) still require `Read + Seek`, but construction and `read_frames_into` no longer do. WAV and AIFF carry over any header bytes their scan buffered past the `data`/`SSND` chunk boundary as a `leftover` prefix rather than seeking back to discard them; FLAC's metadata-block parser already stops exactly at the frame boundary, so it needed no equivalent. All three verified over a `Read`-only (deliberately non-`Seek`) test wrapper, matching a `Read + Seek` decode exactly.
- `StreamedAiffFile` (`aiff` feature): incremental AIFF/AIFF-C reader mirroring `StreamedWavFile`/`StreamedFlacFile` — parses `COMM`/`SSND` at construction, reads frames on demand, supports `seek_to_frame`/`reset`, and works over any `Read + Seek` source (not just files)
- AIFF/AIFF-C support (`aiff` feature): read plain AIFF and the practical AIFF-C codecs (`sowt`, `fl32`, `fl64`); write AIFF for integer audio and AIFF-C for floats — verified against ffmpeg in both directions
- WAV: read RF64/BW64 files (the 64-bit RIFF variants used for >4 GiB broadcast audio) — all read paths resolve the `0xFFFFFFFF` size placeholders through the `ds64` chunk
- Format detection: `read()`, `info()`, `peek_native_type()`, `open()`, and the streamed-open functions now sniff the file's magic bytes (`FileType::from_magic_bytes`/`FileType::detect`) and fall back to the extension, so mismatched or missing extensions no longer break reads
- FLAC: streaming writer (`create_streamed_flac`/`create_streamed_flac_writer`) for incremental, low-memory encoding, plus a format-agnostic `StreamedAudioWriter` so `create_streamed` selects WAV or FLAC by file extension (`create_streamed_with` for an explicit format)
- WAV: decode mu-law/a-law (G.711) and Microsoft/IMA ADPCM to 16-bit linear PCM; reader also accepts 18-byte PCM `fmt ` headers
- WAV: write LIST/INFO tags and cue markers via `WavMetadata` and `write_with_metadata`/`write_with_metadata_to`
- WAV: `WavSink` — a non-seekable streaming writer (`create_streamed_sink`) for stdout, pipes, and sockets that needs only `Write`, not `Seek`
- WAV: precompute headers and final file size without the sample data via `build_wav_header`, `build_wav_header_infinite`, and `wav_file_len`/`wav_header_len`/`wav_data_len`
- WAV: read LIST/INFO metadata tags (title, artist, album, date, genre, software, copyright, and more) via `WavFile::list()` and `ListChunk::info_metadata()`; also read FACT chunk sample count via `WavFile::fact()`; both are surfaced in `WavFileInfo` returned by `specific_info()`
- WAV: read CUE chunk (named markers) via `WavFile::cue()` returning `CueChunk` with `cue_points()`
- WAV: read SMPL chunk (MIDI sampler metadata: pitch, unity note, loop points) via `WavFile::smpl()` returning `SmplChunk` with `loops()` and `LoopType` enum
- WAV: read BEXT chunk (Broadcast Wave Format metadata: originator, timecode, SMPTE UMID, EBU R128 loudness) via `WavFile::bext()` returning `BextChunk`

## 0.3.0

### Added
- WAV: `StreamedWavFile::samples::<T>()` — a sample-level iterator yielding `Result<T, AudioIOError>` in interleaved channel order, composable with `.map()`, `.filter()`, `.sum()` and other standard adaptors

### Changed
- Release profile: explicit `opt-level = 3` and `panic = "abort"` for smaller binaries and lower error-path overhead

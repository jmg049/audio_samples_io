//! Read and write audio files as [`AudioSamples`](audio_samples::AudioSamples).
//!
//! This crate is the file layer of [`audio_samples`]: it decodes a file into an
//! `AudioSamples<T>` at the sample type you ask for, and encodes an `AudioSamples` back into a
//! file. The audio type, processing and analysis are in [`audio_samples`]; audio devices and
//! chunked pipelines are in [`audio_samples_streaming`](https://docs.rs/audio_samples_streaming).
//!
//! ```rust,no_run
//! use audio_samples::AudioSamples;
//! use audio_samples_io::{Encoding, WriteOptions};
//!
//! // Any supported file, read as f32 whatever its stored format.
//! let music: AudioSamples<'static, f32> = audio_samples_io::read("input.flac")?;
//!
//! // Written back as 16-bit WAV, converted block by block.
//! audio_samples_io::write_with("output.wav", &music, &WriteOptions::new().encoding(Encoding::Pcm16))?;
//! # Ok::<(), audio_samples_io::Error>(())
//! ```
//!
//! ## Formats
//!
//! Every format is read and written through the same functions. The format of a file being read
//! is found from its first bytes, falling back to the extension; a file being written takes the
//! format its extension names, or the one [`WriteOptions::format`] names.
//!
//! | Format | Extensions | Read | Write | Feature |
//! |---|---|---|---|---|
//! | WAV (RIFF, RF64, BW64) | `.wav` | 8- to 32-bit PCM, 32- and 64-bit float, A-law, mu-law, IMA and Microsoft ADPCM; tags and cue points | 8- to 32-bit PCM, 32- and 64-bit float; tags and cue points | always |
//! | FLAC | `.flac` | 1 to 32 bits, up to 8 channels, seeking | 16 or 24 bits, levels 0 to 8, MD5 | always |
//! | AIFF, AIFF-C | `.aiff`, `.aif`, `.aifc` | Big- and little-endian PCM, 32- and 64-bit float | PCM and float | always |
//! | Ogg Opus | `.opus`, `.ogg` | Any channel count, at the rate it was written at | Mono or stereo at 8, 12, 16, 24 or 48 kHz, any bit rate | `opus` (default) |
//! | MP3 | `.mp3`, `.mp2`, `.mp1` | MPEG-1, 2 and 2.5, Layers I, II and III, free format; gapless; length from the Xing, Info or VBRI header; sample-exact seeks; ID3 and APE tags skipped | Layer III, mono or stereo at the nine MPEG rates, constant, average or variable bit rate, with an Info frame and LAME tag for gapless reads | `mp3` (default) |
//! | AAC in MP4, ADTS | `.m4a`, `.mp4`, `.aac` | AAC-LC up to 93 channels, HE-AAC and HE-AAC v2 with the `he-aac` feature; gapless from MP4; fragmented MP4; the sound of video files; sample-exact seeks | AAC-LC, 1 to 6 or 8 channels at the AAC rates up to 96 kHz, constant bit rate or quality; MP4 records the delay for gapless reads | `aac` (default) |
//! | Ogg Vorbis | `.ogg`, `.oga` | Any rate and channel count, gapless, chained streams, sample-exact seeking | Any rate, 1 to 255 channels, quality or bit rate; `WriteOptions::codec(Codec::Vorbis)` | `vorbis` (default) |
//!
//! [`Format`] also names the containers that later releases add (CAF, Wave64, AU, Matroska,
//! WavPack, NIST SPHERE, raw PCM); a file in one of them gives
//! [`Error::Unsupported`] naming it.
//!
//! ## Functions
//!
//! | Task | Functions |
//! |---|---|
//! | Read a whole file, or part of it | [`read()`], [`read_with`] ([`ReadOptions`]: frame range, forced format), [`read_from`] (any `Read + Seek`, such as bytes in memory) |
//! | Write a whole file | [`write()`], [`write_with`] ([`WriteOptions`]: encoding, format, FLAC level, bit rate, WAV metadata), [`write_to`] (any `Write`) |
//! | Inspect a file without decoding it | [`info()`], [`info_with`]: an [`AudioInfo`] |
//! | Stream from a file or source | [`open_stream`], [`open_stream_with`], [`open_stream_from`]: an [`AudioReader`] |
//! | Stream to a file or destination | [`create_stream`], [`create_stream_with`], [`create_stream_to`]: an [`AudioWriter`] |
#![cfg_attr(feature = "resampling", doc = r#" | Read and resample | [`read_and_resample`] |"#)]
#![cfg_attr(
    not(feature = "resampling"),
    doc = r#" | Read and resample | `read_and_resample` (`resampling` feature) |"#
)]
//! | Limit the threads of large reads and writes | [`set_thread_limit`], [`thread_limit`] |
//!
//! Each format's own types (for example [`wav::StreamedWavFile`] or [`flac::StreamedFlacWriter`])
//! are in its module, for code that wants the concrete type.
//!
//! ## Streaming
//!
//! A streamed reader parses the header when it is opened and decodes frames only when asked,
//! into a buffer you allocate once, so memory use does not depend on the file's length. A streamed
//! writer takes blocks of frames and completes the header in [`AudioWriter::finish`].
//!
//! ```rust
//! use std::io::Cursor;
//! use std::time::Duration;
//!
//! use audio_samples::{AudioSamples, channels, nzu, sample_rate, sine_wave};
//! use audio_samples_io::{AudioReader, Format, ReadOptions, WriteOptions};
//!
//! // One second of a 440 Hz tone, written as WAV into memory.
//! let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
//! let mut bytes = Vec::new();
//! audio_samples_io::write_to(&mut bytes, &tone, &WriteOptions::new().format(Format::Wav))?;
//!
//! // Read it back 4096 frames at a time into one reusable buffer.
//! let mut stream = audio_samples_io::open_stream_from(Cursor::new(bytes), &ReadOptions::new())?;
//! let mut block = AudioSamples::<f32>::zeros_mono(nzu!(4096), sample_rate!(44100));
//! let mut frames = 0;
//! while stream.remaining() > Some(0) {
//!     frames += stream.read_into(&mut block, nzu!(4096))?;
//! }
//! assert_eq!(frames, 44_100);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Feature flags
//!
//! | Feature | Adds |
//! |---|---|
//! | `opus` (default) | Ogg Opus, through the `ruopus` codec |
//! | `mp3` (default) | MP3, through the `rump3` codec |
//! | `vorbis` (default) | Ogg Vorbis, through the `ruvorbis` codec |
//! | `aac` (default) | AAC in MP4 and ADTS, through the `ruaac` codec |
//! | `he-aac` | Reads HE-AAC and HE-AAC v2 too, and turns on `aac`. Not in `full`: some patents on it may be in force |
//! | `full` | `opus`, `mp3`, `vorbis`, `aac` and `flac-parallel` |
//! | `flac-parallel` | Encodes FLAC frames on rayon's global thread pool |
//! | `numpy` | The `python` module: reads into NumPy arrays |
//! | `resampling` | `read_and_resample` and core's resampler |
//! | `simd` | The `simd` feature of `audio_samples` |
//! | `colored` | Coloured `Display` output for [`BaseAudioInfo`] |
//! | `benchmark_reporting` | The `benchmark_reporter` binary |
//!
//! In a checkout of the repository, `cargo docs` builds and opens the documentation with every
//! feature (an alias defined in `.cargo/config.toml`).

// docs.rs builds with `--cfg docsrs` on nightly: label feature-gated items with the
// features they need.
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "aac")]
pub mod aac;
pub mod aiff;
mod api;
pub mod error;
mod fastio;
pub mod flac;
pub mod format;
mod info;
#[cfg(feature = "mp3")]
pub mod mp3;
pub mod ogg;
mod options;
#[cfg(feature = "opus")]
pub mod opus;
#[cfg(feature = "numpy")]
pub mod python;
mod registry;
pub mod streaming;
pub mod traits;
pub mod types;
pub mod wav;
#[cfg(any(feature = "mp3", feature = "aac"))]
mod window;

use std::any::TypeId;
use std::io::{Read, Seek, Write};
#[cfg(feature = "resampling")]
use std::num::NonZeroU32;
#[cfg(feature = "resampling")]
use std::path::Path;

#[cfg(feature = "resampling")]
use audio_samples::AudioSamples;
#[cfg(feature = "resampling")]
pub use audio_samples::operations::ResamplingQuality;
#[cfg(feature = "resampling")]
pub use audio_samples::resample;
use audio_samples::traits::StandardSample;

#[cfg(feature = "aac")]
pub use crate::aac::{StreamedAacFile, StreamedAacWriter};
pub use crate::aiff::{AiffFile, write_aiff};
pub use crate::api::{
    create_stream, create_stream_to, create_stream_with, info, info_with, open_stream, open_stream_from,
    open_stream_with, read, read_from, read_with, write, write_to, write_with,
};
pub use crate::error::{Error, Result};
pub use crate::fastio::{StreamPlan, StreamReader, set_thread_limit, stream_plan, thread_limit};
pub use crate::flac::{CompressionLevel, StreamedFlacFile, StreamedFlacWriter};
pub use crate::format::{Codec, Format, ParseFormatError};
pub use crate::info::{
    AacDetails, AiffDetails, AudioInfo, ChannelLayout, FlacDetails, FormatDetails, Mp3ChannelMode, Mp3Details,
    MpegVersion, OpusDetails, VorbisDetails, WavDetails,
};
#[cfg(feature = "mp3")]
pub use crate::mp3::{StreamedMp3File, StreamedMp3Writer};
#[cfg(feature = "vorbis")]
pub use crate::ogg::{StreamedVorbisFile, StreamedVorbisWriter, write_vorbis};
pub use crate::options::{Bitrate, Encoding, ReadOptions, WriteOptions};
#[cfg(feature = "opus")]
pub use crate::opus::{OpusFile, StreamedOpusFile, StreamedOpusWriter, write_opus};
#[cfg(feature = "numpy")]
pub use crate::python::read_pyarray;
#[cfg(all(feature = "numpy", target_endian = "little"))]
pub use crate::python::{NativeAudioArray, read_pyarray_native};
pub use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
pub use crate::traits::{AudioFile, AudioFileRead, AudioReader, AudioWriter};
pub use crate::types::{BaseAudioInfo, ValidatedSampleType};
pub use crate::wav::{
    StreamedWavFile, StreamedWavWriter, build_wav_header, wav_data_len, wav_file::WavFile, wav_file_len, wav_header_len,
};

pub(crate) const MAX_MMAP_SIZE: u64 = 512 * 1024 * 1024; // 512MB for memory mapping

/// A source that implements both [`Read`] and [`Seek`], implemented for every such type.
pub trait ReadSeek: Read + Seek {}

impl<RS> ReadSeek for RS where RS: Read + Seek {}

/// A destination that implements both [`Write`] and [`Seek`], implemented for every such
/// type. Streamed writers need it to fill in the header sizes when they finish.
pub trait WriteSeek: Write + Seek {}

impl<WS> WriteSeek for WS where WS: Write + Seek {}

/// Reads a whole audio file as samples of type `T` and resamples it to `target_sr`.
///
/// The same as [`read()`] followed by [`resample`]. `quality` defaults to
/// [`ResamplingQuality::Fast`].
///
/// # Errors
///
/// The errors of [`read()`], and resampling errors as [`Error::Core`].
#[cfg(feature = "resampling")]
pub fn read_and_resample<P, T>(
    fp: P,
    target_sr: NonZeroU32,
    quality: Option<ResamplingQuality>,
) -> Result<AudioSamples<'static, T>>
where
    P: AsRef<Path>,
    T: StandardSample,
{
    let signal = read(fp)?;
    resample::<T>(&signal, target_sr, quality.unwrap_or(ResamplingQuality::Fast)).map_err(Error::from)
}

/// Map a Rust sample type to its [`ValidatedSampleType`].
pub(crate) fn validated_sample_type_of<T>() -> Result<ValidatedSampleType>
where
    T: StandardSample + 'static,
{
    use audio_samples::I24;
    let id = TypeId::of::<T>();
    if id == TypeId::of::<u8>() {
        Ok(ValidatedSampleType::U8)
    } else if id == TypeId::of::<i16>() {
        Ok(ValidatedSampleType::I16)
    } else if id == TypeId::of::<I24>() {
        Ok(ValidatedSampleType::I24)
    } else if id == TypeId::of::<i32>() {
        Ok(ValidatedSampleType::I32)
    } else if id == TypeId::of::<f32>() {
        Ok(ValidatedSampleType::F32)
    } else if id == TypeId::of::<f64>() {
        Ok(ValidatedSampleType::F64)
    } else {
        Err(Error::unsupported_format(format!(
            "No encoding for sample type (TypeId: {id:?})"
        )))
    }
}

#[cfg(test)]
#[allow(clippy::unreachable, reason = "tests may panic on a failed check")]
mod lib_tests {
    use std::time::Duration;

    use audio_samples::sample_rate;

    use super::*;

    #[test]
    fn test_info_function() {
        let info_result = info("resources/test.wav");
        assert!(info_result.is_ok(), "Failed to get info from test WAV file");

        let audio_info = info_result.expect("Expected successful info retrieval");
        assert_eq!(audio_info.format, Format::Wav);
        assert!(audio_info.sample_rate.get() > 0, "Sample rate should be positive");
        println!("Audio info: {audio_info:#}");
    }

    #[test]
    fn test_read_function() {
        let audio_result = read::<_, f32>("resources/test.wav");
        assert!(audio_result.is_ok(), "Failed to read test WAV file");

        let audio_samples = audio_result.expect("Expected successful audio read");
        println!(
            "Read {} samples at {} Hz",
            audio_samples.len(),
            audio_samples.sample_rate()
        );
    }

    #[test]
    fn test_write_function() {
        use std::fs;

        use audio_samples::sine_wave;

        // Generate test audio
        let sample_rate = sample_rate!(44100);
        let sine_samples = sine_wave::<f32>(440.0, Duration::from_secs_f64(0.1), sample_rate, 0.5).unwrap();

        // Test writing WAV file
        let output_path = std::env::temp_dir().join("test_lib_write.wav");
        write(&output_path, &sine_samples).expect("Failed to write WAV file");

        // Verify file exists and can be read back
        assert!(fs::metadata(&output_path).is_ok(), "Output file should exist");

        let read_back = read::<_, f32>(&output_path).expect("Failed to read back WAV file");
        assert_eq!(read_back.sample_rate(), sample_rate);
        assert_eq!(read_back.total_samples(), sine_samples.total_samples());
        assert_eq!(read_back.num_channels(), sine_samples.num_channels());

        // Verify the actual audio data matches (approximately for floating point)
        let original_bytes = sine_samples.bytes().expect("bytes should be available");
        let read_bytes = read_back.bytes().expect("bytes should be available");
        assert_eq!(
            original_bytes.as_slice().len(),
            read_bytes.as_slice().len(),
            "Audio data size should match"
        );

        // For f32, check that values are very close (allowing for minor precision differences)
        let original_samples: &[f32] = bytemuck::cast_slice(original_bytes.as_slice());
        let read_samples: &[f32] = bytemuck::cast_slice(read_bytes.as_slice());

        for (i, (orig, read)) in original_samples.iter().zip(read_samples.iter()).enumerate() {
            let diff = (orig - read).abs();
            assert!(
                diff < 1e-6,
                "Sample {i} differs too much: {orig} vs {read} (diff: {diff})"
            );
        }

        // Clean up
        fs::remove_file(&output_path).ok();
    }

    #[test]
    fn test_write_with_function() {
        use std::io::Cursor;

        use audio_samples::sine_wave;

        // Generate test audio
        let sample_rate = sample_rate!(22050);
        let sine_samples = sine_wave::<i16>(880.0, Duration::from_secs_f64(0.05), sample_rate, 0.8).unwrap();

        // Write to in-memory buffer
        let mut buffer = Vec::new();
        let cursor = Cursor::new(&mut buffer);
        write_to(
            cursor,
            &sine_samples,
            &crate::WriteOptions::new().format(crate::Format::Wav),
        )
        .expect("Failed to write with cursor");

        // Verify buffer has WAV data
        assert!(buffer.len() > 44, "Buffer should contain WAV header and data");
        assert_eq!(&buffer[0..4], b"RIFF", "Should start with RIFF header");
        assert_eq!(&buffer[8..12], b"WAVE", "Should contain WAVE identifier");

        // Verify we can read the WAV data back from the buffer
        let temp_file = std::env::temp_dir().join("test_write_with_buffer.wav");
        std::fs::write(&temp_file, &buffer).expect("Failed to write buffer to temp file");

        let read_back = read::<_, i16>(&temp_file).expect("Failed to read back WAV from buffer");
        assert_eq!(read_back.sample_rate(), sample_rate);
        assert_eq!(read_back.total_samples(), sine_samples.total_samples());
        assert_eq!(read_back.num_channels(), sine_samples.num_channels());

        // Verify the actual audio data matches exactly for i16
        let original_bytes = sine_samples.bytes().expect("bytes should be available");
        let read_bytes = read_back.bytes().expect("bytes should be available");
        assert_eq!(
            original_bytes.as_slice(),
            read_bytes.as_slice(),
            "Audio data should match exactly for i16"
        );

        // Clean up
        std::fs::remove_file(&temp_file).ok();
    }

    #[test]
    fn test_write_with_format_parameter() {
        use std::io::Cursor;

        use audio_samples::sine_wave;

        // Generate test audio
        let sample_rate = sample_rate!(44100);
        let sine_samples = sine_wave::<f32>(440.0, Duration::from_secs_f64(0.01), sample_rate, 0.5).unwrap();

        // Test with explicit WAV format
        let mut wav_buffer = Vec::new();
        let wav_cursor = Cursor::new(&mut wav_buffer);
        write_to(
            wav_cursor,
            &sine_samples,
            &crate::WriteOptions::new().format(crate::Format::Wav),
        )
        .expect("Failed to write WAV format");

        // Verify WAV buffer has data and proper WAV header
        assert!(wav_buffer.len() > 44, "WAV buffer should contain header and data");
        assert_eq!(&wav_buffer[0..4], b"RIFF", "Should start with RIFF header");
        assert_eq!(&wav_buffer[8..12], b"WAVE", "Should contain WAVE identifier");

        // Test error for unsupported format
        let mut buffer = Vec::new();
        let cursor = Cursor::new(&mut buffer);
        let result = write_to(
            cursor,
            &sine_samples,
            &crate::WriteOptions::new().format(crate::Format::WavPack),
        );
        assert!(result.is_err(), "Should return error for unsupported format");

        let err = result.expect_err("Expected error");
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert_eq!(err.format(), Some(Format::WavPack));
    }

    #[test]
    fn test_write_different_formats() {
        use std::fs;

        use audio_samples::{AudioTypeConversion, sine_wave};

        let sample_rate = sample_rate!(48000);
        let sine_base = sine_wave::<f32>(1000.0, Duration::from_secs_f64(0.02), sample_rate, 0.3).unwrap();

        // Test different sample types
        let test_cases = vec![
            ("i16", std::env::temp_dir().join("test_format_i16.wav")),
            ("f32", std::env::temp_dir().join("test_format_f32.wav")),
        ];

        for (format_name, output_path) in test_cases {
            match format_name {
                "i16" => {
                    let samples_i16 = sine_base.to_format::<i16>();
                    write(&output_path, &samples_i16).expect("Failed to write i16 WAV");

                    // Verify the written file can be read back as i16
                    let read_back = read::<_, i16>(&output_path).expect("Failed to read back i16 WAV");
                    assert_eq!(read_back.sample_rate(), sample_rate, "Sample rate mismatch for i16");
                    assert_eq!(
                        read_back.total_samples(),
                        samples_i16.total_samples(),
                        "Sample count mismatch for i16"
                    );

                    // Verify WAV file properties using info function
                    let wav_info = info(&output_path).expect("Failed to get WAV info for i16");
                    assert_eq!(
                        wav_info.bits_per_sample,
                        Some(16),
                        "Bits per sample should be 16 for i16"
                    );
                    assert_eq!(
                        wav_info.sample_type,
                        ValidatedSampleType::I16,
                        "Sample type should be I16"
                    );
                },
                "f32" => {
                    write(&output_path, &sine_base).expect("Failed to write f32 WAV");

                    // Verify the written file can be read back as f32
                    let read_back = read::<_, f32>(&output_path).expect("Failed to read back f32 WAV");
                    assert_eq!(read_back.sample_rate(), sample_rate, "Sample rate mismatch for f32");
                    assert_eq!(
                        read_back.total_samples(),
                        sine_base.total_samples(),
                        "Sample count mismatch for f32"
                    );

                    // Verify WAV file properties using info function
                    let wav_info = info(&output_path).expect("Failed to get WAV info for f32");
                    assert_eq!(
                        wav_info.bits_per_sample,
                        Some(32),
                        "Bits per sample should be 32 for f32"
                    );
                    assert_eq!(
                        wav_info.sample_type,
                        ValidatedSampleType::F32,
                        "Sample type should be F32"
                    );
                },
                _ => unreachable!("Unknown format"),
            }

            // Verify file was created and is a valid WAV
            assert!(
                fs::metadata(&output_path).is_ok(),
                "File should exist for {format_name}"
            );

            // Clean up
            fs::remove_file(&output_path).ok();
        }
    }

    #[test]
    fn test_unsupported_format_error() {
        use audio_samples::sine_wave;

        let sample_rate = sample_rate!(44100);
        let sine_samples = sine_wave::<f32>(440.0, Duration::from_secs_f64(0.01), sample_rate, 0.1).unwrap();

        // Try to write to unsupported format
        let result = write(std::env::temp_dir().join("test.wv"), &sine_samples);
        assert!(result.is_err(), "Should fail for unsupported format");

        let err = result.expect_err("Expected error");
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("WavPack"), "{err}");
    }
}

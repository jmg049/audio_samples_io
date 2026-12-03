//! Read and write audio files as [`AudioSamples`].
//!
//! This crate is the file layer of [`audio_samples`]: it decodes a file into an
//! `AudioSamples<T>` at the sample type you ask for, and encodes an `AudioSamples`
//! back into a file. The audio type, processing and analysis are in
//! [`audio_samples`]; audio devices and chunked pipelines are in
//! [`audio_samples_streaming`](https://docs.rs/audio_samples_streaming).
//!
//! | Format | Reads | Writes |
//! |---|---|---|
//! | WAV | RIFF, RF64 and BW64; 8- to 32-bit PCM, 32- and 64-bit float, A-law, μ-law, IMA and Microsoft ADPCM | RIFF up to 4 GiB; PCM and float in the sample type of the audio |
//! | FLAC | 1 to 32 bits per sample, up to 8 channels | 16-bit for `i16` audio and 24-bit otherwise; compression levels 0 to 8 |
//! | AIFF, AIFF-C | Big- and little-endian PCM, 32- and 64-bit float | PCM and float |
//! | Ogg Opus (`opus` feature) | Any channel layout, decoded at the rate it was written at | Mono or stereo at 8, 12, 16, 24 or 48 kHz |
//!
//! Reading finds the format from the file's first bytes and falls back to the
//! extension; writing chooses it from the extension. Conversion between the
//! stored and the requested sample type uses the scaling rules of
//! [`audio_samples::conversions`].
//!
//! ```rust,no_run
//! use audio_samples::operations::types::ResamplingQuality;
//! use audio_samples::{AudioSamples, resample, sample_rate};
//! use audio_samples_io::WriteOptions;
//!
//! // Any supported file, read as f32 whatever its stored format.
//! let music: AudioSamples<'static, f32> = audio_samples_io::read("input.flac")?;
//!
//! // Process with audio_samples: here, resample to 16 kHz.
//! let speech_rate = resample(&music, sample_rate!(16_000), ResamplingQuality::High)?;
//!
//! // Write a 16-bit WAV file; the samples are converted block by block.
//! audio_samples_io::write_as::<i16, _, _>("output.wav", &speech_rate, WriteOptions::default())?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The example reads `input.flac` from the working directory, so it is compiled
//! but not run as a test. The streaming example below runs in memory.
//!
//! ## Which function
//!
//! | Task | Functions |
//! |---|---|
//! | Read or write a whole file | [`read()`], [`write()`], [`write_as`] (another sample type), [`write_with_options`] |
//! | Inspect a file without decoding it | [`info()`], [`peek_native_type`] |
#![cfg_attr(
    feature = "resampling",
    doc = r#" | Resample while reading | [`read_and_resample`] |"#
)]
#![cfg_attr(
    not(feature = "resampling"),
    doc = r#" | Resample while reading | `read_and_resample` |"#
)]
//! | Write to memory or any `Write` | [`write_with`], [`write_with_writer_options`] |
#![cfg_attr(
    feature = "wav",
    doc = r#" | Stream a WAV file or reader | [`open_streamed`], [`open_streamed_reader`] |"#
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = r#" | Stream a WAV file or reader | `open_streamed`, `open_streamed_reader` |"#
)]
#![cfg_attr(
    feature = "flac",
    doc = r#" | Stream a FLAC file or reader | [`open_streamed_flac`], [`open_streamed_flac_reader`] |"#
)]
#![cfg_attr(
    not(feature = "flac"),
    doc = r#" | Stream a FLAC file or reader | `open_streamed_flac`, `open_streamed_flac_reader` |"#
)]
#![cfg_attr(
    feature = "opus",
    doc = r#" | Stream an Ogg Opus file or reader | [`open_streamed_opus`], [`open_streamed_opus_reader`] |"#
)]
#![cfg_attr(
    not(feature = "opus"),
    doc = r#" | Stream an Ogg Opus file or reader | `open_streamed_opus`, `open_streamed_opus_reader` |"#
)]
#![cfg_attr(
    any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"),
    doc = r#" | Stream any supported file | [`open_streamed_any`] (reads samples), [`open_streamed_dyn`] (trait object, no samples) |"#
)]
#![cfg_attr(
    not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
    doc = r#" | Stream any supported file | `open_streamed_any` (reads samples), [`open_streamed_dyn`] (trait object, no samples) |"#
)]
#![cfg_attr(
    any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"),
    doc = r#" | Write a stream to WAV, FLAC, AIFF or Ogg Opus | [`create_streamed`], [`create_streamed_with`] |"#
)]
#![cfg_attr(
    not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
    doc = r#" | Write a stream to WAV, FLAC, AIFF or Ogg Opus | `create_streamed`, `create_streamed_with` |"#
)]
#![cfg_attr(
    feature = "opus",
    doc = r#" | Write an Ogg Opus stream to a file, pipe or socket | [`create_streamed_opus`], [`create_streamed_opus_writer`] |"#
)]
#![cfg_attr(
    not(feature = "opus"),
    doc = r#" | Write an Ogg Opus stream to a file, pipe or socket | `create_streamed_opus`, `create_streamed_opus_writer` |"#
)]
#![cfg_attr(
    feature = "wav",
    doc = r#" | Write a WAV stream to a pipe or socket | [`create_streamed_sink`] |"#
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = r#" | Write a WAV stream to a pipe or socket | `create_streamed_sink` |"#
)]
#![cfg_attr(
    feature = "wav",
    doc = r#" | Keep WAV tags and cue points | [`write_with_metadata`] |"#
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = r#" | Keep WAV tags and cue points | `write_with_metadata` |"#
)]
//!
//! ## Streaming
//!
//! A streamed reader parses the header when it is opened and decodes frames only
//! when asked, into a buffer you allocate once, so memory use does not depend on
//! the file's length. A streamed writer takes blocks of frames and fills in the
//! sizes in the header when it is finalised. The readers implement
//! [`AudioStreamReader`] (position, seeking, format) and the writers
//! [`AudioStreamWriter`](traits::AudioStreamWriter) and [`AudioStreamWrite`](traits::AudioStreamWrite);
#![cfg_attr(
    any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"),
    doc = r#" [`StreamedAudioReader`] reads and [`StreamedAudioWriter`] writes WAV, FLAC, AIFF or Ogg Opus through one type."#
)]
#![cfg_attr(
    not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
    doc = r#" `StreamedAudioReader` reads and `StreamedAudioWriter` writes WAV, FLAC, AIFF or Ogg Opus through one type."#
)]
//!
//! ```rust
//! # #[cfg(feature = "wav")] {
//! use std::io::Cursor;
//! use std::time::Duration;
//!
//! use audio_samples::{AudioSamples, nzu, sample_rate, sine_wave};
//! use audio_samples_io::{FileType, open_streamed_reader, write_with};
//!
//! // One second of a 440 Hz tone, written as WAV into memory.
//! let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
//! let mut bytes = Vec::new();
//! write_with(&mut bytes, &tone, FileType::WAV)?;
//!
//! // Read it back 4096 frames at a time into one reusable buffer.
//! let mut stream = open_streamed_reader(Cursor::new(bytes))?;
//! let mut block = AudioSamples::<f32>::zeros_mono(nzu!(4096), sample_rate!(44100));
//! let mut frames = 0;
//! while stream.remaining_frames() > 0 {
//!     frames += stream.read_frames_into(&mut block, nzu!(4096))?;
//! }
//! assert_eq!(frames, 44_100);
//! # }
//! # Ok::<(), audio_samples_io::AudioIOError>(())
//! ```
//!
//! ## Feature flags
//!
//! The default feature is `wav`. Without any format feature the crate still builds
//! [`error`], [`traits`], [`types`], [`info()`], [`read()`], [`write()`] and the
//! other format-agnostic functions, which return an error for a format that is not
//! compiled in. On docs.rs every item names the feature it needs; in the table
//! below, a name is a link when this documentation was built with its feature, and
//! plain text otherwise.
//!
//! | Feature | Adds |
//! |---|---|
#![cfg_attr(
    feature = "wav",
    doc = r#" | `wav` | [`wav`]; [`open_streamed`], [`create_streamed_writer`] and the other WAV functions |"#
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = r#" | `wav` | `wav`; `open_streamed`, `create_streamed_writer` and the other WAV functions |"#
)]
#![cfg_attr(
    feature = "flac",
    doc = r#" | `flac` | [`flac`]; [`open_streamed_flac`], [`create_streamed_flac`] and the other FLAC functions |"#
)]
#![cfg_attr(
    not(feature = "flac"),
    doc = r#" | `flac` | `flac`; `open_streamed_flac`, `create_streamed_flac` and the other FLAC functions |"#
)]
#![cfg_attr(
    feature = "aiff",
    doc = r#" | `aiff` | [`aiff`]; [`create_streamed_aiff`] and the other AIFF functions |"#
)]
#![cfg_attr(
    not(feature = "aiff"),
    doc = r#" | `aiff` | `aiff`; `create_streamed_aiff` and the other AIFF functions |"#
)]
#![cfg_attr(
    feature = "opus",
    doc = r#" | `opus` | [`opus`]; [`open_streamed_opus`], [`create_streamed_opus`] and the other Opus functions, through the `ruopus` codec |"#
)]
#![cfg_attr(
    not(feature = "opus"),
    doc = r#" | `opus` | `opus`; `open_streamed_opus`, `create_streamed_opus` and the other Opus functions, through the `ruopus` codec |"#
)]
#![cfg_attr(
    any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"),
    doc = r#" | `wav`, `flac`, `aiff` or `opus` | [`streaming`]; [`open_streamed_any`], [`create_streamed`] |"#
)]
#![cfg_attr(
    not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
    doc = r#" | `wav`, `flac`, `aiff` or `opus` | `streaming`; `open_streamed_any`, `create_streamed` |"#
)]
#![cfg_attr(
    feature = "resampling",
    doc = r#" | `resampling` | [`read_and_resample`], [`resample`], [`ResamplingQuality`] |"#
)]
#![cfg_attr(
    not(feature = "resampling"),
    doc = r#" | `resampling` | `read_and_resample`, `resample`, `ResamplingQuality` |"#
)]
#![cfg_attr(
    feature = "numpy",
    doc = r#" | `numpy` | [`python`]; [`read_pyarray`]; enables `wav` |"#
)]
#![cfg_attr(
    not(feature = "numpy"),
    doc = r#" | `numpy` | `python`; `read_pyarray`; enables `wav` |"#
)]
//! | `full` | `wav`, `flac`, `aiff`, `flac-parallel` and `colored` |
//! | `flac-parallel` | Encodes FLAC frames on rayon's global thread pool |
//! | `colored` | Coloured `Display` output for [`BaseAudioInfo`] |
//! | `simd` | The `simd` feature of `audio_samples` |
//! | `benchmark_reporting` | The `benchmark_reporter` binary |
//!
//! In a checkout of the repository, `cargo docs` builds and opens the documentation
//! with every feature (an alias defined in `.cargo/config.toml`).

// docs.rs builds with `--cfg docsrs` on nightly: label feature-gated items with the
// features they need.
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod error;
pub mod traits;
pub mod types;

#[cfg(feature = "wav")]
pub mod wav;

#[cfg(feature = "wav")]
pub use crate::wav::{
    StreamedWavFile, StreamedWavWriter, build_wav_header, wav_data_len, wav_file::WavFile, wav_file_len, wav_header_len,
};

#[cfg(feature = "flac")]
pub mod flac;

#[cfg(feature = "flac")]
pub use crate::flac::{CompressionLevel, StreamedFlacFile, StreamedFlacWriter};

#[cfg(feature = "aiff")]
pub mod aiff;

#[cfg(feature = "aiff")]
pub use crate::aiff::{AiffFile, write_aiff};

#[cfg(feature = "opus")]
pub mod opus;

#[cfg(feature = "opus")]
pub use crate::opus::{OpusFile, StreamedOpusFile, StreamedOpusWriter, write_opus};

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub mod streaming;
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub use crate::streaming::StreamedAudioReader;
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub use crate::streaming::StreamedAudioWriter;

mod fastio;
#[cfg(feature = "wav")]
pub use crate::fastio::{StreamPlan, StreamReader, stream_plan};
pub use crate::fastio::{set_thread_limit, thread_limit};
#[cfg(feature = "numpy")]
pub mod python;

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff"))]
use std::any::TypeId;
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
use std::io::BufWriter;
#[cfg(feature = "resampling")]
use std::num::NonZeroU32;
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
use std::{fs::File, io::BufReader};
use std::{
    io::{Read, Seek, Write},
    path::Path,
};

#[cfg(feature = "resampling")]
pub use audio_samples::operations::ResamplingQuality;
#[cfg(feature = "resampling")]
pub use audio_samples::resample;
use audio_samples::{
    AudioSamples, AudioTypeConversion,
    traits::{ConvertFrom, ConvertTo, StandardSample},
};

#[cfg(feature = "numpy")]
pub use crate::python::read_pyarray;
#[cfg(all(feature = "numpy", target_endian = "little"))]
pub use crate::python::{NativeAudioArray, read_pyarray_native};
pub use crate::{
    error::{AudioIOError, AudioIOResult},
    traits::{AudioFile, AudioFileMetadata, AudioFileRead, AudioStreamReader},
    types::{BaseAudioInfo, FileType, OpenOptions, ValidatedSampleType, WriteOptions},
};

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff"))]
pub(crate) const MAX_MMAP_SIZE: u64 = 512 * 1024 * 1024; // 512MB for memory mapping

/// Buffer of the streamed writers that open a file themselves.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
const STREAMED_WRITE_BUFFER_BYTES: usize = 16 * 1024;

/// A source that implements both [`Read`] and [`Seek`], implemented for every such type.
pub trait ReadSeek: Read + Seek {}

impl<RS> ReadSeek for RS where RS: Read + Seek {}

/// A destination that implements both [`Write`] and [`Seek`], implemented for every such
/// type. Streamed writers need it to fill in the header sizes when they finish.
pub trait WriteSeek: Write + Seek {}

impl<WS> WriteSeek for WS where WS: Write + Seek {}

// Public API

/// Peek at the native sample type of an audio file with minimal I/O.
///
/// Makes one small buffered read (the first 64 KB, which covers any WAV or FLAC header) and
/// does not map the file. This is much cheaper than [`info`] when only the sample type is
/// needed, such as when choosing the type to read into.
pub fn peek_native_type<P: AsRef<Path>>(fp: P) -> AudioIOResult<ValidatedSampleType> {
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to peek WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                use crate::wav::wav_file::parse_wav_header_streaming;
                let file = File::open(path)?;
                let mut reader = BufReader::with_capacity(4096, file);
                let (info, _) = parse_wav_header_streaming(&mut reader)?;
                ValidatedSampleType::try_from(info.sample_type).map_err(|_| {
                    AudioIOError::unsupported_format(format!("Unsupported native sample type: {:?}", info.sample_type))
                })
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to peek FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                use crate::flac::FlacFile;
                use crate::traits::{AudioFile, AudioFileMetadata};
                let flac_file = FlacFile::open_with_options(path, OpenOptions::default())?;
                let info = flac_file.base_info()?;
                ValidatedSampleType::try_from(info.sample_type).map_err(|_| {
                    AudioIOError::unsupported_format(format!("Unsupported native sample type: {:?}", info.sample_type))
                })
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to peek AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                let aiff_file = AiffFile::open_metadata(path)?;
                Ok(aiff_file.sample_type())
            }
        },
        // Opus decodes to f32; the file need not be read to know it.
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to peek Opus files",
            ));

            #[cfg(feature = "opus")]
            Ok(ValidatedSampleType::F32)
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "peek_native_type does not support: {other:?}"
        ))),
    }
}

/// Reads the format information of an audio file (sample rate, channels, sample type,
/// length) without decoding the samples.
///
/// The format is found from the file's first bytes, falling back to the extension.
/// WAV, FLAC, AIFF and Ogg Opus are supported, each with its feature enabled.
///
/// # Errors
///
/// An I/O error, a file that does not parse, or a format whose feature is not enabled.
pub fn info<P: AsRef<Path>>(fp: P) -> AudioIOResult<BaseAudioInfo> {
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to read WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                // Header only: the file is neither mapped nor read further.
                use crate::wav::wav_file::parse_wav_header_streaming;
                let file = File::open(path)?;
                let mut reader = BufReader::with_capacity(4096, file);
                let (info, _) = parse_wav_header_streaming(&mut reader)?;
                Ok(info)
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to read FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                use crate::flac::StreamedFlacFile;
                use crate::traits::AudioFileMetadata;
                let file = BufReader::with_capacity(4096, File::open(path)?);
                let mut flac = StreamedFlacFile::new(file)?;
                // When STREAMINFO leaves the length out, the end of the file gives it.
                flac.find_length_from_end()?;
                flac.base_info()
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to read AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                let aiff_file = AiffFile::open_metadata(path)?;
                aiff_file.base_info()
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to read Opus files",
            ));

            // The headers and the last page only.
            #[cfg(feature = "opus")]
            open_streamed_opus(path)?.base_info()
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format: {other:?}"
        ))),
    }
}

/// Reads a whole audio file as samples of type `T`.
///
/// The format is found from the file's first bytes, falling back to the extension.
/// WAV, FLAC, AIFF and Ogg Opus are supported, each with its feature enabled. Samples stored in
/// another format are converted with the scaling rules of
/// [`audio_samples::conversions`], so full scale stays full scale. Opus files read at the rate
/// they were written at, as the `opus` module explains.
///
/// ```no_run
/// use audio_samples::AudioSamples;
///
/// let audio: AudioSamples<'static, f32> = audio_samples_io::read("input.wav")?;
/// println!("{} Hz, {} channels", audio.sample_rate(), audio.num_channels());
/// # Ok::<(), audio_samples_io::AudioIOError>(())
/// ```
///
/// # Errors
///
/// An I/O error, a file that does not parse, an encoding that is not supported, or a
/// format whose feature is not enabled.
pub fn read<P, T>(fp: P) -> AudioIOResult<AudioSamples<'static, T>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to read WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                #[cfg(all(any(unix, windows), target_endian = "little"))]
                if let Some(samples) = crate::wav::wav_file::read_direct::<T>(path) {
                    return Ok(samples);
                }
                let wav_file = WavFile::open_with_options(path, OpenOptions::default())?;
                let samples = wav_file.read::<T>()?;
                Ok(samples.into_owned())
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to read FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                use crate::flac::FlacFile;
                use crate::traits::{AudioFile, AudioFileRead};
                let flac_file = FlacFile::open_with_options(path, OpenOptions::default())?;
                let samples = flac_file.read::<T>()?;
                Ok(samples.into_owned())
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to read AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                let aiff_file = AiffFile::open_with_options(path, OpenOptions::default())?;
                let samples = aiff_file.read::<T>()?;
                Ok(samples.into_owned())
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to read Opus files",
            ));

            #[cfg(feature = "opus")]
            {
                let opus_file = OpusFile::open_with_options(path, OpenOptions::default())?;
                let samples = opus_file.read::<T>()?;
                Ok(samples.into_owned())
            }
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format: {other:?}"
        ))),
    }
}

/// Reads a whole audio file as samples of type `T` and resamples it to `target_sr`.
///
/// The same as [`read()`] followed by [`resample`]. `quality` defaults to
/// [`ResamplingQuality::Fast`].
///
/// # Errors
///
/// The errors of [`read()`], and resampling errors as [`AudioIOError::AudioSamples`].
#[cfg(feature = "resampling")]
pub fn read_and_resample<P, T>(
    fp: P,
    target_sr: NonZeroU32,
    quality: Option<ResamplingQuality>,
) -> AudioIOResult<AudioSamples<'static, T>>
where
    P: AsRef<Path>,
    T: StandardSample,
{
    let signal = read(fp)?;
    resample::<T>(&signal, target_sr, quality.unwrap_or(ResamplingQuality::Fast)).map_err(AudioIOError::AudioSamples)
}

/// Open a WAV file for streaming reads.
///
/// Unlike `read()` which loads the entire file, this opens the file for incremental reading,
/// parsing only the header initially. Returns a concrete [`StreamedWavFile`] for full API access.
///
/// For format-agnostic streaming use [`open_streamed_dyn`], which returns a trait object.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed;
/// use audio_samples_io::traits::AudioFileMetadata;
/// use audio_samples::{AudioSamples, nzu};
/// use std::num::NonZeroU32;
///
/// let mut streamed = open_streamed("large_file.wav")?;
/// let channels = NonZeroU32::new(streamed.num_channels() as u32).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("channels must be non-zero".to_string()))?;
/// let sample_rate = NonZeroU32::new(streamed.sample_rate()).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("sample_rate must be non-zero".to_string()))?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
///
/// while streamed.remaining_frames() > 0 {
///     let frames = streamed.read_frames_into(&mut buffer, nzu!(1024))?;
///     // Process frames...
/// }
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "wav")]
pub fn open_streamed<P>(fp: P) -> AudioIOResult<StreamedWavFile<BufReader<File>>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            let file = File::open(path)?;
            let plan = stream_plan(&file);
            // A standard buffered reader passes requests of its capacity and more straight through,
            // so the large buffer of the `StreamPlan` is used only where the plan never reads
            // straight into the caller's memory (off the disk on ext4 and xfs).
            let capacity = if plan.direct_min == usize::MAX {
                plan.buffer
            } else {
                8 * 1024
            };
            StreamedWavFile::new_with_len(BufReader::with_capacity(capacity, file), path.to_path_buf(), plan.len)
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for streaming: {other:?}"
        ))),
    }
}

/// Open any `Read + Seek` source for streaming WAV reads.
///
/// This allows streaming from any source implementing `Read + Seek`,
/// such as network streams with range request support, in-memory cursors,
/// or custom I/O implementations.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_reader;
/// use std::io::Cursor;
///
/// let wav_bytes: Vec<u8> = load_from_network();
/// let cursor = Cursor::new(wav_bytes);
/// let mut streamed = open_streamed_reader(cursor)?;
/// # fn load_from_network() -> Vec<u8> { vec![] }
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "wav")]
pub fn open_streamed_reader<R>(reader: R) -> AudioIOResult<wav::StreamedWavFile<R>>
where
    R: ReadSeek,
{
    wav::StreamedWavFile::new(reader)
}

/// Open a FLAC file for streaming reads.
///
/// Parses only the metadata header on construction and decodes frames on demand.
/// Returns a concrete [`StreamedFlacFile`] for full API access.
///
/// For format-agnostic streaming use [`open_streamed_dyn`], which returns a trait object.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_flac;
/// use audio_samples_io::traits::{AudioFileMetadata, AudioStreamRead, AudioStreamReader};
/// use audio_samples::{AudioSamples, nzu};
/// use std::num::NonZeroU32;
///
/// let mut streamed = open_streamed_flac("large_file.flac")?;
/// let channels = NonZeroU32::new(streamed.num_channels() as u32).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("channels must be non-zero".to_string()))?;
/// let sample_rate = NonZeroU32::new(streamed.sample_rate()).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("sample_rate must be non-zero".to_string()))?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
///
/// while streamed.remaining_frames() > 0 {
///     let frames = streamed.read_frames_into(&mut buffer, nzu!(1024))?;
///     // Process frames...
/// }
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "flac")]
pub fn open_streamed_flac<P>(fp: P) -> AudioIOResult<StreamedFlacFile<BufReader<File>>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();
    match FileType::detect(path) {
        FileType::FLAC => {
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            StreamedFlacFile::new_with_path(reader, path.to_path_buf())
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for FLAC streaming: {other:?}"
        ))),
    }
}

/// Open any `Read + Seek` source for streaming FLAC reads.
///
/// This allows streaming from any source implementing `Read + Seek`,
/// such as in-memory cursors or custom I/O implementations.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_flac_reader;
/// use std::io::Cursor;
///
/// let flac_bytes: Vec<u8> = std::fs::read("audio.flac")?;
/// let cursor = Cursor::new(flac_bytes);
/// let mut streamed = open_streamed_flac_reader(cursor)?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "flac")]
pub fn open_streamed_flac_reader<R>(reader: R) -> AudioIOResult<flac::StreamedFlacFile<R>>
where
    R: ReadSeek,
{
    flac::StreamedFlacFile::new(reader)
}

/// Open an Ogg Opus file for streaming reads, with seeking.
///
/// Reads the headers and the last page, which gives the length, and decodes frames on demand.
/// Frames come out at the rate the audio was written at; see [`opus`] for more, and
/// [`open_streamed_opus_with_options`] to pick the rate.
///
/// # Errors
///
/// Returns an error if the file is not Ogg Opus, cannot be opened, or its headers are not valid.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_opus;
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// let mut stream = open_streamed_opus("speech.opus")?;
/// // The buffer's rate must match the stream's.
/// let rate = std::num::NonZeroU32::new(stream.sample_rate()).unwrap_or(sample_rate!(48_000));
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(960), rate);
/// while stream.read_frames_into(&mut buffer, nzu!(960))? > 0 {
///     // Process buffer...
/// }
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "opus")]
pub fn open_streamed_opus<P>(fp: P) -> AudioIOResult<opus::StreamedOpusFile<BufReader<File>>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();
    match FileType::detect(path) {
        FileType::Opus => {
            let reader = BufReader::new(File::open(path)?);
            opus::StreamedOpusFile::new_with_path(reader, path.to_path_buf())
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for Opus streaming: {other:?}"
        ))),
    }
}

/// As [`open_streamed_opus`], decoding at the rate `options` picks.
///
/// # Errors
///
/// As [`open_streamed_opus`], and an error if `options` names a rate Opus cannot decode to.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::{open_streamed_opus_with_options, opus::OpusReadOptions};
///
/// // 48 kHz frames, whatever rate the file was written at.
/// let options = OpusReadOptions { sample_rate: Some(48_000) };
/// let stream = open_streamed_opus_with_options("speech.opus", options)?;
/// assert_eq!(stream.sample_rate(), 48_000);
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "opus")]
pub fn open_streamed_opus_with_options<P>(
    fp: P,
    options: opus::OpusReadOptions,
) -> AudioIOResult<opus::StreamedOpusFile<BufReader<File>>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();
    match FileType::detect(path) {
        FileType::Opus => {
            let reader = BufReader::new(File::open(path)?);
            opus::StreamedOpusFile::with_options(reader, path.to_path_buf(), options)
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for Opus streaming: {other:?}"
        ))),
    }
}

/// Open any `Read + Seek` source, such as an in-memory cursor, for streaming Ogg Opus reads.
/// See [`open_streamed_opus`].
///
/// # Errors
///
/// Returns an error if the headers are not valid Ogg Opus or reading fails.
#[cfg(feature = "opus")]
pub fn open_streamed_opus_reader<R>(reader: R) -> AudioIOResult<opus::StreamedOpusFile<R>>
where
    R: ReadSeek,
{
    opus::StreamedOpusFile::new(reader)
}

/// As [`open_streamed_opus_reader`], decoding at the rate `options` picks.
///
/// # Errors
///
/// As [`open_streamed_opus_reader`], and an error if `options` names a rate Opus cannot decode
/// to.
#[cfg(feature = "opus")]
pub fn open_streamed_opus_reader_with_options<R>(
    reader: R,
    options: opus::OpusReadOptions,
) -> AudioIOResult<opus::StreamedOpusFile<R>>
where
    R: ReadSeek,
{
    opus::StreamedOpusFile::with_options(reader, std::path::PathBuf::new(), options)
}

/// Open a WAV, FLAC, AIFF or Ogg Opus file for streaming reads. The format is found from the
/// file's first bytes, falling back to the extension.
///
/// Returns a [`StreamedAudioReader`], which implements [`AudioStreamReader`] for position and
/// seeking and [`AudioStreamRead`](traits::AudioStreamRead) for decoding samples, so the same code
/// reads every format.
#[cfg_attr(feature = "wav", doc = r#" WAV files are opened as by [`open_streamed`]."#)]
///
/// # Errors
///
/// Returns an error if the extension is not a supported format, if the format's feature is not
/// enabled, or if the file cannot be opened or its header is not valid.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_any;
/// use audio_samples_io::traits::{AudioStreamRead, AudioStreamReader};
/// use audio_samples::{AudioSamples, nzu};
/// use std::num::NonZeroU32;
///
/// let mut stream = open_streamed_any("audio.aiff")?;
/// let channels = NonZeroU32::new(u32::from(AudioStreamReader::num_channels(&stream))).ok_or("no channels")?;
/// let sample_rate = NonZeroU32::new(AudioStreamReader::sample_rate(&stream)).ok_or("no sample rate")?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
/// while stream.read_frames_into(&mut buffer, nzu!(1024))? > 0 {
///     // Process buffer...
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub fn open_streamed_any<P>(fp: P) -> AudioIOResult<StreamedAudioReader<BufReader<File>>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled for WAV streaming",
            ));

            #[cfg(feature = "wav")]
            Ok(StreamedAudioReader::Wav(open_streamed(path)?))
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled for FLAC streaming",
            ));

            #[cfg(feature = "flac")]
            Ok(StreamedAudioReader::Flac(open_streamed_flac(path)?))
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled for AIFF streaming",
            ));

            #[cfg(feature = "aiff")]
            {
                let reader = BufReader::new(File::open(path)?);
                Ok(StreamedAudioReader::Aiff(aiff::StreamedAiffFile::new_with_path(
                    reader,
                    path.to_path_buf(),
                )?))
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled for Opus streaming",
            ));

            #[cfg(feature = "opus")]
            Ok(StreamedAudioReader::Opus(open_streamed_opus(path)?))
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for streaming: {other:?}"
        ))),
    }
}

/// Open an audio file for streaming reads, returning a trait object.
///
/// This function returns a `Box<dyn AudioStreamReader>`, which gives the position, the format
/// and seeking for any supported format. A trait object cannot decode samples, because
/// `read_frames_into` is generic over the sample type. To read samples from any format, use
#[cfg_attr(
    any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"),
    doc = r#" [`open_streamed_any`], which opens the same files as a [`StreamedAudioReader`]."#
)]
#[cfg_attr(
    not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
    doc = r#" `open_streamed_any` (requires a format feature)."#
)]
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::open_streamed_dyn;
/// use audio_samples_io::traits::AudioStreamReader;
///
/// fn process_any_stream(mut stream: Box<dyn AudioStreamReader>) -> Result<(), Box<dyn std::error::Error>> {
///     println!("channels={} sample_rate={} total_frames={}",
///         stream.num_channels(), stream.sample_rate(), stream.total_frames());
///     stream.seek_to_frame(1000)?;
///     Ok(())
/// }
///
/// let stream = open_streamed_dyn("audio.wav")?;
/// process_any_stream(stream);
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
pub fn open_streamed_dyn<P>(fp: P) -> AudioIOResult<Box<dyn AudioStreamReader>>
where
    P: AsRef<Path>,
{
    #[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
    {
        Ok(Box::new(open_streamed_any(fp)?))
    }

    #[cfg(not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")))]
    match FileType::detect(fp.as_ref()) {
        FileType::WAV | FileType::FLAC | FileType::AIFF | FileType::Opus => {
            Err(crate::error::AudioIOError::missing_feature(
                "the 'wav', 'flac', 'aiff' or 'opus' feature must be enabled for streaming",
            ))
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format for streaming: {other:?}"
        ))),
    }
}

/// Create a streaming writer to a file path, choosing WAV, FLAC, AIFF or Ogg Opus (`.opus`) from
/// the extension. Opus takes audio at 8, 12, 16, 24 or 48 kHz and always encodes from `f32`, whatever `T` is.
///
/// Returns a format-agnostic [`StreamedAudioWriter`]; for the concrete per-format writer
/// use
#[cfg_attr(feature = "wav", doc = r#" [`create_streamed_writer`] (WAV),"#)]
#[cfg_attr(
    not(feature = "wav"),
    doc = r#" `create_streamed_writer` (WAV, requires the `wav` feature),"#
)]
#[cfg_attr(feature = "flac", doc = r#" [`create_streamed_flac`] (FLAC)"#)]
#[cfg_attr(
    not(feature = "flac"),
    doc = r#" `create_streamed_flac` (FLAC, requires the `flac` feature)"#
)]
/// or
#[cfg_attr(feature = "aiff", doc = r#" [`create_streamed_aiff`] (AIFF)."#)]
#[cfg_attr(
    not(feature = "aiff"),
    doc = r#" `create_streamed_aiff` (AIFF, requires the `aiff` feature)."#
)]
///
/// The sample type is inferred from the generic parameter `T`. Use the turbofish
/// syntax when the type cannot be inferred: `create_streamed::<f32>(...)`.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::create_streamed;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// let mut writer = create_streamed::<_, f32>("output.wav", 2, 44100)?;
///
/// let sr = sample_rate!(44100);
/// let chunk = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(1024), sr);
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub fn create_streamed<P, T>(
    fp: P,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<StreamedAudioWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();
    let format = FileType::from_path(path);
    let file = fastio::open_for_streaming(path)?;
    // Chunks of this size or more go straight to the file; smaller ones are gathered.
    let writer = BufWriter::with_capacity(STREAMED_WRITE_BUFFER_BYTES, file);
    create_streamed_with::<_, T>(writer, channels, sample_rate, format)
}

/// Create a streaming writer to a file path with explicit [`WriteOptions`].
///
/// Identical to [`create_streamed`] (format chosen by extension) but lets you control the
/// write-buffer size.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::{create_streamed_with_options, WriteOptions};
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// // 1 MiB buffer for large streaming chunks.
/// let opts = WriteOptions { write_buf_capacity: 1024 * 1024 };
/// let mut writer = create_streamed_with_options::<_, f32>("output.wav", 2, 44100, opts)?;
///
/// let sr = sample_rate!(44100);
/// let chunk = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(8192), sr);
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub fn create_streamed_with_options<P, T>(
    fp: P,
    channels: u16,
    sample_rate: u32,
    opts: WriteOptions,
) -> AudioIOResult<StreamedAudioWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();
    let format = FileType::from_path(path);
    let file = fastio::open_for_streaming(path)?;
    let writer = BufWriter::with_capacity(opts.write_buf_capacity, file);
    create_streamed_with::<_, T>(writer, channels, sample_rate, format)
}

/// Create a streaming writer to any [`WriteSeek`] destination with an explicit format.
///
/// The format-agnostic, bring-your-own-writer counterpart of [`write_with`]: returns a
/// [`StreamedAudioWriter`] that encodes as WAV, FLAC, AIFF or Ogg Opus according to `format`.
/// The output sample type / bit depth is derived from `T`, except for Opus, which always
/// encodes from `f32` and takes audio at 8, 12, 16, 24 or 48 kHz.
///
/// ```no_run
/// use audio_samples_io::{create_streamed_with, types::FileType};
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, nzu, sample_rate};
/// use std::io::Cursor;
///
/// let mut buf = Vec::new();
/// let mut writer = create_streamed_with::<_, i16>(Cursor::new(&mut buf), 1, 44100, FileType::FLAC)?;
/// writer.write_frames(&AudioSamples::<i16>::zeros_mono(nzu!(1024), sample_rate!(44100)))?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub fn create_streamed_with<W, T>(
    writer: W,
    channels: u16,
    sample_rate: u32,
    format: FileType,
) -> AudioIOResult<StreamedAudioWriter<W>>
where
    W: WriteSeek,
    T: StandardSample + 'static,
{
    match format {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            {
                let _ = (writer, channels, sample_rate);
                Err(AudioIOError::missing_feature(
                    "'wav' feature must be enabled for WAV streaming writes",
                ))
            }
            #[cfg(feature = "wav")]
            {
                Ok(StreamedAudioWriter::Wav(wav_writer_for_type::<T, W>(
                    writer,
                    channels,
                    sample_rate,
                )?))
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            {
                let _ = (writer, channels, sample_rate);
                Err(AudioIOError::missing_feature(
                    "'flac' feature must be enabled for FLAC streaming writes",
                ))
            }
            #[cfg(feature = "flac")]
            {
                Ok(StreamedAudioWriter::Flac(flac_writer_for_type::<T, W>(
                    writer,
                    channels,
                    sample_rate,
                )?))
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            {
                let _ = (writer, channels, sample_rate);
                Err(AudioIOError::missing_feature(
                    "'aiff' feature must be enabled for AIFF streaming writes",
                ))
            }
            #[cfg(feature = "aiff")]
            {
                Ok(StreamedAudioWriter::Aiff(aiff::StreamedAiffWriter::new(
                    writer,
                    channels,
                    sample_rate,
                    validated_sample_type_of::<T>()?,
                )?))
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            {
                let _ = (writer, channels, sample_rate);
                Err(AudioIOError::missing_feature(
                    "'opus' feature must be enabled for Opus streaming writes",
                ))
            }
            #[cfg(feature = "opus")]
            {
                Ok(StreamedAudioWriter::Opus(opus::StreamedOpusWriter::new(
                    writer,
                    channels,
                    sample_rate,
                )?))
            }
        },
        other => Err(AudioIOError::unsupported_format(format!(
            "Unsupported output format for streaming write: {other:?}"
        ))),
    }
}

/// Create a streaming FLAC writer to a file path.
///
/// FLAC is a block-based codec, so this writer buffers each block and encodes it
/// incrementally as frames are written, using the same encoder as the bulk [`write`](fn@crate::write)
/// path. The STREAMINFO header's total sample count is back-patched on
/// [`finalize`](crate::traits::AudioStreamWriter::finalize), which is why a seekable
/// destination is required. The output bit depth is derived from `T` (16-bit for `i16`,
/// 24-bit otherwise), matching [`write`](fn@crate::write).
///
/// [`create_streamed`] returns the format-agnostic [`StreamedAudioWriter`]; this function returns
/// the concrete FLAC writer, as [`open_streamed_flac`] does for reading.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::create_streamed_flac;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// let mut writer = create_streamed_flac::<_, i16>("output.flac", 2, 44100)?;
///
/// let chunk = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "flac")]
pub fn create_streamed_flac<P, T>(
    fp: P,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<StreamedFlacWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();
    match FileType::from_path(path) {
        FileType::FLAC => {
            let file = fastio::open_for_streaming(path)?;
            let writer = BufWriter::with_capacity(STREAMED_WRITE_BUFFER_BYTES, file);
            flac_writer_for_type::<T, _>(writer, channels, sample_rate)
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported output format for streaming FLAC write: {other:?}"
        ))),
    }
}

/// Create a streaming FLAC writer to any [`WriteSeek`] destination (e.g. an in-memory
/// cursor). See [`create_streamed_flac`] for behaviour and bit-depth rules.
#[cfg(feature = "flac")]
pub fn create_streamed_flac_writer<W, T>(
    writer: W,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<StreamedFlacWriter<W>>
where
    W: WriteSeek,
    T: StandardSample + 'static,
{
    flac_writer_for_type::<T, W>(writer, channels, sample_rate)
}

/// Create a streaming AIFF writer to a file path.
///
/// The output sample type is `T`: integers are written as AIFF and floats as AIFF-C, as
/// [`write`](fn@crate::write) does. The header's sizes and frame count are filled in by
/// [`finalize`](crate::traits::AudioStreamWriter::finalize).
///
/// [`create_streamed`] returns the format-agnostic [`StreamedAudioWriter`]; this function returns
/// the concrete AIFF writer.
///
/// # Errors
///
/// Returns an error if the path does not have an AIFF extension, if `channels` or `sample_rate`
/// is zero, or if the file cannot be created.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::create_streamed_aiff;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// let mut writer = create_streamed_aiff::<_, i16>("output.aiff", 2, 44100)?;
/// let chunk = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "aiff")]
pub fn create_streamed_aiff<P, T>(
    fp: P,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<aiff::StreamedAiffWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();
    match FileType::from_path(path) {
        FileType::AIFF => {
            let file = fastio::open_for_streaming(path)?;
            let writer = BufWriter::with_capacity(STREAMED_WRITE_BUFFER_BYTES, file);
            create_streamed_aiff_writer::<_, T>(writer, channels, sample_rate)
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported output format for streaming AIFF write: {other:?}"
        ))),
    }
}

/// Create a streaming AIFF writer to any [`WriteSeek`] destination, such as an in-memory
/// cursor. See [`create_streamed_aiff`].
#[cfg(feature = "aiff")]
pub fn create_streamed_aiff_writer<W, T>(
    writer: W,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<aiff::StreamedAiffWriter<W>>
where
    W: WriteSeek,
    T: StandardSample + 'static,
{
    aiff::StreamedAiffWriter::new(writer, channels, sample_rate, validated_sample_type_of::<T>()?)
}

/// Create a streaming Ogg Opus writer to a file path, at 64 kb/s.
///
/// Opus takes audio at 8, 12, 16, 24 or 48 kHz with one or two channels; [`opus`] explains why. For another bit
/// rate, use [`StreamedOpusWriter::with_bitrate`].
///
/// # Errors
///
/// Returns an error if `sample_rate` is not 48 000, if `channels` is not 1 or 2, or if the file
/// cannot be created.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::create_streamed_opus;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// let mut writer = create_streamed_opus("out.opus", 2, 48_000)?;
/// let chunk = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(4800), sample_rate!(48_000));
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "opus")]
pub fn create_streamed_opus<P>(
    fp: P,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<opus::StreamedOpusWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
{
    let file = fastio::open_for_streaming(fp.as_ref())?;
    let writer = BufWriter::with_capacity(STREAMED_WRITE_BUFFER_BYTES, file);
    opus::StreamedOpusWriter::new(writer, channels, sample_rate)
}

/// Create a streaming Ogg Opus writer to any `Write` destination, at 64 kb/s. It needs no
/// `Seek`, so a pipe or socket works. See [`create_streamed_opus`].
///
/// # Errors
///
/// As [`create_streamed_opus`], without the file.
#[cfg(feature = "opus")]
pub fn create_streamed_opus_writer<W>(
    writer: W,
    channels: u16,
    sample_rate: u32,
) -> AudioIOResult<opus::StreamedOpusWriter<W>>
where
    W: Write,
{
    opus::StreamedOpusWriter::new(writer, channels, sample_rate)
}

/// Construct a [`StreamedFlacWriter`] for sample type `T` at the default compression level.
///
/// Shared by [`create_streamed_flac`] and [`create_streamed_flac_writer`].
#[cfg(feature = "flac")]
fn flac_writer_for_type<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedFlacWriter<W>>
where
    T: StandardSample + 'static,
    W: WriteSeek,
{
    let sample_type = validated_sample_type_of::<T>()?;
    StreamedFlacWriter::new(writer, channels, sample_rate, sample_type, CompressionLevel::default())
}

/// Create a streaming WAV writer to any `WriteSeek` destination.
///
/// The sample type is inferred from the generic parameter `T`. Allows streaming to
/// in-memory buffers, network streams, or any custom `WriteSeek` implementation.
#[cfg(feature = "wav")]
pub fn create_streamed_writer<W, T>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedWavWriter<W>>
where
    W: WriteSeek,
    T: StandardSample + 'static,
{
    wav_writer_for_type::<T, W>(writer, channels, sample_rate)
}

/// Dispatch to the appropriate `StreamedWavWriter` constructor based on `T`.
///
/// Shared by `create_streamed` and `create_streamed_writer` to avoid duplication.
#[cfg(feature = "wav")]
fn wav_writer_for_type<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedWavWriter<W>>
where
    T: StandardSample + 'static,
    W: WriteSeek,
{
    use audio_samples::I24;
    let type_id = TypeId::of::<T>();
    match type_id {
        id if id == TypeId::of::<u8>() => StreamedWavWriter::new_u8(writer, channels, sample_rate),
        id if id == TypeId::of::<i16>() => StreamedWavWriter::new_i16(writer, channels, sample_rate),
        id if id == TypeId::of::<I24>() => StreamedWavWriter::new_i24(writer, channels, sample_rate),
        id if id == TypeId::of::<i32>() => StreamedWavWriter::new_i32(writer, channels, sample_rate),
        id if id == TypeId::of::<f32>() => StreamedWavWriter::new_f32(writer, channels, sample_rate),
        id if id == TypeId::of::<f64>() => StreamedWavWriter::new_f64(writer, channels, sample_rate),
        _ => Err(AudioIOError::unsupported_format(format!(
            "No WAV encoding for sample type (TypeId: {type_id:?})"
        ))),
    }
}

/// Map a Rust sample type to its [`ValidatedSampleType`].
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff"))]
fn validated_sample_type_of<T>() -> AudioIOResult<ValidatedSampleType>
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
        Err(AudioIOError::unsupported_format(format!(
            "No encoding for sample type (TypeId: {id:?})"
        )))
    }
}

/// Create a non-seekable streaming WAV writer ([`WavSink`](crate::wav::WavSink)) over any
/// `Write` destination — stdout, a pipe, a socket, etc.
///
/// Because a `!Seek` sink cannot backpatch size fields, the header is written with final sizes
/// up front. Pass `total_frames = Some(n)` when the frame count is known (recommended; produces
/// a fully standard file and verifies the count on `finalize`), or `None` for an open-ended
/// stream (uses the `0xFFFFFFFF` streaming-size convention).
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::create_streamed_sink;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, nzu, sample_rate};
///
/// let stdout = std::io::stdout();
/// let mut sink = create_streamed_sink::<_, i16>(stdout.lock(), 1, 44100, Some(1024))?;
/// let audio = AudioSamples::<f32>::zeros_mono(nzu!(1024), sample_rate!(44100));
/// sink.write_frames(&audio)?;
/// sink.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "wav")]
pub fn create_streamed_sink<W, T>(
    writer: W,
    channels: u16,
    sample_rate: u32,
    total_frames: Option<usize>,
) -> AudioIOResult<wav::WavSink<W>>
where
    W: Write,
    T: StandardSample + 'static,
{
    let sample_type = validated_sample_type_of::<T>()?;
    wav::WavSink::new(writer, channels, sample_rate, sample_type, total_frames)
}

/// Opens an audio file as a [`AudioFile`] trait object, for format-independent access
/// to the file types.
///
/// [`read()`] and [`info()`] cover most uses. The format is found from the file's first
/// bytes, falling back to the extension; WAV, FLAC, AIFF and Ogg Opus are supported, each with its
/// feature enabled.
///
/// # Errors
///
/// An I/O error, a file that does not parse, or a format whose feature is not enabled.
pub fn open<P>(fp: P) -> AudioIOResult<Box<dyn AudioFile>>
where
    P: AsRef<Path>,
{
    let path = fp.as_ref();

    match FileType::detect(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to open WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                let wav_file = WavFile::open_with_options(path, OpenOptions::default())?;
                Ok(Box::new(wav_file))
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to open FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                use crate::flac::FlacFile;
                use crate::traits::AudioFile;
                let flac_file = FlacFile::open_with_options(path, OpenOptions::default())?;
                Ok(Box::new(flac_file))
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to open AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                let aiff_file = AiffFile::open_with_options(path, OpenOptions::default())?;
                Ok(Box::new(aiff_file))
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to open Opus files",
            ));

            #[cfg(feature = "opus")]
            {
                let opus_file = OpusFile::open_with_options(path, OpenOptions::default())?;
                Ok(Box::new(opus_file))
            }
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported file format: {other:?}"
        ))),
    }
}

/// Writes audio to a file, in the format named by the file's extension (`.wav`,
/// `.flac`, `.aif`/`.aiff`, `.opus`).
///
/// WAV and AIFF store the samples in the audio's own sample type; FLAC stores 16-bit
/// samples for `i16` audio and 24-bit samples otherwise. To store another sample type,
/// use [`write_as`]. Opus encodes at 64 kb/s and takes audio at 8, 12, 16, 24 or 48 kHz with one or two
/// channels; other audio is an error, not resampled. An existing file is replaced.
///
/// ```no_run
/// use std::time::Duration;
///
/// use audio_samples::{sample_rate, sine_wave};
///
/// let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
/// audio_samples_io::write("tone.flac", &tone)?;
/// # Ok::<(), audio_samples_io::AudioIOError>(())
/// ```
///
/// # Errors
///
/// An I/O error, an extension that names no supported format, or a format whose
/// feature is not enabled.
pub fn write<P, T>(fp: P, audio: &AudioSamples<T>) -> AudioIOResult<()>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    write_with_options(fp, audio, WriteOptions::default())
}

/// Write audio samples to a file with explicit [`WriteOptions`].
///
/// Identical to [`write`](fn@crate::write) but lets you control the write-buffer size:
///
/// ```no_run
/// use audio_samples_io::{write_with_options, WriteOptions};
/// use audio_samples::{AudioSamples, sine_wave, sample_rate};
/// use std::time::Duration;
///
/// let audio = sine_wave::<f32>(440.0, Duration::from_secs(60), sample_rate!(44100), 0.5)?;
///
/// // Batch small writes on a destination where each write is expensive.
/// write_with_options("long.wav", &audio, WriteOptions { write_buf_capacity: 1024 * 1024 })?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
pub fn write_with_options<P, T>(fp: P, audio: &AudioSamples<T>, opts: WriteOptions) -> AudioIOResult<()>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = fp.as_ref();
    // Every format is compiled out, so nothing reads the signal.
    #[cfg(not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")))]
    let _ = (audio, opts);

    match FileType::from_path(path) {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to write WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                let mut file = fastio::open_for_overwrite(path)?;
                crate::wav::wav_file::write_wav_file(&mut file, audio, opts, &crate::wav::WavMetadata::default())?;
                Ok(fastio::finish_overwrite(&mut file)?)
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to write FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                let mut file = fastio::open_for_overwrite(path)?;
                crate::flac::flac_file::write_flac_file::<T, T>(
                    &mut file,
                    opts.write_buf_capacity,
                    audio,
                    CompressionLevel::default(),
                    true,
                )?;
                Ok(fastio::finish_overwrite(&mut file)?)
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to write AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                let mut file = fastio::open_for_overwrite(path)?;
                let buf_writer = std::io::BufWriter::with_capacity(opts.write_buf_capacity, &mut file);
                crate::aiff::write_aiff(buf_writer, audio)?;
                Ok(fastio::finish_overwrite(&mut file)?)
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to write Opus files",
            ));

            #[cfg(feature = "opus")]
            {
                let mut file = fastio::open_for_overwrite(path)?;
                let buf_writer = std::io::BufWriter::with_capacity(opts.write_buf_capacity, &mut file);
                crate::opus::write_opus(buf_writer, audio, crate::opus::DEFAULT_BITRATE)?;
                Ok(fastio::finish_overwrite(&mut file)?)
            }
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported format: {other:?}"
        ))),
    }
}

/// Write audio to a file as samples of type `U`, converting each block as it is written.
///
/// The result is the same as `write_with_options(fp, &audio.to_format::<U>(), opts)`, but WAV and
/// FLAC make no copy of the signal, so memory use does not grow with its length.
///
/// ```no_run
/// use audio_samples_io::{write_as, WriteOptions};
/// use audio_samples::{sine_wave, sample_rate};
/// use std::time::Duration;
///
/// let audio = sine_wave::<f32>(440.0, Duration::from_secs(60), sample_rate!(44100), 0.5)?;
/// write_as::<i16, _, _>("long.flac", &audio, WriteOptions::default())?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
pub fn write_as<U, P, T>(fp: P, audio: &AudioSamples<T>, opts: WriteOptions) -> AudioIOResult<()>
where
    P: AsRef<Path>,
    T: StandardSample + ConvertTo<U> + ConvertFrom<U> + Sync + 'static,
    U: StandardSample + 'static,
{
    let path = fp.as_ref();
    match FileType::from_path(path) {
        #[cfg(feature = "wav")]
        FileType::WAV => {
            let mut file = fastio::open_for_overwrite(path)?;
            crate::wav::wav_file::write_wav_file_as::<T, U>(
                &mut file,
                audio,
                opts,
                &crate::wav::WavMetadata::default(),
            )?;
            Ok(fastio::finish_overwrite(&mut file)?)
        },
        #[cfg(feature = "flac")]
        FileType::FLAC => write_flac_file_as::<U, _, T>(path, audio, opts, CompressionLevel::default(), true),
        _ => write_with_options(path, &audio.to_format::<U>(), opts),
    }
}

/// Write a FLAC file of samples of type `U`, converting each block as it is encoded. With `md5`
/// false, STREAMINFO says the signature of the audio is unknown, as in
/// [`write_flac_without_md5`](crate::flac::write_flac_without_md5).
#[cfg(feature = "flac")]
pub fn write_flac_file_as<U, P, T>(
    fp: P,
    audio: &AudioSamples<T>,
    opts: WriteOptions,
    level: CompressionLevel,
    md5: bool,
) -> AudioIOResult<()>
where
    P: AsRef<Path>,
    T: StandardSample + ConvertTo<U> + 'static,
    U: StandardSample + 'static,
{
    let mut file = fastio::open_for_overwrite(fp.as_ref())?;
    crate::flac::flac_file::write_flac_file::<T, U>(&mut file, opts.write_buf_capacity, audio, level, md5)?;
    Ok(fastio::finish_overwrite(&mut file)?)
}

/// Write a WAV file with trailing metadata chunks (LIST/INFO tags, cue points).
///
/// Like [`write`](fn@crate::write), but also serialises the given [`WavMetadata`](crate::wav::WavMetadata) after
/// the audio data — letting you persist tags/markers that a plain read→write round-trip would
/// drop. WAV only.
///
/// ```no_run
/// use audio_samples_io::write_with_metadata;
/// use audio_samples_io::wav::WavMetadata;
/// use audio_samples_io::wav::list_info::InfoMetadata;
/// use audio_samples::{AudioSamples, sine_wave, sample_rate};
/// use std::time::Duration;
///
/// let audio = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
/// let mut meta = WavMetadata::default();
/// meta.info = Some(InfoMetadata { title: Some("My Track".into()), ..Default::default() });
/// write_with_metadata("tagged.wav", &audio, &meta)?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(feature = "wav")]
pub fn write_with_metadata<P, T>(
    fp: P,
    audio: &AudioSamples<T>,
    metadata: &crate::wav::WavMetadata,
) -> AudioIOResult<()>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let mut file = fastio::open_for_overwrite(fp.as_ref())?;
    crate::wav::wav_file::write_wav_file(&mut file, audio, WriteOptions::default(), metadata)?;
    Ok(fastio::finish_overwrite(&mut file)?)
}

/// Write a WAV file with trailing metadata to any `Write` destination (e.g. an in-memory buffer).
#[cfg(feature = "wav")]
pub fn write_with_metadata_to<T, W>(
    writer: W,
    audio: &AudioSamples<T>,
    metadata: &crate::wav::WavMetadata,
) -> AudioIOResult<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    crate::wav::wav_file::write_wav_with_metadata(writer, audio, WriteOptions::default(), metadata)
}

/// Write audio data to any `Write` destination with explicit format specification.
///
/// This function allows writing audio data to any destination implementing `Write`,
/// such as in-memory buffers, network streams, or custom I/O implementations.
/// Unlike `write()` which determines format from file extension, this function
/// requires an explicit format parameter.
///
/// # Arguments
///
/// * `writer` - The destination implementing `Write`
/// * `audio` - The audio samples to write
/// * `format` - The target audio format (WAV, FLAC, etc.)
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::{write_with, types::FileType};
/// use audio_samples::{AudioSamples, sine_wave, sample_rate};
/// use std::io::Cursor;
/// use std::time::Duration;
///
/// let audio = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
/// let mut buffer = Vec::new();
/// let cursor = Cursor::new(&mut buffer);
///
/// write_with(cursor, &audio, FileType::WAV)?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
pub fn write_with<T, W>(writer: W, audio: &AudioSamples<T>, format: FileType) -> AudioIOResult<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    write_with_writer_options(writer, audio, format, WriteOptions::default())
}

/// Write audio data to any `Write` destination with explicit format and [`WriteOptions`].
///
/// Identical to [`write_with`] but lets you control the write-buffer size.
pub fn write_with_writer_options<T, W>(
    writer: W,
    audio: &AudioSamples<T>,
    format: FileType,
    opts: WriteOptions,
) -> AudioIOResult<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    // Only the WAV writer takes options; with no format compiled in, nothing is written.
    #[cfg(not(feature = "wav"))]
    let _ = opts;
    #[cfg(not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")))]
    let _ = (writer, audio);

    match format {
        FileType::WAV => {
            #[cfg(not(feature = "wav"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'wav' feature must be enabled to write WAV files",
            ));

            #[cfg(feature = "wav")]
            {
                crate::wav::wav_file::write_wav(writer, audio, opts)
            }
        },
        FileType::FLAC => {
            #[cfg(not(feature = "flac"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'flac' feature must be enabled to write FLAC files",
            ));

            #[cfg(feature = "flac")]
            {
                crate::flac::write_flac(writer, audio, CompressionLevel::default())
            }
        },
        FileType::AIFF => {
            #[cfg(not(feature = "aiff"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'aiff' feature must be enabled to write AIFF files",
            ));

            #[cfg(feature = "aiff")]
            {
                crate::aiff::write_aiff(writer, audio)
            }
        },
        FileType::Opus => {
            #[cfg(not(feature = "opus"))]
            return Err(crate::error::AudioIOError::missing_feature(
                "'opus' feature must be enabled to write Opus files",
            ));

            #[cfg(feature = "opus")]
            {
                crate::opus::write_opus(writer, audio, crate::opus::DEFAULT_BITRATE)
            }
        },
        other => Err(crate::error::AudioIOError::unsupported_format(format!(
            "Unsupported format for write_with: {other:?}"
        ))),
    }
}

#[cfg(all(test, feature = "wav"))]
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
        assert_eq!(audio_info.file_type, FileType::WAV);
        assert!(audio_info.sample_rate.get() > 0, "Sample rate should be positive");
        assert!(audio_info.channels > 0, "Channel count should be positive");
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
    fn test_open_function() {
        let file_result = open("resources/test.wav");
        assert!(file_result.is_ok(), "Failed to open test WAV file");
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
        write_with(cursor, &sine_samples, FileType::WAV).expect("Failed to write with cursor");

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
        write_with(wav_cursor, &sine_samples, FileType::WAV).expect("Failed to write WAV format");

        // Verify WAV buffer has data and proper WAV header
        assert!(wav_buffer.len() > 44, "WAV buffer should contain header and data");
        assert_eq!(&wav_buffer[0..4], b"RIFF", "Should start with RIFF header");
        assert_eq!(&wav_buffer[8..12], b"WAVE", "Should contain WAVE identifier");

        // Test error for unsupported format
        let mut buffer = Vec::new();
        let cursor = Cursor::new(&mut buffer);
        let result = write_with(cursor, &sine_samples, FileType::MP3);
        assert!(result.is_err(), "Should return error for unsupported format");

        let error_msg = format!("{}", result.expect_err("Expected error"));
        assert!(
            error_msg.contains("Unsupported format"),
            "Error should mention unsupported format"
        );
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
                    assert_eq!(wav_info.bits_per_sample, 16, "Bits per sample should be 16 for i16");
                    assert_eq!(
                        wav_info.sample_type,
                        audio_samples::SampleType::I16,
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
                    assert_eq!(wav_info.bits_per_sample, 32, "Bits per sample should be 32 for f32");
                    assert_eq!(
                        wav_info.sample_type,
                        audio_samples::SampleType::F32,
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
        let result = write(std::env::temp_dir().join("test.mp3"), &sine_samples);
        assert!(result.is_err(), "Should fail for unsupported format");

        let error_msg = format!("{}", result.expect_err("Expected error"));
        assert!(
            error_msg.contains("Unsupported"),
            "Error should mention unsupported format"
        );
    }
}

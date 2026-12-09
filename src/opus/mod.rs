//! Ogg Opus files (`.opus`), through the `ruopus` codec.
//!
//! [`OpusFile`] reads a whole file and [`write_opus`] writes one. [`StreamedOpusFile`] reads a
//! file, or any `Read + Seek` source, a block at a time and can seek. [`StreamedOpusWriter`]
//! encodes a block of frames at a time to any `Write`.
//!
//! # Sample rate
//!
//! Writing takes audio at 8, 12, 16, 24 or 48 kHz ([`OPUS_INPUT_RATES`]). The encoder codes it
//! at that rate, with no resampling, and records the rate in the file header. Audio at any
//! other rate, such as 44.1 kHz, is refused with an error rather than resampled: resample it
//! first, for example with `audio_samples::resample`.
//!
//! Reading keeps the rate the audio was written at. The file header records that rate (its
//! input sample rate), and when it is 8, 12, 16, 24 or 48 kHz the file decodes at it, so a
//! file written from `n` frames at 16 kHz reads back as `n` frames at 16 kHz. When the header
//! records any other rate, the file decodes at 48 kHz, the rate Opus defines. Files from other
//! encoders often do this: they record 44.1 kHz for audio they resampled to 48 kHz before
//! encoding, or 0 for an unknown rate.
//!
//! [`OpusReadOptions::sample_rate`] picks the decode rate instead: 48 kHz, or any of the other
//! four rates, whatever the header says. [`OpusFile::open_with_read_options`],
//! [`StreamedOpusFile::with_options`] take it, and
//! [`ReadOptions::opus_rate`](crate::ReadOptions::opus_rate) gives it to the functions at the
//! crate root.
//!
//! [`info`](crate::info), the length of a file and every read use the decode rate: lengths
//! count frames at that rate, and the streamed reader's positions and seeks do too. The rate in
//! the header stays available as [`OpusFileInfo::input_sample_rate`].
//!
//! # Sample type
//!
//! Opus decodes to `f32`. A read as another type converts each sample with the scaling rules of
//! [`audio_samples::conversions`], as reads of the other formats do, so
//! [`AudioInfo::sample_type`](crate::AudioInfo::sample_type) reports `f32`. Writing converts
//! any sample type to `f32` before encoding.
//!
//! # Channels
//!
//! Reading supports every channel mapping, so files with more than two channels read. Writing
//! supports one or two channels.

pub(crate) mod backend;
pub mod opus_file;
pub mod streaming;
pub mod streaming_writer;

use std::io::Write;

use audio_samples::{AudioSamples, ConvertTo, traits::StandardSample};
use ruopus::ogg::{OggOpusEncodeOptions, OggOpusStreamDecoder, OggStreamError, OpusHead, OpusTags};

pub use opus_file::{OpusFile, OpusFileInfo};
pub use streaming::StreamedOpusFile;
pub use streaming_writer::StreamedOpusWriter;

use crate::error::{Error, Result};

/// The sample rate Opus defines: files whose header records a rate outside
/// [`OPUS_INPUT_RATES`] decode at it.
pub const OPUS_SAMPLE_RATE: u32 = 48_000;

/// The sample rates this crate encodes from and decodes to, in Hz.
pub const OPUS_INPUT_RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// The bit rate of [`write_opus`] and [`StreamedOpusWriter::new`]: 64 kb/s.
pub const DEFAULT_BITRATE: u32 = 64_000;

/// Frames decoded per step: 100 ms at 48 kHz, and longer at lower rates. Encoding takes the
/// same count of frames at 48 kHz and the same duration at lower rates.
const BLOCK_FRAMES: usize = 4_800;

/// Writes `audio` to `writer` as an Ogg Opus file at `bitrate` bits per second.
///
/// `audio` is coded at its own sample rate, which must be one of [`OPUS_INPUT_RATES`]. A read of
/// the file gives back that rate and exactly `audio`'s number of frames.
///
/// # Errors
///
/// Returns an error if `audio` is not at 8, 12, 16, 24 or 48 kHz (resample it first), if it
/// has more than two channels, or if writing fails.
pub fn write_opus<T, W>(writer: W, audio: &AudioSamples<'_, T>, bitrate: u32) -> Result<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    let rate = check_rate(audio.sample_rate().get())?;
    let channels = check_channels(audio.num_channels().get())?;
    let mut encoder =
        ruopus::ogg::OggOpusStreamEncoder::new(writer, usize::from(channels), &encode_options(bitrate, rate))
            .map_err(opus_error)?;
    let view = crate::types::channel_frame_view(audio);
    let frames = view.ncols();
    let mut pcm = Vec::with_capacity(BLOCK_FRAMES.min(frames) * usize::from(channels));
    let block = BLOCK_FRAMES * rate as usize / OPUS_SAMPLE_RATE as usize;
    let mut start = 0;
    while start < frames {
        let end = (start + block).min(frames);
        interleave_f32(view.slice(ndarray::s![.., start..end]), &mut pcm);
        encoder.write(&pcm).map_err(opus_error)?;
        start = end;
    }
    encoder.finish().map_err(opus_error)?;
    Ok(())
}

/// Replaces `out` with the samples of a `(channels, frames)` view, interleaved and converted
/// to `f32`.
pub(crate) fn interleave_f32<T>(view: ndarray::ArrayView2<'_, T>, out: &mut Vec<f32>)
where
    T: StandardSample,
{
    out.clear();
    for frame in view.columns() {
        out.extend(frame.iter().map(|&s| ConvertTo::<f32>::convert_to(s)));
    }
}

/// How to read an Ogg Opus file: the options of [`OpusFile::open_with_read_options`],
/// [`OpusFile::from_bytes_with_options`] and [`StreamedOpusFile::with_options`].
///
/// # Example
///
/// ```no_run
/// use audio_samples::AudioSamples;
/// use audio_samples_io::{opus::{OpusFile, OpusReadOptions}, traits::AudioFileRead};
///
/// // Decode at 48 kHz, whatever rate the file was written at.
/// let options = OpusReadOptions { sample_rate: Some(48_000) };
/// let file = OpusFile::open_with_read_options("speech.opus", options)?;
/// let audio: AudioSamples<'_, f32> = file.read()?;
/// assert_eq!(audio.sample_rate().get(), 48_000);
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpusReadOptions {
    /// The rate to decode at, in Hz: one of [`OPUS_INPUT_RATES`]. `None`, the default, uses the
    /// input rate in the file header when it is one of those rates, and 48 kHz otherwise.
    pub sample_rate: Option<u32>,
}

/// A decoder over `reader` at the rate `options` picks.
///
/// # Errors
///
/// Returns an error if `options` names a rate Opus cannot decode to, or the headers are not
/// valid Ogg Opus.
pub(crate) fn open_decoder<R>(reader: R, options: OpusReadOptions) -> Result<OggOpusStreamDecoder<R>>
where
    R: std::io::Read,
{
    match options.sample_rate {
        None => OggOpusStreamDecoder::at_input_rate(reader).map_err(opus_error),
        Some(rate) if OPUS_INPUT_RATES.contains(&rate) => {
            OggOpusStreamDecoder::try_with_rate(reader, rate).map_err(opus_error)
        },
        Some(rate) => Err(Error::unsupported_format(format!(
            "Opus decodes to 8000, 12000, 16000, 24000 or 48000 Hz, not {rate} Hz"
        ))),
    }
}

/// Settings for the `ruopus` encoder at `bitrate`, for PCM at `input_sample_rate`.
fn encode_options(bitrate: u32, input_sample_rate: u32) -> OggOpusEncodeOptions {
    OggOpusEncodeOptions {
        bitrate,
        input_sample_rate,
        ..OggOpusEncodeOptions::default()
    }
}

/// Returns `sample_rate` if the encoder takes it, and otherwise an error naming the rates it
/// takes.
pub(crate) fn check_rate(sample_rate: u32) -> Result<u32> {
    if OPUS_INPUT_RATES.contains(&sample_rate) {
        return Ok(sample_rate);
    }
    Err(Error::unsupported_format(format!(
        "Opus writing takes audio at 8000, 12000, 16000, 24000 or 48000 Hz and this audio is {sample_rate} Hz; \
         resample it to one of those rates first"
    )))
}

/// Refuses channel counts the encoder does not support.
fn check_channels(channels: u32) -> Result<u16> {
    match channels {
        1 | 2 => Ok(channels as u16),
        _ => Err(Error::unsupported_format(format!(
            "Opus writing supports 1 or 2 channels; this audio has {channels}"
        ))),
    }
}

/// Converts a `ruopus` streaming error into this crate's error type.
pub(crate) fn opus_error(error: OggStreamError) -> Error {
    match error {
        OggStreamError::Io(e) => Error::Io(e),
        e @ OggStreamError::SeekOutOfRange { .. } => Error::seek_error(e.to_string()),
        e @ (OggStreamError::InvalidInput(_) | OggStreamError::Encode(_)) => {
            Error::unsupported(Some(crate::Format::Ogg), format!("Opus: {e}"))
        },
        e => Error::Malformed(Box::new(crate::error::Malformed {
            format: Some(crate::Format::Ogg),
            offset: None,
            what: format!("invalid Ogg Opus stream: {e}").into(),
            source: Some(Box::new(e)),
        })),
    }
}

/// The stream's length in frames, from its last granule position. A stream with no audio page
/// has none.
pub(crate) fn stream_frames<R>(decoder: &mut OggOpusStreamDecoder<R>) -> Result<usize>
where
    R: std::io::Read + std::io::Seek,
{
    let frames = decoder.duration().map_err(opus_error)?.unwrap_or(0);
    usize::try_from(frames)
        .map_err(|_| Error::corrupted_data_simple("Opus stream too long", format!("{frames} frames")))
}

/// Header information shared by [`OpusFile`] and [`StreamedOpusFile`].
pub(crate) fn file_info(head: &OpusHead, tags: &OpusTags) -> OpusFileInfo {
    OpusFileInfo {
        input_sample_rate: head.input_sample_rate,
        pre_skip: head.pre_skip,
        output_gain_q8: head.output_gain_q8,
        channel_mapping_family: match &head.channel_mapping {
            ruopus::ogg::ChannelMapping::Family0 => 0,
            ruopus::ogg::ChannelMapping::Table { family, .. } => *family,
        },
        vendor: String::from_utf8_lossy(&tags.vendor).into_owned(),
        comments: tags.comments_lossy().collect(),
    }
}

/// Decodes the next `frames` frames into a planar buffer (all of channel 0, then channel 1, and
/// so on), converting each sample to `T`. `scratch` holds the interleaved `f32` samples of one
/// step and is kept between calls.
///
/// # Errors
///
/// Returns an error if decoding fails or the stream ends first.
pub(crate) fn decode_planar<R, T>(
    decoder: &mut OggOpusStreamDecoder<R>,
    channels: usize,
    frames: usize,
    scratch: &mut Vec<f32>,
) -> Result<Vec<T>>
where
    R: std::io::Read,
    T: StandardSample,
{
    let mut planar = vec![T::default(); channels * frames];
    decode_planar_into(decoder, channels, scratch, &mut planar)?;
    Ok(planar)
}

/// [`decode_planar`] into `planar`, which holds `planar.len() / channels` frames.
///
/// # Errors
///
/// As [`decode_planar`]. The frames decoded before the error are in `planar`.
pub(crate) fn decode_planar_into<R, T>(
    decoder: &mut OggOpusStreamDecoder<R>,
    channels: usize,
    scratch: &mut Vec<f32>,
    planar: &mut [T],
) -> Result<()>
where
    R: std::io::Read,
    T: StandardSample,
{
    let frames = planar.len() / channels;
    scratch.resize(BLOCK_FRAMES.min(frames) * channels, 0.0);
    let mut done = 0;
    while done < frames {
        let want = (frames - done).min(BLOCK_FRAMES);
        let got = decoder
            .read_frames(&mut scratch[..want * channels])
            .map_err(opus_error)?
            // Held to what was asked, so the copy below stays inside `planar`.
            .min(want);
        if got == 0 {
            return Err(Error::corrupted_data_simple(
                "Opus stream ends early",
                format!("decoded {done} of the {frames} frames its granule positions give"),
            ));
        }
        for (f, frame) in scratch[..got * channels].chunks_exact(channels).enumerate() {
            for (c, &sample) in frame.iter().enumerate() {
                planar[c * frames + done + f] = T::convert_from(sample);
            }
        }
        done += got;
    }
    Ok(())
}

/// Builds `AudioSamples` at `sample_rate` from planar samples.
pub(crate) fn planar_to_audio<'a, T>(
    planar: Vec<T>,
    channels: usize,
    sample_rate: u32,
) -> Result<AudioSamples<'a, T>>
where
    T: StandardSample,
{
    let rate = std::num::NonZeroU32::new(sample_rate)
        .ok_or_else(|| Error::corrupted_data_simple("Invalid sample rate", "the decode rate is 0"))?;
    if channels == 1 {
        Ok(AudioSamples::new_mono(ndarray::Array1::from_vec(planar), rate)?)
    } else {
        let frames = planar.len() / channels;
        let data = ndarray::Array2::from_shape_vec((channels, frames), planar)
            .map_err(|e| Error::corrupted_data_simple("Array shape error", e.to_string()))?;
        Ok(AudioSamples::new_multi_channel(data, rate)?)
    }
}

/// The [`AudioInfo`](crate::AudioInfo) of an Ogg Opus stream read at `sample_rate`, `frames`
/// frames long where known.
pub(crate) fn audio_info(head: &OpusHead, sample_rate: u32, frames: Option<u64>) -> Result<crate::AudioInfo> {
    use crate::{AudioInfo, ChannelLayout, Codec, Format, FormatDetails, OpusDetails, ValidatedSampleType};
    let channels = std::num::NonZeroU32::new(u32::from(head.channel_count))
        .ok_or_else(|| Error::malformed(Some(Format::Ogg), "OpusHead gives no channels"))?;
    let sample_rate = std::num::NonZeroU32::new(sample_rate)
        .ok_or_else(|| Error::malformed(Some(Format::Ogg), "a decode rate of 0"))?;
    let mapping_family = match &head.channel_mapping {
        ruopus::ogg::ChannelMapping::Family0 => 0,
        ruopus::ogg::ChannelMapping::Table { family, .. } => *family,
    };
    Ok(AudioInfo {
        format: Format::Ogg,
        codec: Codec::Opus,
        sample_rate,
        channels,
        // Mapping family 1 orders more than two channels as Vorbis does, which is not mapped yet.
        channel_layout: if channels.get() <= 2 {
            ChannelLayout::default_for(channels.get())
        } else {
            None
        },
        frames,
        sample_type: ValidatedSampleType::F32,
        bits_per_sample: None,
        bitrate: None,
        details: FormatDetails::Opus(OpusDetails {
            pre_skip: head.pre_skip,
            input_sample_rate: head.input_sample_rate,
            output_gain: head.output_gain_q8,
            mapping_family,
        }),
    })
}

//! Ogg Opus files (`.opus`), through the `ruopus` codec.
//!
//! [`OpusFile`] reads a whole file and [`write_opus`] writes one. [`StreamedOpusFile`] reads a
//! file, or any `Read + Seek` source, a block at a time and can seek. [`StreamedOpusWriter`]
//! encodes a block of frames at a time to any `Write`.
//!
//! # Sample rate
//!
//! Opus always decodes at 48 kHz, so everything read from an Opus file is 48 kHz audio,
//! whatever rate the audio had before it was encoded. That original rate is kept in the file
//! header as information only; [`OpusFileInfo::input_sample_rate`] reports it.
//!
//! Writing takes 48 kHz audio only. Audio at any other rate is refused with an error rather
//! than resampled. Resample it to 48 kHz first, for example with `audio_samples::resample`.
//!
//! # Sample type
//!
//! Opus decodes to `f32`. A read as another type converts each sample with the scaling rules of
//! [`audio_samples::conversions`], as reads of the other formats do, so
//! [`sample_type`](crate::traits::AudioFileMetadata::sample_type) reports `f32`. Writing converts
//! any sample type to `f32` before encoding.
//!
//! # Channels
//!
//! Reading supports every channel mapping, so files with more than two channels read. Writing
//! supports one or two channels.

pub mod opus_file;
pub mod streaming;
pub mod streaming_writer;

use std::io::Write;

use audio_samples::{AudioSamples, ConvertTo, traits::StandardSample};
use ruopus::ogg::{OggOpusEncodeOptions, OggOpusStreamDecoder, OggStreamError, OpusHead, OpusTags};

pub use opus_file::{OpusFile, OpusFileInfo};
pub use streaming::StreamedOpusFile;
pub use streaming_writer::StreamedOpusWriter;

use crate::error::{AudioIOError, AudioIOResult};

/// The only sample rate Opus decodes to, and the only one this crate encodes from.
pub const OPUS_SAMPLE_RATE: u32 = 48_000;

/// The bit rate of [`write_opus`] and [`StreamedOpusWriter::new`]: 64 kb/s.
pub const DEFAULT_BITRATE: u32 = 64_000;

/// Frames decoded or encoded per step: 100 ms at 48 kHz.
const BLOCK_FRAMES: usize = 4_800;

/// Writes `audio` to `writer` as an Ogg Opus file at `bitrate` bits per second.
///
/// The file decodes back to exactly as many frames as `audio` has.
///
/// # Errors
///
/// Returns an error if `audio` is not at 48 kHz (resample it first), if it has more than two
/// channels, or if writing fails.
pub fn write_opus<T, W>(writer: W, audio: &AudioSamples<'_, T>, bitrate: u32) -> AudioIOResult<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    check_rate(audio.sample_rate().get())?;
    let channels = check_channels(audio.num_channels().get())?;
    let mut encoder = ruopus::ogg::OggOpusStreamEncoder::new(writer, usize::from(channels), &encode_options(bitrate))
        .map_err(opus_error)?;
    let view = crate::types::channel_frame_view(audio);
    let frames = view.ncols();
    let mut pcm = Vec::with_capacity(BLOCK_FRAMES.min(frames) * usize::from(channels));
    let mut start = 0;
    while start < frames {
        let end = (start + BLOCK_FRAMES).min(frames);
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

/// Settings for the `ruopus` encoder at `bitrate`.
fn encode_options(bitrate: u32) -> OggOpusEncodeOptions {
    OggOpusEncodeOptions {
        bitrate,
        input_sample_rate: OPUS_SAMPLE_RATE,
        ..OggOpusEncodeOptions::default()
    }
}

/// Refuses any sample rate but 48 kHz, naming the rate to resample to.
fn check_rate(sample_rate: u32) -> AudioIOResult<()> {
    if sample_rate == OPUS_SAMPLE_RATE {
        return Ok(());
    }
    Err(AudioIOError::unsupported_format(format!(
        "Opus writing takes 48000 Hz audio and this audio is {sample_rate} Hz; resample it to 48000 Hz first"
    )))
}

/// Refuses channel counts the encoder does not support.
fn check_channels(channels: u32) -> AudioIOResult<u16> {
    match channels {
        1 | 2 => Ok(channels as u16),
        _ => Err(AudioIOError::unsupported_format(format!(
            "Opus writing supports 1 or 2 channels; this audio has {channels}"
        ))),
    }
}

/// Converts a `ruopus` streaming error into this crate's error type.
pub(crate) fn opus_error(error: OggStreamError) -> AudioIOError {
    match error {
        OggStreamError::Io(e) => AudioIOError::Io(e),
        e @ OggStreamError::SeekOutOfRange { .. } => AudioIOError::SeekError(e.to_string()),
        e @ (OggStreamError::InvalidInput(_) | OggStreamError::Encode(_)) => {
            AudioIOError::unsupported_format(format!("Opus: {e}"))
        },
        e => AudioIOError::corrupted_data_simple("Invalid Ogg Opus stream", e.to_string()),
    }
}

/// The stream's length in frames, from its last granule position. A stream with no audio page
/// has none.
pub(crate) fn stream_frames<R>(decoder: &mut OggOpusStreamDecoder<R>) -> AudioIOResult<usize>
where
    R: std::io::Read + std::io::Seek,
{
    let frames = decoder.duration().map_err(opus_error)?.unwrap_or(0);
    usize::try_from(frames)
        .map_err(|_| AudioIOError::corrupted_data_simple("Opus stream too long", format!("{frames} frames")))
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
) -> AudioIOResult<Vec<T>>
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
) -> AudioIOResult<()>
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
            .map_err(opus_error)?;
        if got == 0 {
            return Err(AudioIOError::corrupted_data_simple(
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

/// Builds 48 kHz `AudioSamples` from planar samples.
pub(crate) fn planar_to_audio<'a, T>(planar: Vec<T>, channels: usize) -> AudioIOResult<AudioSamples<'a, T>>
where
    T: StandardSample,
{
    let rate = audio_samples::sample_rate!(48_000);
    if channels == 1 {
        Ok(AudioSamples::new_mono(ndarray::Array1::from_vec(planar), rate)?)
    } else {
        let frames = planar.len() / channels;
        let data = ndarray::Array2::from_shape_vec((channels, frames), planar)
            .map_err(|e| AudioIOError::corrupted_data_simple("Array shape error", e.to_string()))?;
        Ok(AudioSamples::new_multi_channel(data, rate)?)
    }
}

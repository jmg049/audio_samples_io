//! Whole-file Ogg Opus reading.

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    time::Duration,
};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruopus::ogg::OggOpusStreamDecoder;

use super::{OpusReadOptions, decode_planar, file_info, open_decoder, opus_error, planar_to_audio, stream_frames};
use crate::{
    error::{AudioIOError, AudioIOResult},
    traits::{AudioFile, AudioFileMetadata, AudioFileRead, AudioInfoMarker},
    types::{BaseAudioInfo, FileType, OpenOptions, ValidatedSampleType},
};

/// What an Ogg Opus file's headers say beyond the common [`BaseAudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusFileInfo {
    /// The sample rate of the audio before it was encoded, in Hz, or 0 if the file does not say.
    /// Reads use this rate when it is 8, 12, 16, 24 or 48 kHz, and 48 kHz otherwise, unless
    /// [`OpusReadOptions`] picks a rate; see the [module docs](super).
    pub input_sample_rate: u32,
    /// Samples at 48 kHz the decoder drops at the start of the stream.
    pub pre_skip: u16,
    /// Gain applied to the decoded audio, in units of 1/256 dB. Reads already include it.
    pub output_gain_q8: i16,
    /// Channel mapping family: 0 for mono and stereo, 1 for surround, 255 for unnamed channels.
    pub channel_mapping_family: u8,
    /// The encoder's name from the comment header.
    pub vendor: String,
    /// The `TAG=value` comments, such as `TITLE=...`.
    pub comments: Vec<String>,
}

impl AudioInfoMarker for OpusFileInfo {}

/// An Ogg Opus file, read into memory.
///
/// Reads give audio at the rate it was written at, or at the rate [`OpusReadOptions`] picks;
/// see the [module docs](super) for sample rate and type.
#[derive(Debug)]
pub struct OpusFile {
    data: Vec<u8>,
    file_path: PathBuf,
    channels: u16,
    /// The rate reads decode at.
    sample_rate: u32,
    num_frames: usize,
    info: OpusFileInfo,
}

impl OpusFile {
    /// Parses an Ogg Opus file held in memory, with the default [`OpusReadOptions`]. `file_path`
    /// is reported by [`file_path`](AudioFileMetadata::file_path) and need not exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the headers are not valid Ogg Opus.
    pub fn from_bytes(data: Vec<u8>, file_path: PathBuf) -> AudioIOResult<Self> {
        Self::from_bytes_with_options(data, file_path, OpusReadOptions::default())
    }

    /// As [`from_bytes`](Self::from_bytes), decoding at the rate `options` picks.
    ///
    /// # Errors
    ///
    /// Returns an error if `options` names a rate Opus cannot decode to, or the headers are not
    /// valid Ogg Opus.
    pub fn from_bytes_with_options(data: Vec<u8>, file_path: PathBuf, options: OpusReadOptions) -> AudioIOResult<Self> {
        let mut decoder = open_decoder(Cursor::new(data.as_slice()), options)?;
        let channels = u16::from(decoder.head().channel_count);
        let sample_rate = decoder.sample_rate();
        let num_frames = stream_frames(&mut decoder)?;
        let info = file_info(decoder.head(), decoder.tags());
        Ok(OpusFile {
            data,
            file_path,
            channels,
            sample_rate,
            num_frames,
            info,
        })
    }

    /// Reads the Ogg Opus file at `path` into memory, decoding at the rate `options` picks.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, `options` names a rate Opus cannot decode
    /// to, or the headers are not valid Ogg Opus.
    pub fn open_with_read_options<P: AsRef<Path>>(path: P, options: OpusReadOptions) -> AudioIOResult<Self> {
        let path = path.as_ref().to_path_buf();
        let data = std::fs::read(&path)?;
        Self::from_bytes_with_options(data, path, options)
    }

    /// The rate reads decode at, in Hz.
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The header information specific to Opus.
    pub const fn opus_info(&self) -> &OpusFileInfo {
        &self.info
    }
}

impl AudioFile for OpusFile {
    fn open_with_options<P: AsRef<Path>>(fp: P, _options: OpenOptions) -> AudioIOResult<Self> {
        Self::open_with_read_options(fp, OpusReadOptions::default())
    }

    fn len(&self) -> u64 {
        self.data.len() as u64
    }
}

impl AudioFileMetadata for OpusFile {
    fn open_metadata<P: AsRef<Path>>(path: P) -> AudioIOResult<Self> {
        <Self as AudioFile>::open_with_options(path, OpenOptions::default())
    }

    fn base_info(&self) -> AudioIOResult<BaseAudioInfo> {
        Ok(base_info(self.channels, self.num_frames, self.sample_rate))
    }

    fn specific_info(&self) -> impl AudioInfoMarker {
        self.info.clone()
    }

    fn file_type(&self) -> FileType {
        FileType::Opus
    }

    fn file_path(&self) -> &Path {
        &self.file_path
    }

    fn total_samples(&self) -> usize {
        self.num_frames * usize::from(self.channels)
    }

    fn duration(&self) -> AudioIOResult<Duration> {
        Ok(frames_duration(self.num_frames, self.sample_rate))
    }

    fn samples_per_channel(&self) -> AudioIOResult<usize> {
        Ok(self.num_frames)
    }

    fn sample_type(&self) -> ValidatedSampleType {
        ValidatedSampleType::F32
    }

    fn num_channels(&self) -> u16 {
        self.channels
    }
}

impl<'a> AudioFileRead<'a> for OpusFile {
    fn read<T>(&'a self) -> AudioIOResult<AudioSamples<'a, T>>
    where
        T: StandardSample + 'static,
    {
        if self.num_frames == 0 {
            return Err(AudioIOError::corrupted_data_simple(
                "Empty Opus file",
                "the file holds no audio",
            ));
        }
        let mut decoder = OggOpusStreamDecoder::try_with_rate(Cursor::new(self.data.as_slice()), self.sample_rate)
            .map_err(opus_error)?;
        let channels = usize::from(self.channels);
        let planar = decode_planar::<_, T>(&mut decoder, channels, self.num_frames, &mut Vec::new())?;
        planar_to_audio(planar, channels, self.sample_rate)
    }

    fn read_into<T>(&'a self, audio: &mut AudioSamples<'a, T>) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        crate::traits::check_read_buffer(audio, usize::from(self.channels), self.sample_rate)?;
        if audio.samples_per_channel().get() != self.num_frames {
            return Err(AudioIOError::corrupted_data_simple(
                "Sample count mismatch",
                format!(
                    "the Opus file has {} frames and the buffer {}",
                    self.num_frames,
                    audio.samples_per_channel()
                ),
            ));
        }
        let decoded = self.read::<T>()?;
        let samples = decoded
            .as_slice()
            .ok_or_else(|| {
                AudioIOError::corrupted_data_simple("Layout mismatch", "decoded samples are not contiguous")
            })?
            .to_vec();
        crate::traits::fill_planar(audio, samples, usize::from(self.channels))
    }
}

/// The common information of an Opus stream of `frames` frames of `channels` channels, as it
/// decodes: `f32` at `sample_rate`, one of the Opus rates.
pub(crate) fn base_info(channels: u16, frames: usize, sample_rate: u32) -> BaseAudioInfo {
    let block_align = channels * 4;
    BaseAudioInfo::new(
        std::num::NonZeroU32::new(sample_rate).unwrap_or(audio_samples::sample_rate!(48_000)),
        channels,
        32,
        4,
        sample_rate * u32::from(block_align),
        block_align,
        frames * usize::from(channels),
        frames_duration(frames, sample_rate),
        FileType::Opus,
        ValidatedSampleType::F32.into(),
    )
}

/// The duration of `frames` frames at `sample_rate`, one of the Opus rates.
pub(crate) fn frames_duration(frames: usize, sample_rate: u32) -> Duration {
    Duration::from_secs_f64(frames as f64 / f64::from(sample_rate.max(1)))
}

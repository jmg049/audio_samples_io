//! Whole-file Ogg Opus reading.

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    time::Duration,
};

use audio_samples::{AudioSamples, sample_rate, traits::StandardSample};
use ruopus::ogg::OggOpusStreamDecoder;

use super::{OPUS_SAMPLE_RATE, decode_planar, file_info, opus_error, planar_to_audio, stream_frames};
use crate::{
    error::{AudioIOError, AudioIOResult},
    traits::{AudioFile, AudioFileMetadata, AudioFileRead, AudioInfoMarker},
    types::{BaseAudioInfo, FileType, OpenOptions, ValidatedSampleType},
};

/// What an Ogg Opus file's headers say beyond the common [`BaseAudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusFileInfo {
    /// The sample rate of the audio before it was encoded, in Hz, or 0 if the file does not say.
    /// Information only: the file decodes at 48 kHz.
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
/// Reads give 48 kHz audio; see the [module docs](super) for sample rate and type.
#[derive(Debug)]
pub struct OpusFile {
    data: Vec<u8>,
    file_path: PathBuf,
    channels: u16,
    num_frames: usize,
    info: OpusFileInfo,
}

impl OpusFile {
    /// Parses an Ogg Opus file held in memory. `file_path` is reported by
    /// [`file_path`](AudioFileMetadata::file_path) and need not exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the headers are not valid Ogg Opus.
    pub fn from_bytes(data: Vec<u8>, file_path: PathBuf) -> AudioIOResult<Self> {
        let mut decoder = OggOpusStreamDecoder::new(Cursor::new(data.as_slice())).map_err(opus_error)?;
        let channels = u16::from(decoder.head().channel_count);
        let num_frames = stream_frames(&mut decoder)?;
        let info = file_info(decoder.head(), decoder.tags());
        Ok(OpusFile {
            data,
            file_path,
            channels,
            num_frames,
            info,
        })
    }

    /// The header information specific to Opus.
    pub const fn opus_info(&self) -> &OpusFileInfo {
        &self.info
    }
}

impl AudioFile for OpusFile {
    fn open_with_options<P: AsRef<Path>>(fp: P, _options: OpenOptions) -> AudioIOResult<Self> {
        let path = fp.as_ref().to_path_buf();
        let data = std::fs::read(&path)?;
        Self::from_bytes(data, path)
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
        Ok(base_info(self.channels, self.num_frames))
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
        Ok(frames_duration(self.num_frames))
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
        let mut decoder = OggOpusStreamDecoder::new(Cursor::new(self.data.as_slice())).map_err(opus_error)?;
        let channels = usize::from(self.channels);
        let planar = decode_planar::<_, T>(&mut decoder, channels, self.num_frames, &mut Vec::new())?;
        planar_to_audio(planar, channels)
    }

    fn read_into<T>(&'a self, audio: &mut AudioSamples<'a, T>) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        crate::traits::check_read_buffer(audio, usize::from(self.channels), OPUS_SAMPLE_RATE)?;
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
/// decodes: 48 kHz `f32`.
pub(crate) fn base_info(channels: u16, frames: usize) -> BaseAudioInfo {
    let block_align = channels * 4;
    BaseAudioInfo::new(
        sample_rate!(48_000),
        channels,
        32,
        4,
        OPUS_SAMPLE_RATE * u32::from(block_align),
        block_align,
        frames * usize::from(channels),
        frames_duration(frames),
        FileType::Opus,
        ValidatedSampleType::F32.into(),
    )
}

/// The duration of `frames` frames at 48 kHz.
pub(crate) fn frames_duration(frames: usize) -> Duration {
    Duration::from_secs_f64(frames as f64 / f64::from(OPUS_SAMPLE_RATE))
}

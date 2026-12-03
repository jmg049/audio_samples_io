//! Streamed Ogg Opus reading with seeking.

use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    time::Duration,
};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruopus::ogg::OggOpusStreamDecoder;

use super::{
    OpusFileInfo, OpusReadOptions, decode_planar, decode_planar_into, file_info, open_decoder, opus_error,
    opus_file::{base_info, frames_duration},
    stream_frames,
};
use crate::{
    ReadSeek,
    error::{AudioIOError, AudioIOResult},
    traits::{AudioFileMetadata, AudioInfoMarker, AudioStreamRead, AudioStreamReader},
    types::{BaseAudioInfo, FileType, ValidatedSampleType},
};

/// Reads an Ogg Opus stream a block of frames at a time, from a file or any `Read + Seek`
/// source.
///
/// It holds about one Ogg page of the input, so memory use does not depend on the length of
/// the stream. Frames come out at the rate the audio was written at, or at the rate
/// [`OpusReadOptions`] picks; see the [module docs](super). Positions, lengths and seeks count
/// frames at that rate.
///
/// [`seek_to_frame`](AudioStreamReader::seek_to_frame) lands on the exact frame. The decoder
/// starts again 80 ms before it, so the first samples after a seek can differ very slightly
/// from those of a read from the start. Reading the whole stream in order gives the same
/// samples as [`OpusFile`](super::OpusFile).
pub struct StreamedOpusFile<R>
where
    R: ReadSeek,
{
    /// Boxed: the decoder state is large, and this type sits in `StreamedAudioReader`.
    decoder: Box<OggOpusStreamDecoder<R>>,
    file_path: PathBuf,
    channels: u16,
    /// The rate frames decode at.
    sample_rate: u32,
    total_frames: usize,
    info: OpusFileInfo,
    /// Interleaved `f32` samples of one decoding step, kept between reads.
    scratch: Vec<f32>,
}

impl<R> std::fmt::Debug for StreamedOpusFile<R>
where
    R: ReadSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedOpusFile")
            .field("file_path", &self.file_path)
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("current_frame", &self.decoder.position())
            .field("total_frames", &self.total_frames)
            .finish_non_exhaustive()
    }
}

impl<R> StreamedOpusFile<R>
where
    R: ReadSeek,
{
    /// Reads the stream's headers and finds its length, which reads the last page. Uses the
    /// default [`OpusReadOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if the headers are not valid Ogg Opus or reading fails.
    pub fn new(reader: R) -> AudioIOResult<Self> {
        Self::new_with_path(reader, PathBuf::new())
    }

    /// As [`new`](Self::new), with the path that
    /// [`file_path`](AudioFileMetadata::file_path) reports.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn new_with_path(reader: R, file_path: PathBuf) -> AudioIOResult<Self> {
        Self::with_options(reader, file_path, OpusReadOptions::default())
    }

    /// As [`new_with_path`](Self::new_with_path), decoding at the rate `options` picks.
    ///
    /// # Errors
    ///
    /// Returns an error if `options` names a rate Opus cannot decode to, the headers are not
    /// valid Ogg Opus, or reading fails.
    pub fn with_options(reader: R, file_path: PathBuf, options: OpusReadOptions) -> AudioIOResult<Self> {
        let mut decoder: OggOpusStreamDecoder<R> = open_decoder(reader, options)?;
        let channels = u16::from(decoder.head().channel_count);
        let sample_rate = decoder.sample_rate();
        let total_frames = stream_frames(&mut decoder)?;
        let info = file_info(decoder.head(), decoder.tags());
        Ok(StreamedOpusFile {
            decoder: Box::new(decoder),
            file_path,
            channels,
            sample_rate,
            total_frames,
            info,
            scratch: Vec::new(),
        })
    }

    /// The header information specific to Opus.
    pub const fn opus_info(&self) -> &OpusFileInfo {
        &self.info
    }

    /// The rate frames decode at, in Hz.
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The frame the next read starts at.
    pub fn current_frame(&self) -> usize {
        usize::try_from(self.decoder.position()).unwrap_or(usize::MAX)
    }

    /// Frames left to read.
    pub fn remaining_frames(&self) -> usize {
        self.total_frames.saturating_sub(self.current_frame())
    }

    /// Moves to frame `frame`, so that the next read starts there.
    ///
    /// # Errors
    ///
    /// Returns an error if `frame` is past the end of the stream, or seeking fails.
    pub fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()> {
        if frame > self.total_frames {
            return Err(AudioIOError::SeekError(format!(
                "Frame {frame} is beyond end of file (total frames: {})",
                self.total_frames
            )));
        }
        self.decoder.seek(frame as u64).map_err(opus_error)
    }

    /// Decodes up to `frame_count` frames into `buffer`, converted to `T`, and returns how many
    /// it decoded: fewer at the end of the stream, and 0 once it has ended.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer's rate is not [`sample_rate`](Self::sample_rate) or it does
    /// not have the stream's channel count (the buffer and position are then unchanged), or if
    /// decoding fails.
    pub fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        let channels = usize::from(self.channels);
        crate::traits::check_read_buffer(buffer, channels, self.sample_rate)?;
        let frames = frame_count.get().min(self.remaining_frames());
        let Some(frames) = NonZeroUsize::new(frames) else {
            return Ok(0);
        };
        // Into the buffer's own memory where it can be.
        match crate::traits::planar_slice_for(buffer, frames) {
            Some(out) => decode_planar_into(&mut self.decoder, channels, &mut self.scratch, out)?,
            None => {
                let planar = decode_planar::<_, T>(&mut self.decoder, channels, frames.get(), &mut self.scratch)?;
                crate::traits::fill_planar(buffer, planar, channels)?;
            },
        }
        Ok(frames.get())
    }
}

impl<R> AudioFileMetadata for StreamedOpusFile<R>
where
    R: ReadSeek,
{
    fn open_metadata<P: AsRef<Path>>(_path: P) -> AudioIOResult<Self>
    where
        Self: Sized,
    {
        Err(AudioIOError::corrupted_data_simple(
            "StreamedOpusFile requires a reader",
            "Use open_streamed_opus() instead",
        ))
    }

    fn base_info(&self) -> AudioIOResult<BaseAudioInfo> {
        Ok(base_info(self.channels, self.total_frames, self.sample_rate))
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
        self.total_frames * usize::from(self.channels)
    }

    fn duration(&self) -> AudioIOResult<Duration> {
        Ok(frames_duration(self.total_frames, self.sample_rate))
    }

    fn samples_per_channel(&self) -> AudioIOResult<usize> {
        Ok(self.total_frames)
    }

    fn sample_type(&self) -> ValidatedSampleType {
        ValidatedSampleType::F32
    }

    fn num_channels(&self) -> u16 {
        self.channels
    }
}

impl<R> AudioStreamReader for StreamedOpusFile<R>
where
    R: ReadSeek,
{
    fn current_frame(&self) -> usize {
        StreamedOpusFile::current_frame(self)
    }

    fn remaining_frames(&self) -> usize {
        StreamedOpusFile::remaining_frames(self)
    }

    fn total_frames(&self) -> usize {
        self.total_frames
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Bytes of one decoded frame: four for each channel, as samples decode to `f32`.
    fn bytes_per_frame(&self) -> usize {
        usize::from(self.channels) * 4
    }

    fn num_channels(&self) -> u16 {
        self.channels
    }

    fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()> {
        StreamedOpusFile::seek_to_frame(self, frame)
    }

    fn reset(&mut self) -> AudioIOResult<()> {
        StreamedOpusFile::seek_to_frame(self, 0)
    }
}

impl<R> AudioStreamRead for StreamedOpusFile<R>
where
    R: ReadSeek,
{
    fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        StreamedOpusFile::read_frames_into(self, buffer, frame_count)
    }
}

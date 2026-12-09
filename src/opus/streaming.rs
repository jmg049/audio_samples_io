//! Streamed Ogg Opus reading with seeking.

use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruopus::ogg::OggOpusStreamDecoder;

use super::{
    OpusFileInfo, OpusReadOptions, decode_planar, decode_planar_into, file_info, open_decoder, opus_error,
    stream_frames,
};
use crate::{
    ReadSeek,
    error::{Error, Result},
};

/// Reads an Ogg Opus stream a block of frames at a time, from a file or any `Read + Seek`
/// source.
///
/// It holds about one Ogg page of the input, so memory use does not depend on the length of
/// the stream. Frames come out at the rate the audio was written at, or at the rate
/// [`OpusReadOptions`] picks; see the [module docs](super). Positions, lengths and seeks count
/// frames at that rate.
///
/// [`seek_to_frame`](Self::seek_to_frame) lands on the exact frame. The decoder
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
    /// What `AudioReader::info` reports.
    audio_info: crate::AudioInfo,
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
    pub fn new(reader: R) -> Result<Self> {
        Self::new_with_path(reader, PathBuf::new())
    }

    /// As [`new`](Self::new), with the path that
    /// [`file_path`](Self::file_path) reports.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn new_with_path(reader: R, file_path: PathBuf) -> Result<Self> {
        Self::with_options(reader, file_path, OpusReadOptions::default())
    }

    /// As [`new_with_path`](Self::new_with_path), decoding at the rate `options` picks.
    ///
    /// # Errors
    ///
    /// Returns an error if `options` names a rate Opus cannot decode to, the headers are not
    /// valid Ogg Opus, or reading fails.
    pub fn with_options(reader: R, file_path: PathBuf, options: OpusReadOptions) -> Result<Self> {
        let mut decoder: OggOpusStreamDecoder<R> = open_decoder(reader, options)?;
        let channels = u16::from(decoder.head().channel_count);
        let sample_rate = decoder.sample_rate();
        let total_frames = stream_frames(&mut decoder)?;
        let info = file_info(decoder.head(), decoder.tags());
        let audio_info = crate::opus::audio_info(decoder.head(), sample_rate, Some(total_frames as u64))?;
        Ok(StreamedOpusFile {
            decoder: Box::new(decoder),
            file_path,
            channels,
            sample_rate,
            total_frames,
            info,
            audio_info,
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
    pub fn seek_to_frame(&mut self, frame: usize) -> Result<()> {
        if frame > self.total_frames {
            return Err(Error::seek_error(format!(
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
    ) -> Result<usize>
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

impl<R> StreamedOpusFile<R>
where
    R: ReadSeek,
{
    /// The path the file was opened from, as given to the constructor.
    pub fn file_path(&self) -> &Path {
        &self.file_path
    }
}

impl<R> StreamedOpusFile<R>
where
    R: ReadSeek,
{
}

crate::traits::impl_audio_reader!(StreamedOpusFile, audio_info);

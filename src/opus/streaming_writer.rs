//! Streamed Ogg Opus writing.

use std::io::Write;

use audio_samples::{AudioSamples, traits::StandardSample};
use ruopus::ogg::OggOpusStreamEncoder;

use super::{DEFAULT_BITRATE, check_channels, check_rate, encode_options, interleave_f32, opus_error};
use crate::{
    error::{AudioIOError, AudioIOResult},
    traits::{AudioStreamWrite, AudioStreamWriter},
};

/// Encodes audio to an Ogg Opus file a block of frames at a time, to any `Write`.
///
/// It needs no `Seek`, so it can write to a pipe or a socket. The headers are written when it
/// is made, each full Ogg page as soon as it fills, and the last page by
/// [`finalize`](AudioStreamWriter::finalize). The file decodes back to exactly the number of
/// frames written.
///
/// It takes audio at 8, 12, 16, 24 or 48 kHz with one or two channels, coded at that rate; see the [module docs](super).
/// [`flush`](AudioStreamWriter::flush) writes out any page bytes left from a failed write and
/// flushes the writer. It does not end the page being filled or encode a partial 20 ms frame,
/// so the file is the same whether or not flushes are made.
pub struct StreamedOpusWriter<W>
where
    W: Write,
{
    /// The encoder, until `finalize` takes it. Boxed: its state is large, and this type sits in
    /// `StreamedAudioWriter`.
    encoder: Option<Box<OggOpusStreamEncoder<W>>>,
    channels: u16,
    sample_rate: u32,
    frames_written: usize,
    /// Interleaved `f32` samples of the block being encoded, kept between writes.
    pcm: Vec<f32>,
}

impl<W> std::fmt::Debug for StreamedOpusWriter<W>
where
    W: Write,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedOpusWriter")
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("frames_written", &self.frames_written)
            .field("finalized", &self.encoder.is_none())
            .finish_non_exhaustive()
    }
}

impl<W> StreamedOpusWriter<W>
where
    W: Write,
{
    /// Makes a writer at 64 kb/s and writes the Ogg Opus headers.
    ///
    /// # Errors
    ///
    /// Returns an error if `sample_rate` is not 8000, 12000, 16000, 24000 or 48000 (resample first), if `channels` is not 1
    /// or 2, or if writing fails.
    pub fn new(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::with_bitrate(writer, channels, sample_rate, DEFAULT_BITRATE)
    }

    /// As [`new`](Self::new), at `bitrate` bits per second.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_bitrate(writer: W, channels: u16, sample_rate: u32, bitrate: u32) -> AudioIOResult<Self> {
        let sample_rate = check_rate(sample_rate)?;
        let channels = check_channels(u32::from(channels))?;
        let encoder = OggOpusStreamEncoder::new(writer, usize::from(channels), &encode_options(bitrate, sample_rate))
            .map_err(opus_error)?;
        Ok(StreamedOpusWriter {
            encoder: Some(Box::new(encoder)),
            channels,
            sample_rate,
            frames_written: 0,
            pcm: Vec::new(),
        })
    }
}

impl<W> AudioStreamWriter for StreamedOpusWriter<W>
where
    W: Write,
{
    /// Flushes the writer. After `finalize`, which flushes it, this does nothing.
    fn flush(&mut self) -> AudioIOResult<()> {
        match self.encoder.as_mut() {
            Some(encoder) => encoder.flush().map_err(opus_error),
            None => Ok(()),
        }
    }

    fn finalize(&mut self) -> AudioIOResult<()> {
        if let Some(encoder) = self.encoder.take() {
            encoder.finish().map_err(opus_error)?;
        }
        Ok(())
    }

    fn is_finalized(&self) -> bool {
        self.encoder.is_none()
    }

    fn frames_written(&self) -> usize {
        self.frames_written
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn num_channels(&self) -> u16 {
        self.channels
    }
}

impl<W> AudioStreamWrite for StreamedOpusWriter<W>
where
    W: Write,
{
    /// Encodes `samples`, which must have the writer's sample rate and channel count.
    fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        let Some(encoder) = self.encoder.as_mut() else {
            return Err(AudioIOError::corrupted_data_simple(
                "Cannot write to finalized stream",
                "Call write_frames before finalize()",
            ));
        };
        if samples.num_channels().get() != u32::from(self.channels) {
            return Err(AudioIOError::corrupted_data_simple(
                "Channel count mismatch",
                format!(
                    "Writer configured for {} channels, got {} channels",
                    self.channels,
                    samples.num_channels()
                ),
            ));
        }
        if samples.sample_rate().get() != self.sample_rate {
            return Err(AudioIOError::corrupted_data_simple(
                "Sample rate mismatch",
                format!(
                    "Writer configured for {} Hz, got {} Hz",
                    self.sample_rate,
                    samples.sample_rate()
                ),
            ));
        }
        interleave_f32(crate::types::channel_frame_view(samples), &mut self.pcm);
        encoder.write(&self.pcm).map_err(opus_error)?;
        let frames = samples.samples_per_channel().get();
        self.frames_written += frames;
        Ok(frames)
    }
}

impl<W> Drop for StreamedOpusWriter<W>
where
    W: Write,
{
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if self.encoder.is_some() && self.frames_written > 0 {
            eprintln!(
                "Warning: StreamedOpusWriter dropped without calling finalize(). \
                 The output file is missing its last frames."
            );
        }
    }
}

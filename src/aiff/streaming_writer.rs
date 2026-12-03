//! Streaming AIFF writer.
//!
//! [`StreamedAiffWriter`] writes the header when it is created and the samples as they arrive,
//! so a long recording never has to be held in memory. [`finalize`](AudioStreamWriter::finalize)
//! fills in the sizes and the frame count in the header.

use std::io::SeekFrom;

use audio_samples::{AudioSamples, StandardSample};

use crate::{
    WriteSeek,
    aiff::aiff_file::{AiffHeaderLayout, write_aiff_header, write_sample_be},
    error::{AudioIOError, AudioIOResult},
    traits::{AudioStreamWrite, AudioStreamWriter},
    types::{ValidatedSampleType, channel_frame_view},
};

/// Bytes gathered before each write to the destination.
const TILE_BYTES: usize = 8 * 1024;

/// A streaming AIFF writer that encodes audio frames as they are given.
///
/// Integer sample types are written as AIFF and floats as AIFF-C (`fl32` or `fl64`), as
/// [`write_aiff`](crate::aiff::write_aiff) does. The output sample type is set when the
/// writer is made, with [`new`](Self::new) or one of `new_u8`, `new_i16`, `new_i24`,
/// `new_i32`, `new_f32` and `new_f64`; samples given to
/// [`write_frames`](AudioStreamWrite::write_frames) are converted to it.
///
/// Call [`finalize`](AudioStreamWriter::finalize) when done, or the header keeps sizes of zero:
///
/// ```no_run
/// use audio_samples_io::aiff::StreamedAiffWriter;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
/// use std::fs::File;
/// use std::io::BufWriter;
///
/// let file = BufWriter::new(File::create("output.aiff")?);
/// let mut writer = StreamedAiffWriter::new_i16(file, 2, 44100)?;
/// let chunk = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(1024), sample_rate!(44100));
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[derive(Debug)]
pub struct StreamedAiffWriter<W>
where
    W: WriteSeek,
{
    writer: W,
    channels: u16,
    sample_rate: u32,
    sample_type: ValidatedSampleType,
    frames_written: usize,
    data_bytes_written: u64,
    /// Where the header starts in the destination.
    header_start: u64,
    /// Encoded samples waiting to be written; reused between calls.
    buf: Vec<u8>,
    finalized: bool,
}

impl<W> StreamedAiffWriter<W>
where
    W: WriteSeek,
{
    /// Create a writer of 8-bit samples (signed on disk, as AIFF stores them).
    pub fn new_u8(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::U8)
    }

    /// Create a writer of 16-bit samples.
    pub fn new_i16(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::I16)
    }

    /// Create a writer of 24-bit samples.
    pub fn new_i24(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::I24)
    }

    /// Create a writer of 32-bit integer samples.
    pub fn new_i32(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::I32)
    }

    /// Create a writer of 32-bit float samples (AIFF-C `fl32`).
    pub fn new_f32(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::F32)
    }

    /// Create a writer of 64-bit float samples (AIFF-C `fl64`).
    pub fn new_f64(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<Self> {
        Self::new(writer, channels, sample_rate, ValidatedSampleType::F64)
    }

    /// Create a writer of `sample_type` samples and write the header, with sizes of zero
    /// until [`finalize`](AudioStreamWriter::finalize).
    ///
    /// # Errors
    ///
    /// Returns an error if `channels` or `sample_rate` is zero, or if the header cannot be
    /// written.
    pub fn new(
        mut writer: W,
        channels: u16,
        sample_rate: u32,
        sample_type: ValidatedSampleType,
    ) -> AudioIOResult<Self> {
        if channels == 0 {
            return Err(AudioIOError::corrupted_data_simple(
                "Invalid channel count",
                "Channel count must be at least 1",
            ));
        }
        if sample_rate == 0 {
            return Err(AudioIOError::corrupted_data_simple(
                "Invalid sample rate",
                "Sample rate must be at least 1 Hz",
            ));
        }
        let header_start = writer.stream_position()?;
        write_aiff_header(&mut writer, channels, 0, sample_rate, sample_type, 0)?;
        Ok(Self {
            writer,
            channels,
            sample_rate,
            sample_type,
            frames_written: 0,
            data_bytes_written: 0,
            header_start,
            buf: Vec::new(),
            finalized: false,
        })
    }

    /// The sample type written to the file.
    pub const fn target_sample_type(&self) -> ValidatedSampleType {
        self.sample_type
    }
}

impl<W> AudioStreamWriter for StreamedAiffWriter<W>
where
    W: WriteSeek,
{
    fn flush(&mut self) -> AudioIOResult<()> {
        self.writer.flush()?;
        Ok(())
    }

    fn finalize(&mut self) -> AudioIOResult<()> {
        if self.finalized {
            return Ok(());
        }
        let layout = AiffHeaderLayout::new(self.sample_type);
        let pad = self.data_bytes_written & 1;
        let form_size = layout.len - 8 + self.data_bytes_written + pad;
        let ssnd_size = 8 + self.data_bytes_written;
        let frames = u32::try_from(self.frames_written).ok();
        let (Some(frames), true) = (frames, form_size <= u64::from(u32::MAX)) else {
            return Err(AudioIOError::unsupported_format(format!(
                "An AIFF file holds at most 4 GiB and 2^32 - 1 frames; this one took {} bytes and {} frames",
                form_size + 8,
                self.frames_written
            )));
        };

        if pad == 1 {
            self.writer.write_all(&[0])?;
        }
        let end = self.writer.stream_position()?;
        for (offset, value) in [
            (layout.form_size, form_size as u32),
            (layout.frames, frames),
            (layout.ssnd_size, ssnd_size as u32),
        ] {
            self.writer.seek(SeekFrom::Start(self.header_start + offset))?;
            self.writer.write_all(&value.to_be_bytes())?;
        }
        self.writer.seek(SeekFrom::Start(end))?;
        self.writer.flush()?;
        self.finalized = true;
        Ok(())
    }

    fn is_finalized(&self) -> bool {
        self.finalized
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

impl<W> AudioStreamWrite for StreamedAiffWriter<W>
where
    W: WriteSeek,
{
    fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        if self.finalized {
            return Err(AudioIOError::corrupted_data_simple(
                "Cannot write to finalized stream",
                "Call write_frames before finalize()",
            ));
        }
        let channels = self.channels as usize;
        if samples.num_channels().get() as usize != channels {
            return Err(AudioIOError::corrupted_data_simple(
                "Channel count mismatch",
                format!(
                    "Writer configured for {} channels, got {} channels",
                    self.channels,
                    samples.num_channels()
                ),
            ));
        }

        let frames = samples.samples_per_channel().get();
        let view = channel_frame_view(samples);
        self.buf.clear();
        for f in 0..frames {
            for c in 0..channels {
                write_sample_be(&mut self.buf, view[[c, f]], self.sample_type);
            }
            if self.buf.len() >= TILE_BYTES {
                self.writer.write_all(&self.buf)?;
                self.data_bytes_written += self.buf.len() as u64;
                self.buf.clear();
            }
        }
        self.writer.write_all(&self.buf)?;
        self.data_bytes_written += self.buf.len() as u64;
        self.frames_written += frames;
        Ok(frames)
    }
}

/// A writer dropped without [`finalize`](AudioStreamWriter::finalize) is not finalised here,
/// because finalising can fail and `drop` cannot report it. Debug builds print a warning.
impl<W> Drop for StreamedAiffWriter<W>
where
    W: WriteSeek,
{
    fn drop(&mut self) {
        if !self.finalized && self.frames_written > 0 {
            #[cfg(debug_assertions)]
            eprintln!(
                "Warning: StreamedAiffWriter dropped without calling finalize(). \
                 The output file has sizes of zero in its header."
            );
        }
    }
}

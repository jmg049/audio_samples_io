//! Streamed Ogg Vorbis reading with sample-exact seeking.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use audio_samples::{AudioSamples, traits::StandardSample};

use super::stream::VorbisStream;
use crate::error::Result;
use crate::{AudioInfo, ReadSeek};

/// Reads an Ogg Vorbis stream a block of frames at a time, from a file or any `Read + Seek`
/// source.
///
/// Opening reads the headers, the first audio page and the last 64 KiB of the stream, which give
/// the exact length; nothing is decoded until frames are asked for. Memory use does not depend on
/// the stream's length.
///
/// Lengths are gapless: the encoder's lead-in and padding are removed using the granule
/// positions of the first and last pages, so a file written from `n` frames reads back as `n`
/// frames. Chained streams (several Vorbis streams one after another) read as one, as long as
/// every link has the same rate and channel count. Other logical streams multiplexed in the file
/// (video, Skeleton) are skipped.
///
/// Channels come out in WAVE order (front left, front right, centre, LFE, back, side), converted
/// from Vorbis order, with the layout in [`AudioInfo::channel_layout`].
///
/// [`seek`](crate::AudioReader::seek) lands on the exact frame and gives the same samples a read
/// from the start would: it finds the page by bisection on granule positions, then decodes from
/// two long blocks earlier and discards up to the frame.
pub struct StreamedVorbisFile<R>
where
    R: ReadSeek,
{
    stream: Box<VorbisStream<R>>,
    file_path: PathBuf,
    info: AudioInfo,
}

impl<R> std::fmt::Debug for StreamedVorbisFile<R>
where
    R: ReadSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedVorbisFile")
            .field("file_path", &self.file_path)
            .field("info", &self.info)
            .field("position", &self.stream.position())
            .finish_non_exhaustive()
    }
}

impl<R> StreamedVorbisFile<R>
where
    R: ReadSeek,
{
    /// Opens the Ogg Vorbis stream that starts at the reader's position.
    ///
    /// # Errors
    ///
    /// An I/O error, a stream that is not Ogg Vorbis or whose headers are invalid, or a chained
    /// stream whose links differ in rate or channel count.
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
        let stream = VorbisStream::open(reader)?;
        let info = super::audio_info(&stream)?;
        Ok(StreamedVorbisFile {
            stream: Box::new(stream),
            file_path,
            info,
        })
    }

    /// The Vorbis comments of the link being read, as `(name, value)` pairs in file order. Names
    /// are as stored; Vorbis compares them without regard to case.
    pub fn comments(&self) -> impl Iterator<Item = (&str, &str)> {
        self.stream.headers().comments.fields()
    }

    /// The frame the next read starts at.
    pub fn current_frame(&self) -> u64 {
        self.stream.position()
    }

    /// Frames left to read.
    pub fn remaining_frames(&self) -> u64 {
        self.stream.total_frames().saturating_sub(self.stream.position())
    }

    /// Moves to frame `frame` (at most the length), so that the next read starts there.
    ///
    /// # Errors
    ///
    /// A frame past the end, or an I/O error.
    pub fn seek_to_frame(&mut self, frame: u64) -> Result<()> {
        self.stream.seek(frame)
    }

    /// Decodes up to `frame_count` frames into `buffer`, converted to `T`, and returns how many
    /// it decoded: fewer at the end of the stream, and 0 once it has ended.
    ///
    /// # Errors
    ///
    /// A buffer whose rate or channel count differs from the stream's (the buffer and position
    /// are then unchanged), or an I/O error.
    pub fn read_frames_into<T>(&mut self, buffer: &mut AudioSamples<'_, T>, frame_count: NonZeroUsize) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        let channels = self.stream.channels();
        crate::traits::check_read_buffer(buffer, channels, self.stream.sample_rate())?;
        let left = usize::try_from(self.remaining_frames()).unwrap_or(usize::MAX);
        let Some(frames) = NonZeroUsize::new(frame_count.get().min(left)) else {
            return Ok(0);
        };
        let got = match crate::traits::planar_slice_for(buffer, frames) {
            Some(out) => self.stream.read_planar(out)?,
            None => {
                let mut planar = vec![T::default(); channels * frames.get()];
                let got = self.stream.read_planar(&mut planar)?;
                compact_planar(&mut planar, channels, frames.get(), got);
                planar.truncate(channels * got);
                crate::traits::fill_planar(buffer, planar, channels)?;
                return Ok(got);
            },
        };
        // The stream ended early (a damaged file): keep what was decoded.
        if got < frames.get()
            && let Some(n) = NonZeroUsize::new(got)
        {
            buffer.resize_frames(n, T::default())?;
        }
        Ok(got)
    }
}

/// Moves the first `got` frames of each channel of a planar block of `frames` frames together,
/// so the block holds `got` frames.
fn compact_planar<T: Copy>(planar: &mut [T], channels: usize, frames: usize, got: usize) {
    for c in 1..channels {
        planar.copy_within(c * frames..c * frames + got, c * got);
    }
}

impl<R> StreamedVorbisFile<R>
where
    R: ReadSeek,
{
    #[cfg(feature = "numpy")]
    pub(crate) fn base_info(&self) -> Result<crate::types::BaseAudioInfo> {
        let channels = self.stream.channels() as u16;
        let block_align = channels * 4;
        Ok(crate::types::BaseAudioInfo::new(
            self.info.sample_rate,
            channels,
            32,
            4,
            self.info.sample_rate.get() * u32::from(block_align),
            block_align,
            self.total_samples(),
            self.info.duration().unwrap_or_default(),
            crate::Format::Ogg,
            crate::types::ValidatedSampleType::F32.into(),
        ))
    }

    /// The path the file was opened from, as given to the constructor.
    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    #[cfg(feature = "numpy")]
    pub(crate) fn total_samples(&self) -> usize {
        usize::try_from(self.stream.total_frames()).unwrap_or(usize::MAX) * self.stream.channels()
    }
}

impl<R> StreamedVorbisFile<R>
where
    R: ReadSeek,
{
}

impl<R> crate::traits::AudioReader for StreamedVorbisFile<R>
where
    R: ReadSeek,
{
    fn info(&self) -> &AudioInfo {
        &self.info
    }

    #[inline]
    fn position(&self) -> u64 {
        self.stream.position()
    }

    fn seek(&mut self, frame: u64) -> Result<()> {
        self.stream.seek(frame)
    }

    #[inline]
    fn read_into<T>(&mut self, buffer: &mut AudioSamples<'_, T>, frames: NonZeroUsize) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        StreamedVorbisFile::read_frames_into(self, buffer, frames)
    }
}

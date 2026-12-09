//! The traits behind the file types and streams.
//!
//! The free functions at the crate root cover most uses; these traits are for code
//! that works with the file types directly or with more than one format.
//!
//! - Whole files: [`AudioFile`] opens a file and [`AudioFileRead`] decodes it into
//!   `AudioSamples` at the sample type you choose.
//! - Streamed reading: [`AudioReader`] gives the position, the file's [`AudioInfo`](crate::AudioInfo)
//!   and seeking, and [`read_into`](AudioReader::read_into) decodes the next frames into a buffer
//!   you reuse.
//! - Streamed writing: [`AudioWriter`] encodes blocks of `AudioSamples` with
//!   [`write`](AudioWriter::write) and completes the file with [`finish`](AudioWriter::finish).
//!
//! The reading and writing traits are generic over the sample type, so they are not
//! object-safe; the `StreamedAudioReader` and `StreamedAudioWriter` enums hold any format.

use std::{num::NonZeroUsize, path::Path};

use audio_samples::{AudioSamples, traits::StandardSample};

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
use crate::error::Error;
use crate::error::Result;
use crate::types::OpenOptions;

/// A source of audio frames: every streamed reader, of every format, implements it.
///
/// Open one with `open_streamed_any` (any format) or a format's own
/// constructor. [`read_into`](AudioReader::read_into) decodes the next frames into a buffer you
/// allocate once and reuse, converting them to its sample type. The trait is generic over the
/// sample type and so is used through generics or the `StreamedAudioReader` enum, never as a
/// trait object.
///
/// ```no_run
/// use audio_samples::{AudioSamples, nzu};
/// use audio_samples_io::AudioReader;
///
/// let mut stream = audio_samples_io::open_streamed_any("speech.flac")?;
/// let info = stream.info().clone();
/// let mut block = AudioSamples::<f32>::zeros_multi(info.channels, nzu!(4096), info.sample_rate);
/// while stream.read_into(&mut block, nzu!(4096))? > 0 {
///     // Process `block`.
/// }
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
pub trait AudioReader {
    /// What the file holds. Its `frames` is `None` while the length is unknown, and is filled in
    /// once a read or seek reaches the end of a stream whose header left it out.
    fn info(&self) -> &crate::AudioInfo;

    /// The frame the next read starts at, from 0.
    fn position(&self) -> u64;

    /// Moves to `frame`, so that the next read starts there. The position is sample-accurate.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) for a frame past the end, and I/O or
    /// decoding errors; the position is then unchanged.
    fn seek(&mut self, frame: u64) -> crate::error::Result<()>;

    /// Decodes up to `frames` frames into `buffer` and returns how many it read, 0 at the end.
    ///
    /// The buffer's length becomes the number of frames read, and its memory is reused: it is
    /// only allocated when it grows past what it has held. The buffer must have the file's channel
    /// count and sample rate and keeps its layout (a mono buffer stays mono).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) for a buffer whose channels or rate
    /// differ from the file's (buffer and position are then unchanged), and I/O or decoding
    /// errors.
    fn read_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frames: NonZeroUsize,
    ) -> crate::error::Result<usize>
    where
        T: StandardSample + 'static;

    /// Frames left from the position, where the length is known.
    fn remaining(&self) -> Option<u64> {
        self.info().frames.map(|f| f.saturating_sub(self.position()))
    }
}

/// A destination for audio frames: every streamed writer, of every format, implements it.
///
/// Create one with `create_streamed` (format from the extension) or a
/// format's own constructor, [`write`](AudioWriter::write) blocks of frames, then call
/// [`finish`](AudioWriter::finish), which completes the file and gives back the destination. A
/// writer dropped without `finish` leaves the file incomplete (FLAC excepted, which finishes on
/// drop as well as it can).
///
/// ```no_run
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
/// use audio_samples_io::AudioWriter;
///
/// let mut writer = audio_samples_io::create_streamed::<_, f32>("out.wav", 2, 48_000)?;
/// let block = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(4800), sample_rate!(48_000));
/// writer.write(&block)?;
/// writer.finish()?;
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
pub trait AudioWriter {
    /// The destination, given back by [`finish`](AudioWriter::finish).
    type Inner;

    /// Encodes `audio`, which must have the writer's channel count and sample rate. Samples are
    /// converted to the type the writer stores.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) for audio of another layout or rate,
    /// and I/O or encoding errors.
    fn write<T>(&mut self, audio: &AudioSamples<'_, T>) -> crate::error::Result<()>
    where
        T: StandardSample + 'static;

    /// Frames written so far.
    fn frames_written(&self) -> u64;

    /// Passes what is buffered on to the destination, where the format allows it before the end.
    ///
    /// # Errors
    ///
    /// I/O errors.
    fn flush(&mut self) -> crate::error::Result<()>;

    /// Completes the file (sizes in the header, the last block, the end of the stream) and gives
    /// back the destination.
    ///
    /// # Errors
    ///
    /// I/O or encoding errors.
    fn finish(self) -> crate::error::Result<Self::Inner>;
}

pub trait AudioFile {
    fn open<P: AsRef<Path>>(fp: P) -> Result<Self>
    where
        Self: Sized,
    {
        AudioFile::open_with_options(fp, OpenOptions::default())
    }

    fn open_with_options<P: AsRef<Path>>(fp: P, options: OpenOptions) -> Result<Self>
    where
        Self: Sized;

    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Trait for reading audio samples from a file
///
/// ## Why not just implement std::io::Read?
///
/// The standard library's `Read` trait is designed for reading raw bytes, which while close to the use case of
/// audio_samples_io, does not directly map to reading audio samples of various types and formats, hence the need for a
/// more specific implementation
///
/// ## Generic Constraints
///
/// The trait does not impose any specific type constraints at the declaration level and instead uses generic
/// constraints on individual methods. This allows for greater flexibility in implementing the trait and avoids also
/// allows the WavFile struct to not have an associated generic type parameter, which complicates usage in terms of
/// forcing the user to specify a type parameter when opening a file even if they don't intend to read samples
/// immediately.
pub trait AudioFileRead<'a> {
    /// Decodes the whole file as samples of type `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the data cannot be decoded.
    fn read<T>(&'a self) -> Result<AudioSamples<'a, T>>
    where
        T: StandardSample + 'static;

    /// Decodes the whole file into `audio`, replacing its samples.
    ///
    /// `audio` must have the file's channel count, sample rate and length. It keeps its
    /// layout: a mono buffer stays mono and a multi-channel one stays multi-channel,
    /// including a one-channel buffer made with `zeros_multi`.
    ///
    /// # Errors
    ///
    /// Returns an error, and leaves `audio` unchanged, if its channel count, sample rate or
    /// length differs from the file's, or if the data cannot be decoded.
    fn read_into<T>(&'a self, audio: &mut AudioSamples<'a, T>) -> Result<()>
    where
        T: StandardSample + 'static;
}

/// Checks that `buffer` matches a file's channel count and sample rate before it is filled.
///
/// The buffer passed to [`AudioFileRead::read_into`] or
/// [`AudioReader::read_into`] must have the file's channel count and sample
/// rate; anything else is a parameter error and the buffer is left unchanged.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) fn check_read_buffer<T>(buffer: &AudioSamples<'_, T>, channels: usize, sample_rate: u32) -> Result<()>
where
    T: StandardSample,
{
    let parameter = |msg: String| Error::invalid_input(msg);
    if buffer.num_channels().get() as usize != channels {
        return Err(parameter(format!(
            "the buffer has {} channels and the file {channels}",
            buffer.num_channels()
        )));
    }
    if buffer.sample_rate().get() != sample_rate {
        return Err(parameter(format!(
            "the buffer's sample rate is {} Hz and the file's {sample_rate} Hz",
            buffer.sample_rate()
        )));
    }
    Ok(())
}

/// Replaces the contents of a read buffer with `planar` samples (all of channel 0, then
/// channel 1, and so on) of `channels` channels.
///
/// The buffer keeps its layout: a mono buffer stays mono, and a multi-channel buffer stays
/// multi-channel, including one with a single channel (from `zeros_multi` with one channel).
/// The caller has checked the channel count with [`check_read_buffer`].
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) fn fill_planar<T>(buffer: &mut AudioSamples<'_, T>, planar: Vec<T>, channels: usize) -> Result<()>
where
    T: StandardSample,
{
    if buffer.is_mono() {
        buffer.replace_with_mono(ndarray::Array1::from_vec(planar))?;
    } else {
        let frames = planar.len() / channels;
        let data = ndarray::Array2::from_shape_vec((channels, frames), planar)
            .map_err(|e| Error::corrupted_data_simple("Array shape error", e.to_string()))?;
        buffer.replace_with_multi(data)?;
    }
    Ok(())
}

/// Sets the read buffer's length to `frames` and returns its samples as one planar block
/// (`frames` samples of channel 0, then channel 1, and so on) to decode into. The buffer
/// keeps its memory, unless it has to grow past what it has.
///
/// Returns `None` when the samples cannot be written in place: interleaved storage, or
/// mutably borrowed samples that would have to grow. The caller then builds new samples and
/// passes them to [`fill_planar`]. The buffer's length may already have changed then.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) fn planar_slice_for<'b, T>(
    buffer: &'b mut AudioSamples<'_, T>,
    frames: std::num::NonZeroUsize,
) -> Option<&'b mut [T]>
where
    T: StandardSample,
{
    if buffer.samples_per_channel() != frames && buffer.resize_frames(frames, T::default()).is_err() {
        return None;
    }
    buffer.as_slice_mut()
}

/// [`fill_planar`] for interleaved samples (frame by frame), which are deinterleaved first
/// when there is more than one channel.
#[cfg(feature = "wav")]
pub(crate) fn fill_interleaved<T>(
    buffer: &mut AudioSamples<'_, T>,
    interleaved: non_empty_slice::NonEmptyVec<T>,
    channels: usize,
) -> Result<()>
where
    T: StandardSample,
{
    if channels == 1 {
        return fill_planar(buffer, interleaved.into_vec(), 1);
    }
    let num_channels = std::num::NonZeroU32::new(channels as u32)
        .ok_or_else(|| Error::corrupted_data_simple("Deinterleave failed", "zero channels"))?;
    let planar = audio_samples::simd_conversions::deinterleave_multi_vec(&interleaved, num_channels)
        .map_err(|e| Error::corrupted_data_simple("Deinterleave failed", e.to_string()))?;
    fill_planar(buffer, planar.into_vec(), channels)
}

/// Implements [`AudioReader`] for a streamed reader type through its `AudioStreamReader` and
/// `AudioStreamRead` implementations, with `$field` holding its [`AudioInfo`](crate::AudioInfo).
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
macro_rules! impl_audio_reader {
    ($ty:ident, $field:ident) => {
        impl<R> $crate::traits::AudioReader for $ty<R>
        where
            R: $crate::ReadSeek,
        {
            fn info(&self) -> &$crate::AudioInfo {
                &self.$field
            }

            #[inline]
            fn position(&self) -> u64 {
                self.current_frame() as u64
            }

            fn seek(&mut self, frame: u64) -> $crate::error::Result<()> {
                let frame = usize::try_from(frame)
                    .map_err(|_| $crate::Error::invalid_input(format!("frame {frame} is past the end")))?;
                self.seek_to_frame(frame)
            }

            #[inline]
            fn read_into<T>(
                &mut self,
                buffer: &mut audio_samples::AudioSamples<'_, T>,
                frames: std::num::NonZeroUsize,
            ) -> $crate::error::Result<usize>
            where
                T: audio_samples::traits::StandardSample + 'static,
            {
                self.read_frames_into(buffer, frames)
            }
        }
    };
}

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) use impl_audio_reader;

/// Implements [`AudioWriter`] for a streamed writer type through its `AudioStreamWriter` and
/// `AudioStreamWrite` implementations; `$this => $finish` gives back the destination.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
macro_rules! impl_audio_writer {
    ($ty:ident, $bound:path, $this:ident => $finish:expr) => {
        impl<W> $crate::traits::AudioWriter for $ty<W>
        where
            W: $bound,
        {
            type Inner = W;

            #[inline]
            fn write<T>(&mut self, audio: &audio_samples::AudioSamples<'_, T>) -> $crate::error::Result<()>
            where
                T: audio_samples::traits::StandardSample + 'static,
            {
                self.write_frames(audio).map(|_| ())
            }

            fn frames_written(&self) -> u64 {
                self.frame_count() as u64
            }

            fn flush(&mut self) -> $crate::error::Result<()> {
                self.flush_output()
            }

            fn finish(self) -> $crate::error::Result<W> {
                let $this = self;
                $finish
            }
        }
    };
}

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) use impl_audio_writer;

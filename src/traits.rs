//! The traits behind the file types and streams.
//!
//! The free functions at the crate root cover most uses; these traits are for code
//! that works with the file types directly or with more than one format.
//!
//! - Whole files: [`AudioFile`] opens a file, [`AudioFileMetadata`] describes it
//!   without decoding the samples, and [`AudioFileRead`] decodes it into
//!   `AudioSamples` at the sample type you choose.
//! - Streamed reading: [`AudioStreamReader`] gives the position, format and seeking,
//!   and can be used as a trait object; [`AudioStreamRead`] adds
//!   [`read_frames_into`](AudioStreamRead::read_frames_into), which decodes the next
//!   frames into a buffer you reuse.
//! - Streamed writing: [`AudioStreamWriter`] (flushing, finalising, counts) and
//!   [`AudioStreamWrite`], whose [`write_frames`](AudioStreamWrite::write_frames)
//!   encodes a block of `AudioSamples`.
//!
//! The reading and writing traits are generic over the sample type, so they are not
//! object-safe. The object-safe halves ([`AudioStreamReader`], [`AudioStreamWriter`])
//! work behind `Box<dyn ...>`.

use core::fmt::{Debug, Display};
use std::{num::NonZeroUsize, path::Path, time::Duration};

use audio_samples::{AudioSamples, ConvertFrom, ConvertTo, SampleType, traits::StandardSample};

use crate::{
    error::{AudioIOError, AudioIOResult},
    types::{AudioInfo, BaseAudioInfo, FileType, OpenOptions, ValidatedSampleType},
};

/// Marker trait for audio info structs
pub trait AudioInfoMarker {}

impl AudioInfoMarker for Box<dyn AudioInfoMarker + '_> {}

pub trait SpecificAudioInfo: Debug + Display + Send + Sync {
    /// Get the specific audio info as a trait object allocated on the heap
    fn specific_info(&self) -> impl AudioInfoMarker;
}

pub trait AudioFileMetadata {
    // CONSTRUCTORS (metadata-only)
    /// Open file for metadata operations only (no sample type needed)
    fn open_metadata<P: AsRef<Path>>(path: P) -> AudioIOResult<Self>
    where
        Self: Sized;

    // FILE INFO (no sample type needed)
    /// Get basic audio information from file headers
    fn base_info(&self) -> AudioIOResult<BaseAudioInfo>;
    /// Get format-specific audio information
    fn specific_info(&self) -> impl AudioInfoMarker;
    /// Get complete audio information (base + specific)
    fn info(&self) -> AudioIOResult<AudioInfo<impl AudioInfoMarker>> {
        let fp = self.file_path().to_path_buf();
        let base_info = self.base_info()?;
        let specific_info = self.specific_info();
        Ok(AudioInfo {
            fp,
            base_info,
            specific_info,
        })
    }
    /// Get the file format type
    fn file_type(&self) -> FileType;
    /// Get the file path
    fn file_path(&self) -> &Path;

    // SIZE INFO (no sample type needed)
    /// Get total number of samples in the file
    fn total_samples(&self) -> usize;
    /// Get duration of the audio
    fn duration(&self) -> AudioIOResult<Duration>;
    /// Get samples per channel
    fn samples_per_channel(&self) -> AudioIOResult<usize> {
        let base = self.base_info()?;
        if base.channels > 0 {
            Ok(self.total_samples() / base.channels as usize)
        } else {
            Err(AudioIOError::corrupted_data_simple(
                "Invalid channel count in audio file",
                base.channels.to_string(),
            ))
        }
    }

    /// Get the sample data type of the audio file
    /// SampleType should be validated during file opening
    fn sample_type(&self) -> ValidatedSampleType;

    /// Get the number of channels in the audio file
    fn num_channels(&self) -> u16;
}

pub trait AudioFile {
    fn open<P: AsRef<Path>>(fp: P) -> AudioIOResult<Self>
    where
        Self: Sized,
    {
        AudioFile::open_with_options(fp, OpenOptions::default())
    }

    fn open_with_options<P: AsRef<Path>>(fp: P, options: OpenOptions) -> AudioIOResult<Self>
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
    fn read<T>(&'a self) -> AudioIOResult<AudioSamples<'a, T>>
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
    fn read_into<T>(&'a self, audio: &mut AudioSamples<'a, T>) -> AudioIOResult<()>
    where
        T: StandardSample + 'static;
}

pub trait AudioFileWrite: AudioFile {
    /// Write audio samples to the file
    fn write<P, T>(&mut self, out_fp: P) -> AudioIOResult<()>
    where
        P: AsRef<Path>,
        T: StandardSample + 'static;
}

pub trait SupportsSampleTypes<const N: usize>: AudioFile {
    const SUPPORTED_SAMPLE_TYPES: [SampleType; N];

    fn supports_sample_type(sample_type: SampleType) -> bool {
        Self::SUPPORTED_SAMPLE_TYPES.contains(&sample_type)
    }
}

/// Base trait for streaming audio readers (object-safe).
///
/// This trait provides non-generic methods for position tracking and seeking,
/// enabling use as a trait object (`Box<dyn AudioStreamReader>`).
///
/// For reading actual audio data, see [`AudioStreamRead`] which extends this trait
/// with generic methods for type-safe sample conversion.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::traits::AudioStreamReader;
///
/// fn process_stream(stream: &mut dyn AudioStreamReader) -> Result<(), Box<dyn std::error::Error>> {
///     println!("Position: {}/{}", stream.current_frame(), stream.total_frames());
///     stream.seek_to_frame(1000)?;
///     stream.reset()?;
///     Ok(())
/// }
/// ```
pub trait AudioStreamReader {
    /// Get the current frame position (0-indexed).
    fn current_frame(&self) -> usize;

    /// Get the number of remaining frames from current position.
    fn remaining_frames(&self) -> usize;

    /// Get the total number of frames in the stream.
    fn total_frames(&self) -> usize;

    /// Get the sample rate in Hz.
    fn sample_rate(&self) -> u32;

    /// Get the number of bytes per frame (block align).
    fn bytes_per_frame(&self) -> usize;

    /// Get the number of channels in the stream.
    fn num_channels(&self) -> u16;

    /// Seek to a specific frame position.
    ///
    /// # Arguments
    ///
    /// * `frame` - The frame index to seek to (0-indexed)
    ///
    /// # Errors
    ///
    /// Returns an error if the frame is beyond the end of the stream or seek fails.
    fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()>;

    /// Reset to the beginning of the audio data.
    fn reset(&mut self) -> AudioIOResult<()>;
}

/// Trait for streaming audio reads with type conversion.
///
/// This trait extends [`AudioStreamReader`] with generic methods for reading
/// audio samples with automatic type conversion. Due to the generic type parameter,
/// this trait is NOT object-safe.
///
/// Types implementing this trait should also implement [`AudioFileMetadata`]
/// to provide access to audio format information.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::traits::{AudioStreamRead, AudioStreamReader, AudioFileMetadata};
/// use audio_samples::{AudioSamples, nzu};
/// use std::num::NonZeroU32;
///
/// fn read_all<S: AudioStreamRead + AudioFileMetadata>(stream: &mut S) -> Result<(), Box<dyn std::error::Error>> {
///     // `num_channels`/`sample_rate` are declared on more than one supertrait; qualify them.
///     let channels = NonZeroU32::new(AudioStreamReader::num_channels(stream) as u32).ok_or("channels must be non-zero")?;
///     let sample_rate = NonZeroU32::new(AudioStreamReader::sample_rate(stream)).ok_or("sample_rate must be non-zero")?;
///     let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
///
///     while stream.remaining_frames() > 0 {
///         let frames = stream.read_frames_into(&mut buffer, nzu!(1024))?;
///         // Process frames...
///     }
///     Ok(())
/// }
/// ```
pub trait AudioStreamRead: AudioStreamReader + AudioFileMetadata {
    /// Read frames into a pre-allocated `AudioSamples` buffer.
    ///
    /// This is the primary zero-allocation read method. After initial buffer
    /// allocation, repeated calls reuse the same memory.
    ///
    /// The buffer's length becomes the number of frames read. Samples are decoded into the
    /// buffer's own memory, also when the length changes, as for a short last read. Memory is
    /// only allocated when the buffer grows past what it has held, or when its samples cannot
    /// be written in place (interleaved storage, or borrowed samples that would have to grow).
    ///
    /// The buffer must have the stream's channel count and sample rate. It keeps its
    /// layout: a mono buffer stays mono and a multi-channel one stays multi-channel,
    /// so `zeros_multi(channels, block, sample_rate)` works for mono files too.
    ///
    /// # Arguments
    ///
    /// * `buffer` - Pre-allocated `AudioSamples` to fill with frame data
    /// * `frame_count` - Maximum number of frames to read
    ///
    /// # Returns
    ///
    /// The actual number of frames read (may be less at end of stream).
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer's channel count or sample rate differs from the
    /// stream's (the buffer and the stream position are then unchanged), or if reading
    /// fails or the data is corrupted.
    fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + ConvertTo<T> + ConvertFrom<T> + 'static;
}

// ============================================================================
// STREAMING WRITE TRAITS
// ============================================================================

/// Base trait for streaming audio writers (object-safe).
///
/// This trait provides non-generic methods for streaming write operations,
/// enabling use as a trait object (`Box<dyn AudioStreamWriter>`).
///
/// For writing actual audio data, see [`AudioStreamWrite`] which extends this
/// trait with generic methods for type-safe sample encoding.
///
/// # Finalization
///
/// Audio formats often require updating headers with final size information.
/// Call [`finalize()`](AudioStreamWriter::finalize) when done writing to ensure
/// the output is valid. The internal `finalized` flag prevents double-finalization.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::traits::AudioStreamWriter;
///
/// fn finish_stream(writer: &mut dyn AudioStreamWriter) -> Result<(), audio_samples_io::error::AudioIOError> {
///     writer.flush()?;
///     writer.finalize()?;
///     Ok(())
/// }
/// ```
pub trait AudioStreamWriter {
    /// Flush any buffered data to the underlying writer.
    ///
    /// This should be called periodically to ensure data is written,
    /// especially for long-running streaming operations.
    fn flush(&mut self) -> AudioIOResult<()>;

    /// Finalize the audio stream, updating headers with final size information.
    ///
    /// This method should be called exactly once when writing is complete.
    /// It updates format-specific headers (e.g., WAV RIFF/data chunk sizes)
    /// and flushes all remaining data.
    ///
    /// # Idempotency
    ///
    /// Implementations should track finalization state internally. Calling
    /// `finalize()` multiple times should succeed without re-writing headers.
    ///
    /// # Errors
    ///
    /// Returns an error if seeking to update headers fails, or if the
    /// underlying writer cannot be flushed.
    fn finalize(&mut self) -> AudioIOResult<()>;

    /// Check if the stream has been finalized.
    fn is_finalized(&self) -> bool;

    /// Get the number of frames written so far.
    fn frames_written(&self) -> usize;

    /// Get the sample rate this writer was configured with.
    fn sample_rate(&self) -> u32;

    /// Get the number of channels this writer was configured with.
    fn num_channels(&self) -> u16;
}

/// Trait for streaming audio writes with type conversion.
///
/// This trait extends [`AudioStreamWriter`] with generic methods for writing
/// audio samples. Due to the generic type parameter, this trait is NOT object-safe.
///
/// # Sample Type
///
/// Streaming writers are typically configured with a target sample type at
/// construction (e.g., `StreamedWavWriter::new_i16()`) for predictable output.
/// The `write_frames()` method converts from the input sample type to the
/// writer's configured output type.
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::AudioSamples;
///
/// fn write_audio<W: AudioStreamWrite>(
///     writer: &mut W,
///     audio: &AudioSamples<f32>,
/// ) -> Result<(), audio_samples_io::error::AudioIOError> {
///     writer.write_frames(audio)?;
///     writer.finalize()?;
///     Ok(())
/// }
/// ```
pub trait AudioStreamWrite: AudioStreamWriter {
    /// Write audio frames to the stream.
    ///
    /// Samples are converted from the input type `T` to the writer's configured
    /// output sample type. For multi-channel audio, the input should match the
    /// writer's channel configuration.
    ///
    /// # Arguments
    ///
    /// * `samples` - Audio samples to write
    ///
    /// # Returns
    ///
    /// The number of frames written.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The channel count doesn't match the writer's configuration
    /// - The underlying writer fails
    /// - The stream has already been finalized
    fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> AudioIOResult<usize>
    where
        T: StandardSample + ConvertTo<T> + ConvertFrom<T> + 'static;
}

/// Checks that `buffer` matches a file's channel count and sample rate before it is filled.
///
/// The buffer passed to [`AudioFileRead::read_into`] or
/// [`AudioStreamRead::read_frames_into`] must have the file's channel count and sample
/// rate; anything else is a parameter error and the buffer is left unchanged.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) fn check_read_buffer<T>(buffer: &AudioSamples<'_, T>, channels: usize, sample_rate: u32) -> AudioIOResult<()>
where
    T: StandardSample,
{
    let parameter = |msg: String| {
        AudioIOError::AudioSamples(audio_samples::AudioSampleError::Parameter(
            audio_samples::ParameterError::invalid_value("buffer", msg),
        ))
    };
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
pub(crate) fn fill_planar<T>(buffer: &mut AudioSamples<'_, T>, planar: Vec<T>, channels: usize) -> AudioIOResult<()>
where
    T: StandardSample,
{
    if buffer.is_mono() {
        buffer.replace_with_mono(ndarray::Array1::from_vec(planar))?;
    } else {
        let frames = planar.len() / channels;
        let data = ndarray::Array2::from_shape_vec((channels, frames), planar)
            .map_err(|e| AudioIOError::corrupted_data_simple("Array shape error", e.to_string()))?;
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
) -> AudioIOResult<()>
where
    T: StandardSample,
{
    if channels == 1 {
        return fill_planar(buffer, interleaved.into_vec(), 1);
    }
    let num_channels = std::num::NonZeroU32::new(channels as u32)
        .ok_or_else(|| AudioIOError::corrupted_data_simple("Deinterleave failed", "zero channels"))?;
    let planar = audio_samples::simd_conversions::deinterleave_multi_vec(&interleaved, num_channels)
        .map_err(|e| AudioIOError::corrupted_data_simple("Deinterleave failed", e.to_string()))?;
    fill_planar(buffer, planar.into_vec(), channels)
}

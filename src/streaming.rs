//! One streaming reader type and one streaming writer type for every format.
//!
//! [`StreamedAudioReader`] reads a WAV, FLAC, AIFF or Ogg Opus stream, and
//! [`open_streamed_any`](crate::open_streamed_any) opens one from a path, finding the format
//! from the file's first bytes. It implements [`AudioStreamReader`] and [`AudioStreamRead`], so it
//! can both seek and decode samples with
//! [`read_frames_into`](AudioStreamRead::read_frames_into).
//!
//! [`StreamedAudioWriter`] writes a file frame block by frame block, in WAV, FLAC, AIFF or Ogg
//! Opus, so code that streams audio out does not depend on the format. [`create_streamed`]
//! chooses the format from the file extension and
//! [`create_streamed_with`](crate::create_streamed_with) takes it explicitly. Each call to
//! [`write_frames`](AudioStreamWrite::write_frames) encodes one block, and
//! [`finalize`](AudioStreamWriter::finalize) completes the header.
//!
//! Both types are enums over the concrete readers and writers rather than trait objects,
//! because `read_frames_into` and `write_frames` are generic over the sample type, which
//! makes [`AudioStreamRead`] and [`AudioStreamWrite`] not object-safe.
//!
//! [`create_streamed`]: crate::create_streamed

use std::{num::NonZeroUsize, path::Path, time::Duration};

use audio_samples::{AudioSamples, ConvertFrom, ConvertTo, traits::StandardSample};

use crate::{
    ReadSeek,
    error::{AudioIOError, AudioIOResult},
    traits::{AudioFileMetadata, AudioInfoMarker, AudioStreamRead, AudioStreamReader},
    types::{BaseAudioInfo, FileType, ValidatedSampleType},
};
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
use crate::{
    WriteSeek,
    traits::{AudioStreamWrite, AudioStreamWriter},
};

/// A streaming audio reader that works the same for every format.
///
/// Returned by [`open_streamed_any`](crate::open_streamed_any). It implements
/// [`AudioStreamReader`], [`AudioStreamRead`] and [`AudioFileMetadata`], forwarding every
/// call to the wrapped WAV, FLAC, AIFF or Ogg Opus reader, so one code path reads any of them:
///
/// ```no_run
/// use audio_samples_io::open_streamed_any;
/// use audio_samples_io::traits::{AudioStreamRead, AudioStreamReader};
/// use audio_samples::{AudioSamples, nzu};
/// use std::num::NonZeroU32;
///
/// let mut stream = open_streamed_any("audio.flac")?;
/// let channels = NonZeroU32::new(u32::from(AudioStreamReader::num_channels(&stream))).ok_or("no channels")?;
/// let sample_rate = NonZeroU32::new(AudioStreamReader::sample_rate(&stream)).ok_or("no sample rate")?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
/// while stream.read_frames_into(&mut buffer, nzu!(1024))? > 0 {
///     // Process buffer...
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Any variant can be built directly from a reader of that format, such as
/// `StreamedAudioReader::Wav(StreamedWavFile::new(cursor)?)`.
#[non_exhaustive]
pub enum StreamedAudioReader<R>
where
    R: ReadSeek,
{
    /// A streamed WAV reader.
    #[cfg(feature = "wav")]
    Wav(crate::wav::StreamedWavFile<R>),
    /// A streamed FLAC reader.
    #[cfg(feature = "flac")]
    Flac(crate::flac::StreamedFlacFile<R>),
    /// A streamed AIFF reader.
    #[cfg(feature = "aiff")]
    Aiff(crate::aiff::StreamedAiffFile<R>),
    /// A streamed Ogg Opus reader.
    #[cfg(feature = "opus")]
    Opus(crate::opus::StreamedOpusFile<R>),
}

/// Runs `$body` with `$r` bound to the reader inside any variant of `StreamedAudioReader`.
macro_rules! each_reader {
    ($self:expr, $r:ident => $body:expr) => {
        match $self {
            #[cfg(feature = "wav")]
            StreamedAudioReader::Wav($r) => $body,
            #[cfg(feature = "flac")]
            StreamedAudioReader::Flac($r) => $body,
            #[cfg(feature = "aiff")]
            StreamedAudioReader::Aiff($r) => $body,
            #[cfg(feature = "opus")]
            StreamedAudioReader::Opus($r) => $body,
        }
    };
}

impl<R> std::fmt::Debug for StreamedAudioReader<R>
where
    R: ReadSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedAudioReader")
            .field("file_type", &self.file_type())
            .field("file_path", &self.file_path())
            .field("current_frame", &AudioStreamReader::current_frame(self))
            .field("total_frames", &AudioStreamReader::total_frames(self))
            .finish()
    }
}

impl<R> AudioStreamReader for StreamedAudioReader<R>
where
    R: ReadSeek,
{
    fn current_frame(&self) -> usize {
        each_reader!(self, r => AudioStreamReader::current_frame(r))
    }

    fn remaining_frames(&self) -> usize {
        each_reader!(self, r => AudioStreamReader::remaining_frames(r))
    }

    fn total_frames(&self) -> usize {
        each_reader!(self, r => AudioStreamReader::total_frames(r))
    }

    fn sample_rate(&self) -> u32 {
        each_reader!(self, r => AudioStreamReader::sample_rate(r))
    }

    fn bytes_per_frame(&self) -> usize {
        each_reader!(self, r => AudioStreamReader::bytes_per_frame(r))
    }

    fn num_channels(&self) -> u16 {
        each_reader!(self, r => AudioStreamReader::num_channels(r))
    }

    fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()> {
        each_reader!(self, r => AudioStreamReader::seek_to_frame(r, frame))
    }

    fn reset(&mut self) -> AudioIOResult<()> {
        each_reader!(self, r => AudioStreamReader::reset(r))
    }
}

impl<R> AudioStreamRead for StreamedAudioReader<R>
where
    R: ReadSeek,
{
    fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + ConvertTo<T> + ConvertFrom<T> + 'static,
    {
        each_reader!(self, r => AudioStreamRead::read_frames_into(r, buffer, frame_count))
    }
}

impl<R> AudioFileMetadata for StreamedAudioReader<R>
where
    R: ReadSeek,
{
    fn open_metadata<P: AsRef<Path>>(_path: P) -> AudioIOResult<Self>
    where
        Self: Sized,
    {
        Err(AudioIOError::corrupted_data_simple(
            "StreamedAudioReader requires a reader",
            "Use open_streamed_any() instead",
        ))
    }

    fn base_info(&self) -> AudioIOResult<BaseAudioInfo> {
        each_reader!(self, r => r.base_info())
    }

    /// The wrapped reader's own information, boxed because each format has its own type.
    fn specific_info(&self) -> impl AudioInfoMarker {
        let info: Box<dyn AudioInfoMarker + '_> = each_reader!(self, r => Box::new(r.specific_info()));
        info
    }

    fn file_type(&self) -> FileType {
        each_reader!(self, r => r.file_type())
    }

    fn file_path(&self) -> &Path {
        each_reader!(self, r => r.file_path())
    }

    fn total_samples(&self) -> usize {
        each_reader!(self, r => r.total_samples())
    }

    fn duration(&self) -> AudioIOResult<Duration> {
        each_reader!(self, r => r.duration())
    }

    fn sample_type(&self) -> ValidatedSampleType {
        each_reader!(self, r => AudioFileMetadata::sample_type(r))
    }

    fn num_channels(&self) -> u16 {
        each_reader!(self, r => AudioFileMetadata::num_channels(r))
    }
}

/// A streaming audio writer that is agnostic to the underlying file format.
///
/// Returned by [`create_streamed`](crate::create_streamed) and
/// [`create_streamed_with`](crate::create_streamed_with). It implements
/// [`AudioStreamWriter`] and [`AudioStreamWrite`], forwarding every call to the wrapped
/// WAV, FLAC, AIFF or Ogg Opus writer, so you can write format-independent code:
///
/// ```no_run
/// use audio_samples_io::create_streamed;
/// use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
///
/// // Same code path whether the extension is .wav, .flac or .aiff.
/// let mut writer = create_streamed::<_, i16>("out.flac", 2, 44100)?;
/// let chunk = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write_frames(&chunk)?;
/// writer.finalize()?;
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamedAudioWriter<W>
where
    W: WriteSeek,
{
    /// A streaming WAV writer.
    #[cfg(feature = "wav")]
    Wav(crate::wav::StreamedWavWriter<W>),
    /// A streaming FLAC writer.
    #[cfg(feature = "flac")]
    Flac(crate::flac::StreamedFlacWriter<W>),
    /// A streaming AIFF writer.
    #[cfg(feature = "aiff")]
    Aiff(crate::aiff::StreamedAiffWriter<W>),
    /// A streaming Ogg Opus writer.
    #[cfg(feature = "opus")]
    Opus(crate::opus::StreamedOpusWriter<W>),
}

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
impl<W> AudioStreamWriter for StreamedAudioWriter<W>
where
    W: WriteSeek,
{
    fn flush(&mut self) -> AudioIOResult<()> {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => w.flush(),
            #[cfg(feature = "flac")]
            Self::Flac(w) => w.flush(),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => w.flush(),
            #[cfg(feature = "opus")]
            Self::Opus(w) => w.flush(),
        }
    }

    fn finalize(&mut self) -> AudioIOResult<()> {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => w.finalize(),
            #[cfg(feature = "flac")]
            Self::Flac(w) => w.finalize(),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => w.finalize(),
            #[cfg(feature = "opus")]
            Self::Opus(w) => w.finalize(),
        }
    }

    fn is_finalized(&self) -> bool {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => w.is_finalized(),
            #[cfg(feature = "flac")]
            Self::Flac(w) => w.is_finalized(),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => w.is_finalized(),
            #[cfg(feature = "opus")]
            Self::Opus(w) => w.is_finalized(),
        }
    }

    fn frames_written(&self) -> usize {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => w.frames_written(),
            #[cfg(feature = "flac")]
            Self::Flac(w) => w.frames_written(),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => w.frames_written(),
            #[cfg(feature = "opus")]
            Self::Opus(w) => w.frames_written(),
        }
    }

    fn sample_rate(&self) -> u32 {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => AudioStreamWriter::sample_rate(w),
            #[cfg(feature = "flac")]
            Self::Flac(w) => AudioStreamWriter::sample_rate(w),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => AudioStreamWriter::sample_rate(w),
            #[cfg(feature = "opus")]
            Self::Opus(w) => AudioStreamWriter::sample_rate(w),
        }
    }

    fn num_channels(&self) -> u16 {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => AudioStreamWriter::num_channels(w),
            #[cfg(feature = "flac")]
            Self::Flac(w) => AudioStreamWriter::num_channels(w),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => AudioStreamWriter::num_channels(w),
            #[cfg(feature = "opus")]
            Self::Opus(w) => AudioStreamWriter::num_channels(w),
        }
    }
}

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
impl<W> AudioStreamWrite for StreamedAudioWriter<W>
where
    W: WriteSeek,
{
    fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        match self {
            #[cfg(feature = "wav")]
            Self::Wav(w) => w.write_frames(samples),
            #[cfg(feature = "flac")]
            Self::Flac(w) => w.write_frames(samples),
            #[cfg(feature = "aiff")]
            Self::Aiff(w) => w.write_frames(samples),
            #[cfg(feature = "opus")]
            Self::Opus(w) => w.write_frames(samples),
        }
    }
}

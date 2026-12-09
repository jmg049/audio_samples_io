//! One streaming reader type and one streaming writer type for every format.
//!
//! [`StreamedAudioReader`] reads a WAV, FLAC, AIFF or Ogg Opus stream, and
//! [`open_streamed_any`](crate::open_streamed_any) opens one from a path, finding the format
//! from the file's first bytes. It implements [`AudioReader`](crate::AudioReader), so it can
//! both seek and decode samples with [`read_into`](crate::AudioReader::read_into).
//!
//! [`StreamedAudioWriter`] writes a file frame block by frame block, in WAV, FLAC, AIFF or Ogg
//! Opus, so code that streams audio out does not depend on the format.
//! [`create_streamed`](crate::create_streamed) chooses the format from the file extension and
//! [`create_streamed_with`](crate::create_streamed_with) takes it explicitly. It implements
//! [`AudioWriter`](crate::AudioWriter): each call to [`write`](crate::AudioWriter::write) encodes
//! one block, and [`finish`](crate::AudioWriter::finish) completes the file.
//!
//! Both types are enums over the concrete readers and writers rather than trait objects,
//! because `read_into` and `write` are generic over the sample type, which makes
//! `AudioReader` and `AudioWriter` not object-safe.

use std::num::NonZeroUsize;

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::{ReadSeek, error::Result};
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
use crate::WriteSeek;

/// A streaming audio reader that works the same for every format.
///
/// Returned by [`open_streamed_any`](crate::open_streamed_any). It implements
/// [`AudioReader`](crate::AudioReader), forwarding every call to the wrapped reader, so one code
/// path reads any format:
///
/// ```no_run
/// use audio_samples::{AudioSamples, nzu};
/// use audio_samples_io::AudioReader;
///
/// let mut stream = audio_samples_io::open_streamed_any("audio.flac")?;
/// let info = stream.info().clone();
/// let mut buffer = AudioSamples::<f32>::zeros_multi(info.channels, nzu!(1024), info.sample_rate);
/// while stream.read_into(&mut buffer, nzu!(1024))? > 0 {
///     // Process buffer...
/// }
/// # Ok::<(), audio_samples_io::Error>(())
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
        use crate::traits::AudioReader;
        f.debug_struct("StreamedAudioReader")
            .field("format", &self.info().format)
            .field("position", &self.position())
            .field("frames", &self.info().frames)
            .finish()
    }
}

/// A streaming audio writer that is agnostic to the underlying file format.
///
/// Returned by [`create_streamed`](crate::create_streamed) and
/// [`create_streamed_with`](crate::create_streamed_with). It implements
/// [`AudioWriter`](crate::AudioWriter), forwarding every call to the wrapped writer, so you can
/// write format-independent code:
///
/// ```no_run
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
/// use audio_samples_io::AudioWriter;
///
/// // Same code path whether the extension is .wav, .flac or .aiff.
/// let mut writer = audio_samples_io::create_streamed::<_, i16>("out.flac", 2, 44100)?;
/// let chunk = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write(&chunk)?;
/// writer.finish()?;
/// # Ok::<(), audio_samples_io::Error>(())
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

impl<R> crate::traits::AudioReader for StreamedAudioReader<R>
where
    R: ReadSeek,
{
    fn info(&self) -> &crate::AudioInfo {
        each_reader!(self, r => crate::traits::AudioReader::info(r))
    }

    #[inline]
    fn position(&self) -> u64 {
        each_reader!(self, r => crate::traits::AudioReader::position(r))
    }

    fn seek(&mut self, frame: u64) -> Result<()> {
        each_reader!(self, r => crate::traits::AudioReader::seek(r, frame))
    }

    #[inline]
    fn read_into<T>(&mut self, buffer: &mut AudioSamples<'_, T>, frames: NonZeroUsize) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        each_reader!(self, r => crate::traits::AudioReader::read_into(r, buffer, frames))
    }
}

/// Runs `$body` with `$w` bound to the writer inside any variant of `StreamedAudioWriter`.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
macro_rules! each_writer {
    ($self:expr, $w:ident => $body:expr) => {
        match $self {
            #[cfg(feature = "wav")]
            StreamedAudioWriter::Wav($w) => $body,
            #[cfg(feature = "flac")]
            StreamedAudioWriter::Flac($w) => $body,
            #[cfg(feature = "aiff")]
            StreamedAudioWriter::Aiff($w) => $body,
            #[cfg(feature = "opus")]
            StreamedAudioWriter::Opus($w) => $body,
        }
    };
}

#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
impl<W> crate::traits::AudioWriter for StreamedAudioWriter<W>
where
    W: WriteSeek,
{
    type Inner = W;

    #[inline]
    fn write<T>(&mut self, audio: &AudioSamples<'_, T>) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        each_writer!(self, w => crate::traits::AudioWriter::write(w, audio))
    }

    fn frames_written(&self) -> u64 {
        each_writer!(self, w => crate::traits::AudioWriter::frames_written(w))
    }

    fn flush(&mut self) -> Result<()> {
        each_writer!(self, w => crate::traits::AudioWriter::flush(w))
    }

    fn finish(self) -> Result<W> {
        each_writer!(self, w => crate::traits::AudioWriter::finish(w))
    }
}

//! One streaming reader type and one streaming writer type for every format.
//!
//! [`StreamedAudioReader`] reads a WAV, FLAC, AIFF, MP3, AAC, Ogg Opus or Ogg Vorbis stream, and
//! [`open_stream`](crate::open_stream) opens one from a path, finding the format from the file's
//! first bytes. It implements [`AudioReader`](crate::AudioReader), so it can both seek and decode
//! samples with [`read_into`](crate::AudioReader::read_into).
//!
//! [`StreamedAudioWriter`] writes a file frame block by frame block, in WAV, FLAC, AIFF, MP3, AAC,
//! Ogg Opus or Ogg Vorbis, so code that streams audio out does not depend on the format.
//! [`create_stream`](crate::create_stream) chooses the format from the file extension and
//! [`create_stream_with`](crate::create_stream_with) takes it from the options. It implements
//! [`AudioWriter`](crate::AudioWriter): each call to [`write`](crate::AudioWriter::write) encodes
//! one block, and [`finish`](crate::AudioWriter::finish) completes the file.
//!
//! Both types are enums over the concrete readers and writers rather than trait objects,
//! because `read_into` and `write` are generic over the sample type, which makes
//! `AudioReader` and `AudioWriter` not object-safe.

use std::num::NonZeroUsize;

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::{ReadSeek, WriteSeek, error::Result};

/// A streaming audio reader that works the same for every format.
///
/// Returned by [`open_stream`](crate::open_stream). It implements
/// [`AudioReader`](crate::AudioReader), forwarding every call to the wrapped reader, so one code
/// path reads any format:
///
/// ```no_run
/// use audio_samples::{AudioSamples, nzu};
/// use audio_samples_io::AudioReader;
///
/// let mut stream = audio_samples_io::open_stream("audio.flac")?;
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
    Wav(crate::wav::StreamedWavFile<R>),
    /// A streamed FLAC reader.
    Flac(crate::flac::StreamedFlacFile<R>),
    /// A streamed AIFF reader.
    Aiff(crate::aiff::StreamedAiffFile<R>),
    /// A streamed Ogg Opus reader.
    #[cfg(feature = "opus")]
    Opus(crate::opus::StreamedOpusFile<R>),
    /// A streamed MP3 reader.
    #[cfg(feature = "mp3")]
    Mp3(crate::mp3::StreamedMp3File<R>),
    /// A streamed Ogg Vorbis reader.
    #[cfg(feature = "vorbis")]
    Vorbis(crate::ogg::StreamedVorbisFile<R>),
    /// A streamed AAC reader (MP4 or ADTS).
    #[cfg(feature = "aac")]
    Aac(crate::aac::StreamedAacFile<R>),
}

/// Runs `$body` with `$r` bound to the reader inside any variant of `StreamedAudioReader`.
macro_rules! each_reader {
    ($self:expr, $r:ident => $body:expr) => {
        match $self {
            StreamedAudioReader::Wav($r) => $body,
            StreamedAudioReader::Flac($r) => $body,
            StreamedAudioReader::Aiff($r) => $body,
            #[cfg(feature = "opus")]
            StreamedAudioReader::Opus($r) => $body,
            #[cfg(feature = "mp3")]
            StreamedAudioReader::Mp3($r) => $body,
            #[cfg(feature = "vorbis")]
            StreamedAudioReader::Vorbis($r) => $body,
            #[cfg(feature = "aac")]
            StreamedAudioReader::Aac($r) => $body,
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
/// Returned by [`create_stream`](crate::create_stream), [`create_stream_with`](crate::create_stream_with)
/// and [`create_stream_to`](crate::create_stream_to). It implements
/// [`AudioWriter`](crate::AudioWriter), forwarding every call to the wrapped writer, so you can
/// write format-independent code:
///
/// ```no_run
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
/// use audio_samples_io::AudioWriter;
///
/// // Same code path whether the extension is .wav, .flac or .aiff.
/// let mut writer = audio_samples_io::create_stream::<_, i16>("out.flac", channels!(2), sample_rate!(44100))?;
/// let chunk = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write(&chunk)?;
/// writer.finish()?;
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamedAudioWriter<W>
where
    W: WriteSeek,
{
    /// A streaming WAV writer.
    Wav(crate::wav::StreamedWavWriter<W>),
    /// A streaming FLAC writer.
    Flac(crate::flac::StreamedFlacWriter<W>),
    /// A streaming AIFF writer.
    Aiff(crate::aiff::StreamedAiffWriter<W>),
    /// A streaming Ogg Opus writer.
    #[cfg(feature = "opus")]
    Opus(crate::opus::StreamedOpusWriter<W>),
    /// A streaming MP3 writer.
    #[cfg(feature = "mp3")]
    Mp3(crate::mp3::StreamedMp3Writer<W>),
    /// A streaming Ogg Vorbis writer.
    #[cfg(feature = "vorbis")]
    Vorbis(crate::ogg::StreamedVorbisWriter<W>),
    /// A streaming AAC writer (MP4 or ADTS).
    #[cfg(feature = "aac")]
    Aac(crate::aac::StreamedAacWriter<W>),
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
macro_rules! each_writer {
    ($self:expr, $w:ident => $body:expr) => {
        match $self {
            StreamedAudioWriter::Wav($w) => $body,
            StreamedAudioWriter::Flac($w) => $body,
            StreamedAudioWriter::Aiff($w) => $body,
            #[cfg(feature = "opus")]
            StreamedAudioWriter::Opus($w) => $body,
            #[cfg(feature = "mp3")]
            StreamedAudioWriter::Mp3($w) => $body,
            #[cfg(feature = "vorbis")]
            StreamedAudioWriter::Vorbis($w) => $body,
            #[cfg(feature = "aac")]
            StreamedAudioWriter::Aac($w) => $body,
        }
    };
}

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

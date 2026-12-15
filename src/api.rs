//! The top-level functions: read, write, inspect and stream audio files of every format.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroU32;
use std::path::Path;

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::error::{Error, Result};
use crate::format::Format;
use crate::options::{ReadOptions, WriteOptions};
use crate::registry::{self, Backend};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::{AudioInfo, ReadSeek, WriteSeek, fastio};

/// Buffer of the streamed writers that open a file themselves.
pub(crate) const STREAMED_WRITE_BUFFER_BYTES: usize = 16 * 1024;

/// The format to read `path` as: the one `opts` names, else the one found from its contents.
fn read_format(found: Option<Format>, opts: &ReadOptions) -> Option<Format> {
    opts.forced_format().or(found)
}

/// The format to write `path` as: the one `opts` names, else the one its extension names.
fn write_format(path: &Path, opts: &WriteOptions) -> Option<Format> {
    opts.forced_format().or_else(|| Format::from_path(path))
}

/// A channel count the writers take.
fn channel_count(channels: NonZeroU32) -> Result<u16> {
    u16::try_from(channels.get())
        .map_err(|_| Error::invalid_input(format!("{channels} channels is more than any format here holds")))
}

/// Reads what a file holds (format, codec, rate, channels, length and more) from its header,
/// without decoding samples.
///
/// The format is found from the file's first bytes, falling back to the extension.
///
/// ```no_run
/// let info = audio_samples_io::info("speech.flac")?;
/// println!("{} {}, {} Hz, {} channels", info.format, info.codec, info.sample_rate, info.channels);
/// if let Some(duration) = info.duration() {
///     println!("{:.1} s", duration.as_secs_f64());
/// }
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
///
/// # Errors
///
/// An I/O error, a file that does not parse, or a format this build does not read.
pub fn info<P: AsRef<Path>>(path: P) -> Result<AudioInfo> {
    info_with(path, &ReadOptions::default())
}

/// [`info()`] with options: a forced format, or the rate Opus decodes at.
///
/// # Errors
///
/// As [`info()`].
pub fn info_with<P: AsRef<Path>>(path: P, opts: &ReadOptions) -> Result<AudioInfo> {
    let (found, src) = registry::open(path.as_ref());
    registry::dispatch!(read_format(found, opts), B => B::info(src?, opts))
}

/// Reads a whole audio file as samples of type `T`.
///
/// The format is found from the file's first bytes, falling back to the extension. Samples stored
/// in another type are converted with the scaling rules of [`audio_samples::conversions`], so full
/// scale stays full scale. A mono file gives mono audio.
///
/// ```no_run
/// use audio_samples::AudioSamples;
///
/// let audio: AudioSamples<'static, f32> = audio_samples_io::read("input.wav")?;
/// println!("{} Hz, {} channels", audio.sample_rate(), audio.num_channels());
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
///
/// # Errors
///
/// An I/O error, a file that does not parse, an encoding that is not supported, or a format this
/// build does not read.
pub fn read<P, T>(path: P) -> Result<AudioSamples<'static, T>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    read_with(path, &ReadOptions::default())
}

/// [`read()`] with options: part of the file ([`ReadOptions::frames`]), a forced format, the rate
/// Opus decodes at.
///
/// A frame range gives the same samples as the same slice of a full read, decoding only what it
/// needs.
///
/// ```no_run
/// use audio_samples::AudioSamples;
/// use audio_samples_io::ReadOptions;
///
/// // Frames 44 100 to 88 200: the second second of a 44.1 kHz file.
/// let opts = ReadOptions::new().frames(44_100..88_200);
/// let second: AudioSamples<'static, f32> = audio_samples_io::read_with("song.flac", &opts)?;
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
///
/// # Errors
///
/// As [`read()`], and [`Error::InvalidInput`] for a range that starts at or past the end.
pub fn read_with<P, T>(path: P, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let (found, src) = registry::open(path.as_ref());
    registry::dispatch!(read_format(found, opts), B => B::read::<T>(src?, opts))
}

/// Reads audio from any source that can seek, such as bytes in memory, as samples of type `T`.
///
/// The format is found from the source's first bytes, or named by [`ReadOptions::format`]; the
/// source is read from its current position.
///
/// ```no_run
/// use std::io::Cursor;
///
/// use audio_samples::AudioSamples;
/// use audio_samples_io::ReadOptions;
///
/// let bytes: Vec<u8> = std::fs::read("clip.wav")?;
/// let audio: AudioSamples<'static, i16> = audio_samples_io::read_from(Cursor::new(bytes), &ReadOptions::new())?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// As [`read_with`]; a source whose format is neither recognised nor named is
/// [`Error::Unsupported`].
pub fn read_from<R, T>(mut reader: R, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
    let format = match opts.forced_format() {
        Some(format) => Some(format),
        None => registry::sniff_reader(&mut reader)?,
    };
    let (start, end) = opts.range().unwrap_or((0, None));
    registry::dispatch!(format, B => {
        let mut stream = B::open_reader(reader, opts)?;
        registry::read_stream_range::<_, T>(&mut stream, start, end)
    })
}

/// Writes audio to a file, in the format the path's extension names (`.wav`, `.flac`,
/// `.aif`/`.aiff`, `.opus`/`.ogg`, `.mp3`, `.m4a`/`.mp4`, `.aac`).
///
/// WAV and AIFF store the audio's own sample type; FLAC stores 16 bits for `i16` audio and 24
/// bits otherwise; Opus encodes at 64 kb/s and takes audio at 8, 12, 16, 24 or 48 kHz with one or
/// two channels (other audio is an error, not resampled); Ogg files are Opus unless
/// [`WriteOptions::codec`] asks for Vorbis; MP3 encodes at 128 kb/s (64 kb/s mono, half these
/// below 32 kHz) and takes one or two channels at the nine MPEG sample rates; AAC (`.m4a`, `.mp4`
/// and `.aac`) encodes at 64 kb/s for each channel (half that below 32 kHz) and takes 1 to 6 or 8
/// channels at the AAC sample rates. [`write_with`]
/// changes any of these. An existing file is replaced.
///
/// ```no_run
/// use std::time::Duration;
///
/// use audio_samples::{sample_rate, sine_wave};
///
/// let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
/// audio_samples_io::write("tone.flac", &tone)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// An I/O error, an extension that names no format this build writes, or audio the format cannot
/// hold.
pub fn write<P, T>(path: P, audio: &AudioSamples<T>) -> Result<()>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    write_with(path, audio, &WriteOptions::default())
}

/// [`write()`] with options: the stored encoding, the format, the FLAC level, the lossy bit rate,
/// WAV metadata and more; see [`WriteOptions`].
///
/// Samples stored in another type are converted block by block as they are written, with no copy
/// of the signal in WAV and FLAC.
///
/// # Errors
///
/// As [`write()`], and [`Error::Unsupported`] for an encoding the format cannot store.
pub fn write_with<P, T>(path: P, audio: &AudioSamples<T>, opts: &WriteOptions) -> Result<()>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = path.as_ref();
    registry::dispatch!(write_format(path, opts), B => {
        let mut file = fastio::open_for_overwrite(path)?;
        B::write_file(&mut file, audio, opts)?;
        Ok(fastio::finish_overwrite(&mut file)?)
    })
}

/// Writes a whole file to any destination, such as a `Vec<u8>`, in the format
/// [`WriteOptions::format`] names.
///
/// ```no_run
/// use std::time::Duration;
///
/// use audio_samples::{sample_rate, sine_wave};
/// use audio_samples_io::{Format, WriteOptions};
///
/// let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.5)?;
/// let mut bytes = Vec::new();
/// audio_samples_io::write_to(&mut bytes, &tone, &WriteOptions::new().format(Format::Wav))?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::InvalidInput`] when the options name no format, and the errors of [`write_with`].
pub fn write_to<W, T>(writer: W, audio: &AudioSamples<T>, opts: &WriteOptions) -> Result<()>
where
    W: Write,
    T: StandardSample + 'static,
{
    let Some(format) = opts.forced_format() else {
        return Err(Error::invalid_input("write_to needs WriteOptions::format"));
    };
    registry::dispatch!(Some(format), B => B::write_to(writer, audio, opts))
}

/// Opens a file for streamed reading: the header is parsed now, and frames are decoded when
/// asked for, into a buffer you allocate once. The format is found from the file's first bytes,
/// falling back to the extension.
///
/// The reader implements [`AudioReader`](crate::AudioReader): `info`, `position`, `seek` and
/// `read_into`.
///
/// ```no_run
/// use audio_samples::{AudioSamples, nzu};
/// use audio_samples_io::AudioReader;
///
/// let mut stream = audio_samples_io::open_stream("long.wav")?;
/// let info = stream.info().clone();
/// let mut block = AudioSamples::<f32>::zeros_multi(info.channels, nzu!(4096), info.sample_rate);
/// while stream.read_into(&mut block, nzu!(4096))? > 0 {
///     // Process `block`.
/// }
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
///
/// # Errors
///
/// An I/O error, a header that does not parse, or a format this build does not read.
pub fn open_stream<P: AsRef<Path>>(path: P) -> Result<StreamedAudioReader<BufReader<File>>> {
    open_stream_with(path, &ReadOptions::default())
}

/// [`open_stream`] with options: a forced format, or the rate Opus decodes at. Seek the reader to
/// read part of the file.
///
/// # Errors
///
/// As [`open_stream`], and [`Error::InvalidInput`] for options with a frame range.
pub fn open_stream_with<P: AsRef<Path>>(path: P, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
    if opts.range().is_some() {
        return Err(Error::invalid_input(
            "a stream has no frame range: seek the reader instead",
        ));
    }
    let (found, src) = registry::open(path.as_ref());
    registry::dispatch!(read_format(found, opts), B => B::open_stream(src?, opts))
}

/// Opens any source that can seek, such as bytes in memory, for streamed reading. The format is
/// found from its first bytes or named by [`ReadOptions::format`].
///
/// # Errors
///
/// As [`open_stream_with`]; a source whose format is neither recognised nor named is
/// [`Error::Unsupported`].
pub fn open_stream_from<R: ReadSeek>(mut reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>> {
    if opts.range().is_some() {
        return Err(Error::invalid_input(
            "a stream has no frame range: seek the reader instead",
        ));
    }
    let format = match opts.forced_format() {
        Some(format) => Some(format),
        None => registry::sniff_reader(&mut reader)?,
    };
    registry::dispatch!(format, B => B::open_reader(reader, opts))
}

/// Creates a file for streamed writing of `channels` channels at `sample_rate` Hz, in the format
/// the path's extension names, storing samples of type `T` (FLAC: 16 bits for `i16`, 24
/// otherwise; Opus and Vorbis always encode from `f32`).
///
/// The writer implements [`AudioWriter`](crate::AudioWriter): `write` blocks of frames, then
/// `finish`, which completes the header.
///
/// ```no_run
/// use audio_samples::{AudioSamples, channels, nzu, sample_rate};
/// use audio_samples_io::AudioWriter;
///
/// let mut writer = audio_samples_io::create_stream::<_, i16>("out.flac", channels!(2), sample_rate!(44100))?;
/// let block = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
/// writer.write(&block)?;
/// writer.finish()?;
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
///
/// # Errors
///
/// An I/O error, or an extension that names no format this build writes.
pub fn create_stream<P, T>(
    path: P,
    channels: NonZeroU32,
    sample_rate: NonZeroU32,
) -> Result<StreamedAudioWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    create_stream_with::<P, T>(path, channels, sample_rate, &WriteOptions::default())
}

/// [`create_stream`] with options; [`WriteOptions::encoding`] overrides `T`.
///
/// # Errors
///
/// As [`create_stream`].
pub fn create_stream_with<P, T>(
    path: P,
    channels: NonZeroU32,
    sample_rate: NonZeroU32,
    opts: &WriteOptions,
) -> Result<StreamedAudioWriter<BufWriter<File>>>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let path = path.as_ref();
    let channels = channel_count(channels)?;
    registry::dispatch!(write_format(path, opts), B => {
        let file = fastio::open_for_streaming(path)?;
        // Chunks of this size or more go straight to the file; smaller ones are gathered.
        let capacity = opts.get_buffer_bytes().max(STREAMED_WRITE_BUFFER_BYTES);
        let writer = BufWriter::with_capacity(capacity, file);
        B::create_stream::<T, _>(writer, channels, sample_rate.get(), opts)
    })
}

/// A streamed writer to any destination that can seek, in the format [`WriteOptions::format`]
/// names.
///
/// # Errors
///
/// [`Error::InvalidInput`] when the options name no format, and the errors of
/// [`create_stream_with`].
pub fn create_stream_to<W, T>(
    writer: W,
    channels: NonZeroU32,
    sample_rate: NonZeroU32,
    opts: &WriteOptions,
) -> Result<StreamedAudioWriter<W>>
where
    W: WriteSeek,
    T: StandardSample + 'static,
{
    let Some(format) = opts.forced_format() else {
        return Err(Error::invalid_input("create_stream_to needs WriteOptions::format"));
    };
    let channels = channel_count(channels)?;
    registry::dispatch!(Some(format), B => B::create_stream::<T, W>(writer, channels, sample_rate.get(), opts))
}

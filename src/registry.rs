#![deny(clippy::indexing_slicing)]

//! The format registry: the one place that maps a format to the code that reads and writes it.
//!
//! Each format implements [`Backend`] in its own module, and [`dispatch!`] lists the formats, one
//! line each. Every top-level function and the NumPy path go through [`dispatch!`], which expands
//! to a `match` on the format whose arms call the format's backend directly: static dispatch, no
//! trait objects. A format whose feature is off gets an arm that returns the feature error.
//!
//! A read opens the file once. [`open`] reads the file's first bytes with a positioned read,
//! finds the format from them (or from the extension when they match no signature), and hands
//! the open file and those bytes to the backend, which parses its header from them.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::AudioInfo;
use crate::error::Result;
use crate::format::Format;
use crate::options::{ReadOptions, WriteOptions};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};

/// Bytes read from the start of a file before its format is known: enough for the format
/// signature and for nearly every WAV, AIFF or FLAC header, which then needs no second read.
pub(crate) const HEAD_LEN: usize = 4096;

/// An open file with its first bytes, ready for a backend to read.
///
/// Positioned reads through [`Source::file`] serve headers and samples. On Windows a positioned
/// read moves the file's own position, so a backend takes the file to read it from its position
/// only through [`Source::into_parts`], which puts the position back at the start.
pub(crate) struct Source<'p> {
    pub(crate) path: &'p Path,
    file: File,
    head: [u8; HEAD_LEN],
    head_len: usize,
}

impl<'p> Source<'p> {
    /// Wrap a file whose first bytes are `head`, the first `min(file length, HEAD_LEN)` bytes or
    /// fewer only where the file is shorter.
    #[cfg_attr(not(feature = "numpy"), allow(dead_code))]
    pub(crate) fn from_parts(path: &'p Path, file: File, head: &[u8]) -> Self {
        let mut buf = [0u8; HEAD_LEN];
        let head_len = head.len().min(HEAD_LEN);
        if let (Some(to), Some(from)) = (buf.get_mut(..head_len), head.get(..head_len)) {
            to.copy_from_slice(from);
        }
        Source {
            path,
            file,
            head: buf,
            head_len,
        }
    }

    /// The file, for positioned reads.
    pub(crate) const fn file(&self) -> &File {
        &self.file
    }

    /// The file, at its start, and its path: for reads that start from the file's own position.
    pub(crate) fn into_parts(self) -> io::Result<(File, &'p Path)> {
        #[cfg(not(unix))]
        {
            let mut file = &self.file;
            file.seek(SeekFrom::Start(0))?;
        }
        Ok((self.file, self.path))
    }

    /// The file's first bytes: all of them for a file shorter than [`HEAD_LEN`].
    pub(crate) fn head(&self) -> &[u8] {
        self.head.get(..self.head_len).unwrap_or_default()
    }

    /// The format of the file: from its first bytes, or from the extension when they match no
    /// known signature. An ID3 tag in front of the audio means MP3 unless the file is named as
    /// ADTS, which carries one too.
    pub(crate) fn format(&self) -> Option<Format> {
        let named = Format::from_path(self.path);
        match Format::detect(self.head()) {
            Some(Format::Mp3) if named == Some(Format::Adts) && self.head().starts_with(b"ID3") => named,
            found => found.or(named),
        }
    }

    /// The file's length in bytes.
    pub(crate) fn len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    /// A reader over the file that serves its first bytes from memory and reads the rest with
    /// positioned reads, so it never moves the file's own position.
    pub(crate) fn reader(&self, len: u64) -> PrefixedReader<'_> {
        PrefixedReader::new(&self.file, self.head(), len)
    }
}

/// Opens `path` and reads its first bytes. Returns the format with the open file, or, when the
/// file cannot be opened or read, the format the extension names with the error, so that a call
/// for a format that is not supported reports that before any I/O error.
pub(crate) fn open(path: &Path) -> (Option<Format>, io::Result<Source<'_>>) {
    let opened = File::open(path).and_then(|file| {
        let mut head = [0u8; HEAD_LEN];
        let head_len = read_full_at(&file, 0, &mut head)?;
        Ok(Source {
            path,
            file,
            head,
            head_len,
        })
    });
    match opened {
        Ok(source) => (source.format(), Ok(source)),
        Err(e) => (Format::from_path(path), Err(e)),
    }
}

/// Fill `buf` from `file` at `offset` until it is full or the file ends, leaving the file's
/// position at the start. Returns the bytes read.
fn read_full_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while let Some(rest) = buf.get_mut(filled..) {
        if rest.is_empty() {
            break;
        }
        match read_at(file, rest, offset + filled as u64) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
            Err(e) => return Err(e),
        }
    }
    #[cfg(not(unix))]
    {
        let mut file = file;
        file.seek(SeekFrom::Start(0))?;
    }
    Ok(filled)
}

/// One read of `file` at `offset`.
#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

/// One read of `file` at `offset`. Moves the file position, which [`read_full_at`] restores.
#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

/// One read of `file` at `offset`. Moves the file position, which [`read_full_at`] restores.
#[cfg(not(any(unix, windows)))]
fn read_at(mut file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    file.seek(SeekFrom::Start(offset))?;
    file.read(buf)
}

/// A reader over a file of `len` bytes whose first bytes are already in memory. It serves those
/// from memory and reads the rest with positioned reads, so a header that fits in them costs no
/// read at all, and a seek past a chunk costs no read until the next read.
pub(crate) struct PrefixedReader<'a> {
    file: &'a File,
    prefix: &'a [u8],
    pos: u64,
    len: u64,
}

impl<'a> PrefixedReader<'a> {
    /// A reader at the start of `file`, whose first bytes are `prefix`, of `len` bytes in all.
    pub(crate) fn new(file: &'a File, prefix: &'a [u8], len: u64) -> Self {
        PrefixedReader {
            file,
            prefix,
            pos: 0,
            len,
        }
    }
}

impl Read for PrefixedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(rest) = usize::try_from(self.pos).ok().and_then(|at| self.prefix.get(at..))
            && !rest.is_empty()
        {
            let n = buf.len().min(rest.len());
            if let (Some(to), Some(from)) = (buf.get_mut(..n), rest.get(..n)) {
                to.copy_from_slice(from);
            }
            self.pos += n as u64;
            return Ok(n);
        }
        let n = read_at(self.file, buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for PrefixedReader<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.len.checked_add_signed(d),
        };
        self.pos = target.ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        Ok(self.pos)
    }
}

/// What every format implements to be read and written through the top-level functions.
///
/// The methods are generic and called through [`dispatch!`], never through a trait object, so
/// each call compiles to a direct call of the format's code. Options are resolved once, before
/// any sample is touched; a setting a format has no use for is ignored.
pub(crate) trait Backend {
    /// The file's format information, from its header.
    fn info(src: Source<'_>, opts: &ReadOptions) -> Result<AudioInfo>;

    /// The file, or the frame range `opts` names, as samples of type `T`.
    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static;

    /// A streamed reader over the file, buffered as the format reads best.
    fn open_stream(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>>;

    /// A streamed reader over any source positioned at the start of the format's data.
    fn open_reader<R>(reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek;

    /// Write `audio` as a whole file into `file`, opened for overwriting.
    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static;

    /// Write `audio` as a whole file to any destination.
    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: io::Write;

    /// A streamed writer to `writer` for audio of `channels` channels at `sample_rate` Hz, storing
    /// the encoding in `opts`, or `T`.
    fn create_stream<T, W>(
        writer: W,
        channels: u16,
        sample_rate: u32,
        opts: &WriteOptions,
    ) -> Result<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: crate::WriteSeek;

    /// The whole file as interleaved samples of type `T` with its format information, for the
    /// NumPy path.
    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static;
}

/// The frames `start..end` of a stream (`end` clamped to its length, `None` for its end) as one
/// buffer. A range of known length is read with one call into a buffer of that length, so the
/// samples are decoded straight into the result.
pub(crate) fn read_stream_range<R, T>(reader: &mut R, start: u64, end: Option<u64>) -> Result<AudioSamples<'static, T>>
where
    R: crate::AudioReader,
    T: StandardSample + 'static,
{
    let info = reader.info();
    let (channels, rate) = (info.channels, info.sample_rate);
    let end = match (end, info.frames) {
        (Some(e), Some(total)) => Some(e.min(total)),
        (e, total) => e.or(total),
    };
    if end.is_some_and(|e| start >= e) {
        return Err(crate::Error::invalid_input(format!(
            "frames {start}..{} hold no frame of this file",
            end.unwrap_or_default()
        )));
    }
    if start > 0 {
        reader.seek(start)?;
    }
    const CHUNK: usize = 1 << 16;
    let wanted = end.map(|e| usize::try_from(e - start).unwrap_or(usize::MAX));
    let first = wanted.unwrap_or(CHUNK).max(1);
    let first = std::num::NonZeroUsize::new(first).unwrap_or(std::num::NonZeroUsize::MIN);
    let mut buffer = new_buffer::<T>(channels, first, rate);
    let got = reader.read_into(&mut buffer, first)?;
    if got == 0 {
        return Err(crate::Error::invalid_input(format!(
            "frame {start} is at or past the end"
        )));
    }
    if wanted == Some(got) {
        return Ok(buffer);
    }
    // The reader stopped early, or the length is unknown: gather the rest, channel by channel.
    let chans = channels.get() as usize;
    let mut planar: Vec<Vec<T>> = vec![Vec::new(); chans];
    append_planar(&buffer, &mut planar);
    let mut remaining = wanted.map(|w| w - got);
    let chunk = std::num::NonZeroUsize::new(CHUNK).unwrap_or(std::num::NonZeroUsize::MIN);
    while remaining != Some(0) {
        let ask = remaining.map_or(chunk, |r| {
            std::num::NonZeroUsize::new(r.min(CHUNK)).unwrap_or(std::num::NonZeroUsize::MIN)
        });
        let n = reader.read_into(&mut buffer, ask)?;
        if n == 0 {
            break;
        }
        append_planar(&buffer, &mut planar);
        remaining = remaining.map(|r| r.saturating_sub(n));
    }
    let frames = planar.first().map_or(0, Vec::len);
    if chans == 1 {
        let samples = planar.into_iter().next().unwrap_or_default();
        Ok(AudioSamples::new_mono(ndarray::Array1::from_vec(samples), rate)?)
    } else {
        let flat: Vec<T> = planar.into_iter().flatten().collect();
        let array = ndarray::Array2::from_shape_vec((chans, frames), flat)
            .map_err(|e| crate::Error::malformed(None, format!("buffer shape: {e}")))?;
        Ok(AudioSamples::new_multi_channel(array, rate)?)
    }
}

/// A buffer of `frames` frames: mono for one channel, as whole-file reads give.
fn new_buffer<T: StandardSample>(
    channels: std::num::NonZeroU32,
    frames: std::num::NonZeroUsize,
    rate: std::num::NonZeroU32,
) -> AudioSamples<'static, T> {
    if channels.get() == 1 {
        AudioSamples::zeros_mono(frames, rate)
    } else {
        AudioSamples::zeros_multi(channels, frames, rate)
    }
}

/// Appends each channel of `buffer` to its vector in `planar`.
fn append_planar<T: StandardSample>(buffer: &AudioSamples<'_, T>, planar: &mut [Vec<T>]) {
    match buffer.data() {
        audio_samples::AudioData::Mono(m) => {
            if let Some(out) = planar.first_mut() {
                out.extend(m.as_view().iter().copied());
            }
        },
        audio_samples::AudioData::Multi(m) => {
            for (out, row) in planar.iter_mut().zip(m.as_view().rows()) {
                out.extend(row.iter().copied());
            }
        },
    }
}

/// The first bytes of `reader`, which is then put back where it was, and the format they show.
pub(crate) fn sniff_reader<R: crate::ReadSeek>(reader: &mut R) -> io::Result<Option<Format>> {
    let start = reader.stream_position()?;
    let mut head = [0u8; Format::MAGIC_LEN];
    let mut filled = 0;
    while let Some(rest) = head.get_mut(filled..) {
        if rest.is_empty() {
            break;
        }
        match reader.read(rest) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
            Err(e) => return Err(e),
        }
    }
    reader.seek(SeekFrom::Start(start))?;
    Ok(Format::detect(head.get(..filled).unwrap_or_default()))
}

/// `dispatch!(format, B => body)` runs `body` with `B` naming the backend type of `format`, an
/// `Option<Format>`. A format whose feature is off returns [`Error::FeatureDisabled`]; a format no
/// backend handles, or none, returns [`Error::Unsupported`].
///
/// [`Error::FeatureDisabled`]: crate::Error::FeatureDisabled
/// [`Error::Unsupported`]: crate::Error::Unsupported
///
/// The list below is the registry: a new format is one line here plus its module.
macro_rules! dispatch {
    ($format:expr, $B:ident => $body:expr $(,)?) => {
        $crate::registry::dispatch!(@arms ($format) ($B) ($body)
            // Own code, always built.
            builtin [Wav => $crate::wav::backend::WavBackend]
            builtin [Flac => $crate::flac::backend::FlacBackend]
            builtin [Aiff => $crate::aiff::backend::AiffBackend]
            // Ogg picks Opus or Vorbis from the stream; each needs its feature.
            builtin [Ogg => $crate::ogg::backend::OggBackend]
            // Codec crates, each behind its feature.
            feature ["mp3", Mp3 => $crate::mp3::backend::Mp3Backend]
            feature ["aac", Mp4 => $crate::aac::backend::Mp4Backend]
            feature ["aac", Adts => $crate::aac::backend::AdtsBackend]
        )
    };
    (@arms ($format:expr) ($B:ident) ($body:expr)
        $(builtin [$bvariant:ident => $bbackend:path])*
        $(feature [$feature:literal, $variant:ident => $backend:path])*) => {
        match $format {
            $(
                Some($crate::format::Format::$bvariant) => {
                    #[allow(dead_code)]
                    type $B = $bbackend;
                    // Errors from inside the backend name its format.
                    ($body).map_err(|e: $crate::error::Error| e.in_format($crate::format::Format::$bvariant))
                },
            )*
            $(
                #[cfg(feature = $feature)]
                Some($crate::format::Format::$variant) => {
                    #[allow(dead_code)]
                    type $B = $backend;
                    ($body).map_err(|e: $crate::error::Error| e.in_format($crate::format::Format::$variant))
                },
                #[cfg(not(feature = $feature))]
                Some($crate::format::Format::$variant) => Err($crate::error::Error::FeatureDisabled {
                    format: $crate::format::Format::$variant,
                    feature: $feature,
                }),
            )*
            other => Err($crate::registry::not_supported(other)),
        }
    };
}

/// The error for a format no backend reads or writes, or for a file whose format is unknown.
pub(crate) fn not_supported(format: Option<Format>) -> crate::Error {
    match format {
        Some(format) => crate::Error::unsupported(Some(format), format!("{format} files are not supported")),
        None => crate::Error::unsupported(None, "the file's format is not recognised"),
    }
}

pub(crate) use dispatch;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixed_reader_serves_prefix_then_file() {
        let dir = std::env::temp_dir().join(format!("asio_registry_{}", std::process::id()));
        std::fs::write(&dir, b"0123456789").unwrap();
        let file = File::open(&dir).unwrap();
        let mut reader = PrefixedReader::new(&file, b"0123", 10);
        let mut all = Vec::new();
        reader.read_to_end(&mut all).unwrap();
        assert_eq!(all, b"0123456789");
        reader.seek(SeekFrom::End(-3)).unwrap();
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, b"789");
        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn open_reports_extension_format_for_missing_file() {
        let (format, src) = open(Path::new("/nonexistent/dir/audio.flac"));
        assert_eq!(format, Some(Format::Flac));
        assert!(src.is_err());
    }

    #[test]
    fn open_sniffs_from_head_and_leaves_position_at_start() {
        let path = std::env::temp_dir().join(format!("asio_registry_sniff_{}.bin", std::process::id()));
        std::fs::write(&path, b"fLaC\0\0\0\x22rest").unwrap();
        let (format, src) = open(&path);
        let src = src.unwrap();
        assert_eq!(format, Some(Format::Flac));
        assert_eq!(src.head(), b"fLaC\0\0\0\x22rest");
        let mut file = src.file();
        assert_eq!(file.stream_position().unwrap(), 0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn into_parts_gives_the_file_at_its_start_after_positioned_reads() {
        let path = std::env::temp_dir().join(format!("asio_registry_rewind_{}.bin", std::process::id()));
        let bytes: Vec<u8> = (0..20_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let (_, src) = open(&path);
        let src = src.unwrap();
        let mut reader = src.reader(bytes.len() as u64);
        reader.seek(SeekFrom::Start(10_000)).unwrap();
        let mut part = [0u8; 100];
        reader.read_exact(&mut part).unwrap();
        assert_eq!(&part[..], &bytes[10_000..10_100]);
        let (mut file, _) = src.into_parts().unwrap();
        let mut all = Vec::new();
        file.read_to_end(&mut all).unwrap();
        assert_eq!(all, bytes);
        std::fs::remove_file(&path).ok();
    }
}

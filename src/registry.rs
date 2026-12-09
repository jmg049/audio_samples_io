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
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::format::Format;

/// Bytes read from the start of a file before its format is known: enough for the format
/// signature and for nearly every WAV, AIFF or FLAC header, which then needs no second read.
pub(crate) const HEAD_LEN: usize = 4096;

/// An open file with its first bytes, ready for a backend to read.
///
/// The file's own position is still at the start: the first bytes were read with a positioned
/// read, so a backend can wrap the file in a buffered reader as it is.
pub(crate) struct Source<'p> {
    pub(crate) path: &'p Path,
    pub(crate) file: File,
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

    /// The file's first bytes: all of them for a file shorter than [`HEAD_LEN`].
    pub(crate) fn head(&self) -> &[u8] {
        self.head.get(..self.head_len).unwrap_or_default()
    }

    /// The format of the file: from its first bytes, or from the extension when they match no
    /// known signature.
    pub(crate) fn format(&self) -> Option<Format> {
        Format::detect(self.head()).or_else(|| Format::from_path(self.path))
    }

    /// The file's length in bytes.
    #[cfg_attr(
        not(any(feature = "wav", feature = "flac", feature = "opus")),
        allow(dead_code)
    )]
    pub(crate) fn len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    /// A reader over the file that serves its first bytes from memory and reads the rest with
    /// positioned reads, so it never moves the file's own position.
    #[cfg_attr(not(feature = "flac"), allow(dead_code))]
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
/// each call compiles to a direct call of the format's code. A method that a format cannot do
/// returns an error from its implementation.
#[cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
pub(crate) trait Backend {
    /// The file's format information, from its header.
    fn info(src: Source<'_>) -> crate::Result<crate::AudioInfo>;

    /// The sample type reads produce without conversion, with as little reading as possible.
    fn native_type(src: Source<'_>) -> crate::Result<crate::ValidatedSampleType>;

    /// The whole file as samples of type `T`.
    fn read<T>(src: Source<'_>) -> crate::Result<audio_samples::AudioSamples<'static, T>>
    where
        T: audio_samples::traits::StandardSample + 'static;

    /// The file as a whole-file trait object.
    fn open_file(src: Source<'_>) -> crate::Result<Box<dyn crate::AudioFile>>;

    /// A streamed reader over the file, buffered as the format reads best.
    fn open_stream(src: Source<'_>) -> crate::Result<crate::StreamedAudioReader<io::BufReader<File>>>;

    /// Write `audio` as a whole file into `file`, opened for overwriting.
    fn write_file<T>(
        file: &mut File,
        audio: &audio_samples::AudioSamples<'_, T>,
        opts: crate::WriteOptions,
    ) -> crate::Result<()>
    where
        T: audio_samples::traits::StandardSample + 'static;

    /// Write `audio` as a whole file of samples of type `U` into `file`. Formats that store
    /// another type convert block by block; the rest convert a copy first.
    fn write_file_as<T, U>(
        file: &mut File,
        audio: &audio_samples::AudioSamples<'_, T>,
        opts: crate::WriteOptions,
    ) -> crate::Result<()>
    where
        T: audio_samples::traits::StandardSample
            + audio_samples::ConvertTo<U>
            + audio_samples::ConvertFrom<U>
            + Sync
            + 'static,
        U: audio_samples::traits::StandardSample + 'static,
    {
        use audio_samples::AudioTypeConversion;
        Self::write_file(file, &audio.to_format::<U>(), opts)
    }

    /// Write `audio` as a whole file to any destination.
    fn write_to<T, W>(
        writer: W,
        audio: &audio_samples::AudioSamples<'_, T>,
        opts: crate::WriteOptions,
    ) -> crate::Result<()>
    where
        T: audio_samples::traits::StandardSample + 'static,
        W: io::Write;

    /// A streamed writer to `writer` for audio of `channels` channels at `sample_rate` Hz, in the
    /// sample type `T` where the format can store it.
    fn create_stream<T, W>(
        writer: W,
        channels: u16,
        sample_rate: u32,
    ) -> crate::Result<crate::StreamedAudioWriter<W>>
    where
        T: audio_samples::traits::StandardSample + 'static,
        W: crate::WriteSeek;

    /// The whole file as interleaved samples of type `T` with its format information, for the
    /// NumPy path.
    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(
        src: Source<'_>,
    ) -> crate::Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: audio_samples::traits::StandardSample + 'static;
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
            ["wav", Wav, $crate::wav::backend::WavBackend]
            ["flac", Flac, $crate::flac::backend::FlacBackend]
            ["aiff", Aiff, $crate::aiff::backend::AiffBackend]
            ["opus", Ogg, $crate::opus::backend::OpusBackend]
        )
    };
    (@arms ($format:expr) ($B:ident) ($body:expr)
        $([$feature:literal, $variant:ident, $backend:path])*) => {
        match $format {
            $(
                #[cfg(feature = $feature)]
                Some($crate::format::Format::$variant) => {
                    #[allow(dead_code)]
                    type $B = $backend;
                    // Errors from inside the backend name its format.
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
        let mut src = src.unwrap();
        assert_eq!(format, Some(Format::Flac));
        assert_eq!(src.head(), b"fLaC\0\0\0\x22rest");
        assert_eq!(src.file.stream_position().unwrap(), 0);
        std::fs::remove_file(&path).ok();
    }
}

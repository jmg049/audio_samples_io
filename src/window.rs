#![deny(clippy::indexing_slicing)]
//! A buffered window over a source, for the codecs whose packets are found by offset.
//!
//! Offsets are absolute, in the source's own byte positions.

use std::io::{self, Read, Seek, SeekFrom};

/// Bytes read from the source at a time.
const CHUNK: usize = 64 * 1024;

/// A buffer over the bytes `[base, base + buf.len())` of a source, which reads ahead in large
/// blocks and stops at `end`.
pub(crate) struct Window<R> {
    reader: R,
    buf: Vec<u8>,
    base: u64,
    end: u64,
    /// The reader's position, where it is known.
    reader_pos: Option<u64>,
}

impl<R: Read + Seek> Window<R> {
    /// A window over `reader` that reads no further than `end`.
    pub(crate) fn new(reader: R, end: u64) -> Self {
        Window {
            reader,
            buf: Vec::new(),
            base: 0,
            end,
            reader_pos: None,
        }
    }

    /// The end of the audio: the window reads nothing at or past it.
    pub(crate) const fn end(&self) -> u64 {
        self.end
    }

    /// The bytes from `at` on: at least `need` of them, or all up to the end of the audio.
    pub(crate) fn get(&mut self, at: u64, need: usize) -> io::Result<&[u8]> {
        let want_end = at.saturating_add(need as u64).min(self.end);
        let have_end = self.base + self.buf.len() as u64;
        if at < self.base || at > have_end || want_end > have_end {
            self.fill(at, want_end)?;
        }
        let from = usize::try_from(at - self.base).unwrap_or(usize::MAX);
        Ok(self.buf.get(from..).unwrap_or_default())
    }

    /// Makes the window start at `at` and hold the bytes up to `want_end`, or to the end of the
    /// source if it is shorter than measured.
    fn fill(&mut self, at: u64, want_end: u64) -> io::Result<()> {
        let have_end = self.base + self.buf.len() as u64;
        if at >= self.base && at <= have_end {
            let drop = usize::try_from(at - self.base).unwrap_or(self.buf.len());
            self.buf.drain(..drop.min(self.buf.len()));
        } else {
            self.buf.clear();
        }
        self.base = at;
        let mut have_end = at + self.buf.len() as u64;
        if self.reader_pos != Some(have_end) {
            self.reader_pos = None;
            self.reader.seek(SeekFrom::Start(have_end))?;
            self.reader_pos = Some(have_end);
        }
        while have_end < want_end {
            let room = (want_end - have_end).max(CHUNK as u64).min(self.end - have_end);
            let room = usize::try_from(room).unwrap_or(CHUNK);
            let len = self.buf.len();
            self.buf.resize(len + room, 0);
            let read = loop {
                match self.reader.read(self.buf.get_mut(len..).unwrap_or_default()) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
                    other => break other,
                }
            };
            let n = match read {
                Ok(n) => n,
                Err(e) => {
                    self.buf.truncate(len);
                    self.reader_pos = None;
                    return Err(e);
                },
            };
            self.buf.truncate(len + n);
            if n == 0 {
                // The source is shorter than it was when measured.
                self.end = have_end;
                break;
            }
            have_end += n as u64;
            self.reader_pos = Some(have_end);
        }
        Ok(())
    }

    /// The source back, positioned wherever the last read left it.
    pub(crate) fn into_inner(self) -> R {
        self.reader
    }

    /// The source.
    pub(crate) const fn reader(&self) -> &R {
        &self.reader
    }
}

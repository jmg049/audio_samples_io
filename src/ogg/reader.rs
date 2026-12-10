//! A buffered page reader over any `Read + Seek` source.

use std::io::{self, Read, Seek, SeekFrom};

use super::page::{CAPTURE, MAX_PAGE_LEN, PageCheck, PageHeader, check_page};

/// Bytes read from the source at a time.
const READ_CHUNK: usize = 64 * 1024;

/// A page found by [`PageReader::next_page`]: its header, its bytes and its offset.
#[derive(Debug)]
pub(crate) struct PageRef<'a> {
    pub(crate) header: PageHeader,
    pub(crate) bytes: &'a [u8],
    /// Byte offset of the page in the source.
    pub(crate) offset: u64,
}

/// Reads the pages of a physical Ogg stream in order, skipping bytes that are not a valid page
/// (a bad CRC, garbage between pages) by searching for the next capture pattern, as RFC 3533
/// intends. A truncated last page ends the stream.
///
/// It reads `READ_CHUNK` bytes at a time into one buffer that it reuses, so a page costs no
/// allocation and no system call of its own.
#[derive(Debug)]
pub(crate) struct PageReader<R> {
    inner: R,
    buf: Vec<u8>,
    /// Read cursor in `buf`.
    pos: usize,
    /// Offset in the source of `buf[0]`.
    base: u64,
    /// The source has no more bytes after `buf`.
    eof: bool,
}

impl<R: Read + Seek> PageReader<R> {
    /// A reader at the source's current position.
    pub(crate) fn new(mut inner: R) -> io::Result<Self> {
        let base = inner.stream_position()?;
        Ok(PageReader {
            inner,
            buf: Vec::with_capacity(READ_CHUNK + MAX_PAGE_LEN),
            pos: 0,
            base,
            eof: false,
        })
    }

    /// The offset of the next byte the reader looks at.
    pub(crate) fn position(&self) -> u64 {
        self.base + self.pos as u64
    }

    /// Moves to `offset`, keeping buffered bytes when they cover it.
    pub(crate) fn seek_to(&mut self, offset: u64) -> io::Result<()> {
        let end = self.base + self.buf.len() as u64;
        if offset >= self.base && offset <= end {
            self.pos = (offset - self.base) as usize;
            return Ok(());
        }
        self.inner.seek(SeekFrom::Start(offset))?;
        self.buf.clear();
        self.pos = 0;
        self.base = offset;
        self.eof = false;
        Ok(())
    }

    /// The source's length in bytes. Leaves the reader where it was.
    pub(crate) fn source_len(&mut self) -> io::Result<u64> {
        let here = self.base + self.buf.len() as u64;
        let len = self.inner.seek(SeekFrom::End(0))?;
        self.inner.seek(SeekFrom::Start(here))?;
        Ok(len)
    }

    /// Makes at least `n` bytes available after `pos`, unless the source ends first. Returns
    /// whether they are.
    fn fill(&mut self, n: usize) -> io::Result<bool> {
        if self.buf.len() - self.pos >= n {
            return Ok(true);
        }
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.base += self.pos as u64;
            self.pos = 0;
        }
        while self.buf.len() < n && !self.eof {
            let have = self.buf.len();
            let want = (n - have).max(READ_CHUNK);
            self.buf.resize(have + want, 0);
            let got = loop {
                match self.inner.read(self.buf.get_mut(have..).unwrap_or_default()) {
                    Ok(got) => break got,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
                    Err(e) => {
                        self.buf.truncate(have);
                        return Err(e);
                    },
                }
            };
            self.buf.truncate(have + got);
            if got == 0 {
                self.eof = true;
            }
        }
        Ok(self.buf.len() >= n)
    }

    /// The next valid page, or `None` at the end of the source.
    pub(crate) fn next_page(&mut self) -> io::Result<Option<PageRef<'_>>> {
        let mut need = super::page::HEADER_LEN;
        loop {
            if !self.fill(need)? {
                // Not enough bytes left for what the page declares: a truncated end, or garbage
                // that only looked like a header. Search on from the next byte.
                if self.buf.len() - self.pos < super::page::HEADER_LEN {
                    self.pos = self.buf.len();
                    return Ok(None);
                }
                if !self.skip_to_capture() {
                    self.pos = self.buf.len();
                    return Ok(None);
                }
                need = super::page::HEADER_LEN;
                continue;
            }
            match check_page(self.buf.get(self.pos..).unwrap_or_default()) {
                PageCheck::Page(header) => {
                    let start = self.pos;
                    self.pos += header.len();
                    return Ok(Some(PageRef {
                        header,
                        bytes: self.buf.get(start..self.pos).unwrap_or_default(),
                        offset: self.base + start as u64,
                    }));
                },
                PageCheck::NeedMore(n) => need = n,
                PageCheck::Invalid => {
                    if !self.skip_to_capture() {
                        // No capture pattern in the buffer: keep its last three bytes, which
                        // could start one, and read on.
                        let keep = self.buf.len().saturating_sub(3).max(self.pos);
                        self.pos = keep;
                        if self.eof && self.buf.len() - self.pos < super::page::HEADER_LEN {
                            self.pos = self.buf.len();
                            return Ok(None);
                        }
                        need = (self.buf.len() - self.pos) + 1;
                        continue;
                    }
                    need = super::page::HEADER_LEN;
                },
            }
        }
    }

    /// Moves `pos` to the next capture pattern after it in the buffer. Returns false, leaving
    /// `pos` alone, when the buffer holds none.
    fn skip_to_capture(&mut self) -> bool {
        let from = self.pos + 1;
        let found = self
            .buf
            .get(from..)
            .and_then(|rest| rest.windows(CAPTURE.len()).position(|w| w == CAPTURE));
        match found {
            Some(off) => {
                self.pos = from + off;
                true
            },
            None => false,
        }
    }

    /// Gives back the source.
    #[allow(dead_code)]
    pub(crate) fn into_inner(self) -> R {
        self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::super::page::PageWriter;
    use super::*;

    #[test]
    fn finds_pages_through_garbage_and_stops_at_truncation() {
        let mut w = PageWriter::new(3, 200);
        let mut stream = Vec::new();
        for i in 0..20u64 {
            w.push(&mut stream, &vec![i as u8; 150 + i as usize * 40], i, i == 19);
        }
        let mut data = b"junk OggS bytes".to_vec();
        data.extend_from_slice(&stream);
        // Corrupt one page in the middle.
        let mid = data.len() / 2;
        data[mid] ^= 0xFF;
        data.truncate(data.len() - 5);
        let mut r = PageReader::new(std::io::Cursor::new(&data)).unwrap();
        let mut count = 0;
        let mut last_offset = 0;
        while let Some(p) = r.next_page().unwrap() {
            assert!(p.offset >= last_offset);
            last_offset = p.offset;
            count += 1;
        }
        assert!(count > 5 && count < 30, "{count}");
        // Seeking back finds the same first page.
        r.seek_to(0).unwrap();
        assert_eq!(r.next_page().unwrap().unwrap().offset, 15);
    }
}


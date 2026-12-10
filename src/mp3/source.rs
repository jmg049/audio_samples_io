//! The byte side of MP3 reading: a buffered window over the source, the tags around the audio,
//! and the frame scan.
//!
//! Every offset here is absolute, in the source's own byte positions. The window never reads
//! past the end of the audio (the start of any tag at the end), so a false frame sync inside a
//! tag cannot be taken for audio.

use std::io::{self, Read, Seek, SeekFrom};

use rump3::{FrameHeader, FrameScanner, Layer, MAX_FRAME_BYTES};

use crate::error::{Error, Result};
use crate::format::Format;

/// Bytes past a frame's start that the scan and the decoder may look at: the longest frame, then
/// the next frame's header (to confirm a sync, or to find a free-format frame's length).
pub(super) const MARGIN: usize = MAX_FRAME_BYTES + 8;

/// Bytes the scan asks the window for: several frames, so that it moves forward by more than
/// [`MARGIN`] each time it runs out.
const SCAN_BYTES: usize = 4 * MARGIN;

/// Bytes read from the source at a time.
const CHUNK: usize = 64 * 1024;

/// A buffer over the bytes `[base, base + buf.len())` of a source, which reads ahead in large
/// blocks and stops at `end`.
pub(super) struct Window<R> {
    reader: R,
    buf: Vec<u8>,
    base: u64,
    end: u64,
    /// The reader's position, where it is known.
    reader_pos: Option<u64>,
}

impl<R: Read + Seek> Window<R> {
    /// A window over `reader` that reads no further than `end`.
    pub(super) fn new(reader: R, end: u64) -> Self {
        Window {
            reader,
            buf: Vec::new(),
            base: 0,
            end,
            reader_pos: None,
        }
    }

    /// The end of the audio: the window reads nothing at or past it.
    pub(super) const fn end(&self) -> u64 {
        self.end
    }

    /// The bytes from `at` on: at least `need` of them, or all up to the end of the audio.
    pub(super) fn get(&mut self, at: u64, need: usize) -> io::Result<&[u8]> {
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
    pub(super) fn into_inner(self) -> R {
        self.reader
    }

    /// The source.
    pub(super) const fn reader(&self) -> &R {
        &self.reader
    }
}

/// One frame found by the scan.
#[derive(Debug, Clone, Copy)]
pub(super) struct Found {
    /// Absolute offset of the frame's header.
    pub(super) offset: u64,
    /// Frame length in bytes, at most [`MAX_FRAME_BYTES`].
    pub(super) len: usize,
    pub(super) header: FrameHeader,
    /// Layer III `main_data_begin` and main data length; 0 for Layers I and II.
    pub(super) main_data_begin: u16,
    pub(super) main_data_len: u16,
}

/// Where the frame scan is in a stream.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scan {
    /// The next byte to look at.
    pub(super) pos: u64,
    /// The stream's first frame header, once found: frames of another stream are garbage.
    pub(super) first: Option<FrameHeader>,
    /// The unpadded free-format frame length, once found.
    pub(super) free_len: Option<usize>,
}

/// The next frame at or after `scan.pos`, skipping garbage, as one `rump3::FrameScanner` over the
/// whole stream would find it. Moves the scan past the frame; `None` at the end of the audio.
pub(super) fn next_frame<R: Read + Seek>(window: &mut Window<R>, scan: &mut Scan) -> Result<Option<Found>> {
    loop {
        if scan.pos.saturating_add(4) > window.end() {
            return Ok(None);
        }
        let at = scan.pos;
        let avail = window.get(at, SCAN_BYTES)?.len();
        // Read after the fill: a source found shorter than measured moves the end.
        let at_end = at + avail as u64 >= window.end();
        let data = window.get(at, SCAN_BYTES)?;
        let mut scanner = match scan.first {
            Some(first) => FrameScanner::continuing(data, 0, first, scan.free_len),
            None => FrameScanner::new(data, 0),
        };
        let found = scanner.next();
        let free_len = scanner.free_format_len();
        match found {
            Some(r) if at_end || r.offset + MARGIN <= avail => {
                scan.pos = at + (r.offset + r.len) as u64;
                scan.first = scan.first.or(Some(r.header));
                scan.free_len = scan.free_len.or(free_len);
                return Ok(Some(Found {
                    offset: at + r.offset as u64,
                    len: r.len,
                    header: r.header,
                    main_data_begin: r.main_data_begin,
                    main_data_len: r.main_data_len,
                }));
            },
            // Too near the end of what is buffered to be sure of: the garbage before it that the
            // scanner could judge is skipped, and the rest is scanned again with more data.
            Some(r) => scan.pos = at + r.offset.min(avail.saturating_sub(MARGIN)) as u64,
            None if at_end => return Ok(None),
            None => scan.pos = at + avail.saturating_sub(MARGIN).max(1) as u64,
        }
    }
}

/// The end of the audio in the source's bytes `[start, end)`: before any ID3v1, APEv2, Lyrics3
/// or appended ID3v2 tag at the end. A tag whose stated size does not fit is taken as audio.
pub(super) fn audio_end<R: Read + Seek>(reader: &mut R, start: u64, end: u64) -> io::Result<u64> {
    let mut end = end;
    let mut tail = [0u8; 160];
    loop {
        let avail = end - start;
        let n = usize::try_from(avail.min(tail.len() as u64)).unwrap_or(0);
        if n < 10 {
            return Ok(end);
        }
        let Some(t) = tail.get_mut(..n) else { return Ok(end) };
        reader.seek(SeekFrom::Start(end - n as u64))?;
        reader.read_exact(t)?;
        let t: &[u8] = t;
        let back = |k: usize| t.get(n.saturating_sub(k)..).filter(|_| k <= n).unwrap_or_default();
        let tag_len: Option<u64> = if back(128).starts_with(b"TAG") {
            Some(128)
        } else if back(32).starts_with(b"APETAGEX") {
            // APEv2 footer: tag size (with the footer, without the header) at 12, flags at 20.
            let f = back(32);
            let size = le32(f.get(12..16));
            let flags = le32(f.get(20..24));
            let header = if flags & (1 << 31) != 0 { 32 } else { 0 };
            Some(u64::from(size) + header).filter(|&l| l >= 32)
        } else if back(10).starts_with(b"3DI") {
            // ID3v2 footer: syncsafe body size, plus header and footer.
            let f = back(10);
            let size = f
                .get(6..10)
                .map_or(0, |b| b.iter().fold(0u64, |acc, &x| (acc << 7) | u64::from(x & 0x7F)));
            Some(size + 20)
        } else if back(9) == b"LYRICS200" {
            // Lyrics3 v2: six decimal digits of size before the end marker.
            let digits = back(15).get(..6).unwrap_or_default();
            std::str::from_utf8(digits)
                .ok()
                .and_then(|d| d.parse::<u64>().ok())
                .map(|size| size + 15)
        } else {
            None
        };
        match tag_len {
            Some(len) if len <= avail => end -= len,
            _ => return Ok(end),
        }
    }
}

/// A little-endian `u32` from four bytes, 0 when they are missing.
fn le32(b: Option<&[u8]>) -> u32 {
    match b {
        Some(&[a, b, c, d]) => u32::from_le_bytes([a, b, c, d]),
        _ => 0,
    }
}

/// The offset of the first byte after any ID3v2 tags at `pos`.
pub(super) fn skip_id3v2<R: Read + Seek>(window: &mut Window<R>, mut pos: u64) -> Result<u64> {
    loop {
        let head = window.get(pos, 10)?;
        if head.len() < 10 || !head.starts_with(b"ID3") {
            return Ok(pos);
        }
        let len = rump3::id3v2_len(head);
        if len == 0 {
            return Ok(pos);
        }
        pos = pos.saturating_add(len as u64);
    }
}

/// The frames `rump3`'s decoder drops at the start of a stream because their bit-reservoir data
/// is missing (a stream cut out of a longer one), found from the frames' headers: the decoder
/// refuses a frame whose `main_data_begin` reaches further back than the main data banked so
/// far, at most 511 bytes.
pub(super) fn leading_underflow(frames: impl Iterator<Item = (Layer, u16, u16)>) -> usize {
    let mut banked = 0usize;
    let mut lead = 0;
    for (layer, main_data_begin, main_data_len) in frames {
        if layer != Layer::Layer3 || usize::from(main_data_begin) <= banked {
            break;
        }
        lead += 1;
        banked = (banked + usize::from(main_data_len)).min(511);
    }
    lead
}

/// The error for a source with no MPEG audio frame.
pub(super) fn no_frames() -> Error {
    Error::malformed(Some(Format::Mp3), "no MPEG audio frame found")
}

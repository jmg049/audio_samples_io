#![deny(clippy::indexing_slicing)]
//! ADTS: the header in front of each access unit of a bare AAC stream (ISO/IEC 13818-7 and
//! 14496-3), and the scan that finds the access units.

use std::io::{Read, Seek};

use super::Unit;
use crate::error::{Error, Result};
use crate::format::Format;
use crate::window::Window;

/// Bytes of a header without a CRC.
pub(super) const HEADER_LEN: usize = 7;

/// The longest frame the 13-bit length field can state.
pub(super) const MAX_FRAME_LEN: usize = 8191;

/// Bytes the scan asks the window for at least.
const SCAN_BYTES: usize = 4 * MAX_FRAME_LEN;

/// What every frame of one stream has in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stream {
    /// The audio object type minus one: 1 for AAC-LC.
    pub(super) profile: u8,
    /// Index into the table of sample rates.
    pub(super) rate_index: u8,
    /// Channel configuration, 0 to 7.
    pub(super) channels: u8,
}

/// One frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Header {
    stream: Stream,
    /// Frame length in bytes, header included.
    frame_len: usize,
    /// Header length in bytes, with the CRC when there is one.
    header_len: usize,
    /// Access units in the frame.
    blocks: u8,
}

impl Header {
    /// The header at the start of `data`, or `None` when the bytes are not one.
    fn parse(data: &[u8]) -> Option<Header> {
        let &[0xFF, b1, b2, b3, b4, b5, b6, ..] = data else {
            return None;
        };
        // The rest of the sync word, then layer 0.
        if b1 & 0xF6 != 0xF0 {
            return None;
        }
        let header_len = if b1 & 1 == 1 { HEADER_LEN } else { HEADER_LEN + 2 };
        let rate_index = (b2 >> 2) & 0xF;
        let frame_len = usize::from(b3 & 3) << 11 | usize::from(b4) << 3 | usize::from(b5 >> 5);
        if rate_index > 12 || frame_len < header_len {
            return None;
        }
        Some(Header {
            stream: Stream {
                profile: b2 >> 6,
                rate_index,
                channels: (b2 & 1) << 2 | b3 >> 6,
            },
            frame_len,
            header_len,
            blocks: (b6 & 3) + 1,
        })
    }
}

/// The header of a frame that holds one access unit of `unit_len` bytes, or `None` when the length
/// does not fit.
pub(super) fn header(stream: Stream, unit_len: usize) -> Option<[u8; HEADER_LEN]> {
    let len = unit_len.checked_add(HEADER_LEN).filter(|&l| l <= MAX_FRAME_LEN)?;
    Some([
        0xFF,
        // MPEG-4, layer 0, no CRC.
        0xF1,
        stream.profile << 6 | stream.rate_index << 2 | stream.channels >> 2,
        (stream.channels & 3) << 6 | (len >> 11) as u8,
        (len >> 3) as u8,
        // The low length bits, then buffer fullness 0x7FF (variable rate), then one access unit.
        (len as u8 & 7) << 5 | 0x1F,
        0xFC,
    ])
}

/// Where the scan is in a stream.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scan {
    /// The next byte to look at.
    pub(super) pos: u64,
    /// What the stream's first frame states.
    pub(super) stream: Option<Stream>,
}

/// The next access unit at or after `scan.pos`, skipping bytes that start no frame. A frame counts
/// when the next one follows it, or it ends the stream. Moves the scan past it; `None` at the end.
pub(super) fn next_unit<R: Read + Seek>(window: &mut Window<R>, scan: &mut Scan) -> Result<Option<Unit>> {
    loop {
        let at = scan.pos;
        if at.saturating_add(HEADER_LEN as u64) > window.end() {
            return Ok(None);
        }
        let data = window.get(at, MAX_FRAME_LEN + HEADER_LEN)?;
        let found = Header::parse(data).filter(|h| match data.get(h.frame_len..) {
            // The stream ends inside this frame.
            None => false,
            Some(rest) if rest.len() < HEADER_LEN => true,
            Some(rest) => Header::parse(rest).is_some() || scan.stream == Some(h.stream),
        });
        let Some(h) = found else {
            let data = window.get(at, SCAN_BYTES)?;
            let sync = data.iter().skip(1).position(|&b| b == 0xFF);
            scan.pos = at + sync.map_or(data.len().max(1), |i| i + 1) as u64;
            continue;
        };
        let stream = *scan.stream.get_or_insert(h.stream);
        if h.stream != stream {
            return Err(malformed_at(
                at,
                "the stream changes its profile, sample rate or channel count",
            ));
        }
        if h.blocks != 1 {
            return Err(Error::unsupported(
                Some(Format::Adts),
                "ADTS frames that hold several access units",
            ));
        }
        scan.pos = at + h.frame_len as u64;
        return Ok(Some(Unit {
            offset: at + h.header_len as u64,
            len: (h.frame_len - h.header_len) as u32,
        }));
    }
}

/// The offset of the first byte after any ID3v2 tags at `pos`.
pub(super) fn skip_id3v2<R: Read + Seek>(window: &mut Window<R>, mut pos: u64) -> Result<u64> {
    loop {
        let &[b'I', b'D', b'3', _, _, flags, s0, s1, s2, s3, ..] = window.get(pos, 10)? else {
            return Ok(pos);
        };
        let size = [s0, s1, s2, s3]
            .iter()
            .fold(0u64, |acc, &b| acc << 7 | u64::from(b & 0x7F));
        let footer = if flags & 0x10 == 0 { 0 } else { 10 };
        pos = pos.saturating_add(10 + size + footer);
    }
}

fn malformed_at(offset: u64, what: &'static str) -> Error {
    Error::Malformed(Box::new(crate::error::Malformed {
        format: Some(Format::Adts),
        offset: Some(offset),
        what: what.into(),
        source: None,
    }))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    const LC_STEREO: Stream = Stream {
        profile: 1,
        rate_index: 4,
        channels: 2,
    };

    fn frame(stream: Stream, body: &[u8]) -> Vec<u8> {
        let mut out = header(stream, body.len()).unwrap().to_vec();
        out.extend_from_slice(body);
        out
    }

    fn scan(bytes: &[u8]) -> Result<Vec<Unit>> {
        let mut window = Window::new(Cursor::new(bytes), bytes.len() as u64);
        let mut scan = Scan { pos: 0, stream: None };
        let mut units = Vec::new();
        while let Some(u) = next_unit(&mut window, &mut scan)? {
            units.push(u);
        }
        Ok(units)
    }

    #[test]
    fn headers_round_trip() {
        for channels in 1..8 {
            for rate_index in 0..13 {
                for len in [0, 1, 255, 256, 2040, MAX_FRAME_LEN - HEADER_LEN] {
                    let stream = Stream {
                        profile: 1,
                        rate_index,
                        channels,
                    };
                    let h = Header::parse(&header(stream, len).unwrap()).unwrap();
                    assert_eq!((h.stream, h.frame_len, h.blocks), (stream, len + HEADER_LEN, 1));
                }
            }
        }
        assert_eq!(header(LC_STEREO, MAX_FRAME_LEN), None);
    }

    #[test]
    fn scan_skips_garbage_and_drops_a_cut_frame() {
        let mut bytes = vec![0xFF, 0xF1, 0x50, 0xFF, 0x00];
        let a = bytes.len() + HEADER_LEN;
        bytes.extend(frame(LC_STEREO, &[1; 100]));
        bytes.extend([0xFF, 0x00, 0xFF]);
        let b = bytes.len() + HEADER_LEN;
        bytes.extend(frame(LC_STEREO, &[2; 50]));
        let c = bytes.len() + HEADER_LEN;
        bytes.extend(frame(LC_STEREO, &[3; 60]));
        let cut = frame(LC_STEREO, &[4; 80]);
        bytes.extend_from_slice(&cut[..40]);
        let units = scan(&bytes).unwrap();
        let expected = [(a, 100), (b, 50), (c, 60)].map(|(offset, len)| Unit {
            offset: offset as u64,
            len,
        });
        // The first frame is followed by garbage, so nothing confirms it before the stream is known.
        assert_eq!(units, expected[1..]);
    }

    #[test]
    fn a_stream_that_changes_is_an_error() {
        let mut bytes = frame(LC_STEREO, &[1; 10]);
        bytes.extend(frame(
            Stream {
                channels: 1,
                ..LC_STEREO
            },
            &[1; 10],
        ));
        assert!(matches!(scan(&bytes), Err(Error::Malformed(_))));
    }
}

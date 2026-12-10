//! Ogg pages (RFC 3533): the CRC, the page header, packet assembly from page bodies, and a page
//! writer.

/// The capture pattern that starts every page.
pub(crate) const CAPTURE: [u8; 4] = *b"OggS";

/// Bytes of the fixed page header before the segment table.
pub(crate) const HEADER_LEN: usize = 27;

/// The largest page: header, 255 lacing values and 255 segments of 255 bytes.
pub(crate) const MAX_PAGE_LEN: usize = HEADER_LEN + 255 + 255 * 255;

/// The granule position of a page on which no packet completes.
pub(crate) const NO_GRANULE: u64 = u64::MAX;

/// Header flag: the page's first packet continues from the previous page.
const FLAG_CONTINUED: u8 = 0x01;
/// Header flag: first page of a logical stream.
const FLAG_BOS: u8 = 0x02;
/// Header flag: last page of a logical stream.
const FLAG_EOS: u8 = 0x04;

/// The Ogg CRC-32: polynomial `0x04C11DB7`, not reflected, zero initial value, no final XOR.
mod crc {
    const POLY: u32 = 0x04C1_1DB7;

    /// Eight tables for slice-by-8: `TABLES[k][b]` is the CRC of byte `b` followed by `k` zero
    /// bytes.
    #[allow(clippy::indexing_slicing)] // Compile-time loops over the tables' own bounds.
    static TABLES: [[u32; 256]; 8] = {
        let mut t = [[0u32; 256]; 8];
        let mut i = 0;
        while i < 256 {
            let mut r = (i as u32) << 24;
            let mut bit = 0;
            while bit < 8 {
                r = if r & 0x8000_0000 != 0 { (r << 1) ^ POLY } else { r << 1 };
                bit += 1;
            }
            t[0][i] = r;
            i += 1;
        }
        let mut k = 1;
        while k < 8 {
            let mut i = 0;
            while i < 256 {
                let prev = t[k - 1][i];
                t[k][i] = (prev << 8) ^ t[0][(prev >> 24) as usize];
                i += 1;
            }
            k += 1;
        }
        t
    };

    /// The CRC of `data`, continuing from `crc`.
    #[allow(clippy::indexing_slicing)] // Every index is a byte value, below 256.
    pub(crate) fn update(mut crc: u32, data: &[u8]) -> u32 {
        let t = &TABLES;
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let hi = crc ^ u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
            crc = t[7][(hi >> 24) as usize]
                ^ t[6][((hi >> 16) & 0xFF) as usize]
                ^ t[5][((hi >> 8) & 0xFF) as usize]
                ^ t[4][(hi & 0xFF) as usize]
                ^ t[3][usize::from(c[4])]
                ^ t[2][usize::from(c[5])]
                ^ t[1][usize::from(c[6])]
                ^ t[0][usize::from(c[7])];
        }
        for &b in chunks.remainder() {
            crc = (crc << 8) ^ t[0][usize::from((crc >> 24) as u8 ^ b)];
        }
        crc
    }

    #[cfg(test)]
    mod tests {
        use super::update;

        #[test]
        fn known_vectors() {
            assert_eq!(update(0, b""), 0);
            assert_eq!(update(0, &[1]), super::POLY);
            assert_eq!(update(0, b"OggS"), 0x5FB0_A94F);
            assert_eq!(update(0, b"123456789"), 0x89A1_897F);
            let long: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
            // Byte at a time against slice-by-8.
            let mut slow = 0u32;
            for &b in &long {
                slow = update(slow, &[b]);
            }
            assert_eq!(update(0, &long), slow);
        }
    }
}

pub(crate) use crc::update as crc32;

/// The fields of a page header, with the lengths of its segment table and body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageHeader {
    pub(crate) continued: bool,
    pub(crate) bos: bool,
    pub(crate) eos: bool,
    pub(crate) granule: u64,
    pub(crate) serial: u32,
    pub(crate) sequence: u32,
    /// Lacing values in the segment table.
    pub(crate) segments: usize,
    /// Bytes in the body.
    pub(crate) body_len: usize,
}

impl PageHeader {
    /// Bytes the whole page takes.
    pub(crate) const fn len(&self) -> usize {
        HEADER_LEN + self.segments + self.body_len
    }
}

/// What [`check_page`] found at the start of a buffer.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PageCheck {
    /// A whole page whose CRC matches.
    Page(PageHeader),
    /// The bytes so far could start a page; this many bytes are needed to tell.
    NeedMore(usize),
    /// No valid page starts here.
    Invalid,
}

/// Checks whether `data` starts with a whole, valid page: capture pattern, version 0, a segment
/// table and body inside `data`, and a matching CRC. This is the validation boundary for pages:
/// after it, the segment table and body ranges are proven inside `data`.
pub(crate) fn check_page(data: &[u8]) -> PageCheck {
    let Some(header) = data.first_chunk::<HEADER_LEN>() else {
        return PageCheck::NeedMore(HEADER_LEN);
    };
    if header[..4] != CAPTURE || header[4] != 0 {
        return PageCheck::Invalid;
    }
    let flags = header[5];
    let segments = usize::from(header[26]);
    let Some(table) = data.get(HEADER_LEN..HEADER_LEN + segments) else {
        return PageCheck::NeedMore(HEADER_LEN + segments);
    };
    let body_len: usize = table.iter().map(|&v| usize::from(v)).sum();
    let total = HEADER_LEN + segments + body_len;
    let Some(page) = data.get(..total) else {
        return PageCheck::NeedMore(total);
    };
    let declared = u32::from_le_bytes([header[22], header[23], header[24], header[25]]);
    let mut crc = crc32(0, page.get(..22).unwrap_or_default());
    crc = crc32(crc, &[0; 4]);
    crc = crc32(crc, page.get(26..).unwrap_or_default());
    if crc != declared {
        return PageCheck::Invalid;
    }
    let granule = [
        header[6], header[7], header[8], header[9], header[10], header[11], header[12], header[13],
    ];
    PageCheck::Page(PageHeader {
        continued: flags & FLAG_CONTINUED != 0,
        bos: flags & FLAG_BOS != 0,
        eos: flags & FLAG_EOS != 0,
        granule: u64::from_le_bytes(granule),
        serial: u32::from_le_bytes([header[14], header[15], header[16], header[17]]),
        sequence: u32::from_le_bytes([header[18], header[19], header[20], header[21]]),
        segments,
        body_len,
    })
}

/// The first packet of a page (all of it, or as much of it as the page holds), for codec
/// identification. `page` is a whole page that [`check_page`] accepted.
pub(crate) fn first_packet<'a>(page: &'a [u8], header: &PageHeader) -> &'a [u8] {
    let table = page.get(HEADER_LEN..HEADER_LEN + header.segments).unwrap_or_default();
    let body = page.get(HEADER_LEN + header.segments..).unwrap_or_default();
    let mut len = 0;
    for &lacing in table {
        len += usize::from(lacing);
        if lacing < 255 {
            break;
        }
    }
    body.get(..len).unwrap_or(body)
}

/// A packet completed on a page, as a range of [`Assembler`]'s buffer.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    /// The page's granule position, on the last packet completed on the page.
    granule: Option<u64>,
}

/// A packet handed out by [`Assembler::next_packet`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Packet<'a> {
    pub(crate) data: &'a [u8],
    /// The granule position of the page this packet completed on, if it is the last packet to
    /// complete there and the page has one.
    pub(crate) granule: Option<u64>,
    /// The page this packet completed on is the stream's last.
    pub(crate) eos: bool,
}

/// Defensive cap on one packet: real Vorbis packets are a few kilobytes; a packet past this is
/// garbage and is dropped whole.
const MAX_PACKET_LEN: usize = 16 * 1024 * 1024;

/// Joins the page bodies of one logical stream back into packets.
///
/// Follows RFC 3533's continuity rules: a packet spanning pages is dropped, never returned in
/// part, when a page is missing (a sequence gap) or the continued flag disagrees with what came
/// before. All buffers are reused, so assembly allocates nothing once warm.
#[derive(Debug, Default)]
pub(crate) struct Assembler {
    /// Bytes of a packet that continues onto the next page.
    partial: Vec<u8>,
    have_partial: bool,
    poisoned: bool,
    last_sequence: Option<u32>,
    /// Packets completed on the current page, back to back.
    data: Vec<u8>,
    spans: Vec<Span>,
    next: usize,
    /// The last page ingested ends the stream.
    page_eos: bool,
}

impl Assembler {
    /// Forgets any partial packet and the sequence history, as after a seek.
    pub(crate) fn reset(&mut self) {
        self.partial.clear();
        self.have_partial = false;
        self.poisoned = false;
        self.last_sequence = None;
        self.data.clear();
        self.spans.clear();
        self.next = 0;
    }

    /// True when every packet of the last page has been handed out.
    pub(crate) fn is_drained(&self) -> bool {
        self.next >= self.spans.len()
    }

    /// Splits one page into packets, replacing those of the previous page. `page` is a whole
    /// page that [`check_page`] accepted with `header`.
    pub(crate) fn ingest(&mut self, page: &[u8], header: &PageHeader) {
        self.data.clear();
        self.spans.clear();
        self.next = 0;
        self.page_eos = header.eos;
        let consecutive = self
            .last_sequence
            .is_none_or(|prev| header.sequence == prev.wrapping_add(1));
        self.last_sequence = Some(header.sequence);
        let mut drop_tail = header.continued && (!consecutive || !self.have_partial);
        if !consecutive || header.continued != self.have_partial {
            self.partial.clear();
            self.have_partial = false;
            self.poisoned = false;
        }
        let table = page.get(HEADER_LEN..HEADER_LEN + header.segments).unwrap_or_default();
        let mut body = page.get(HEADER_LEN + header.segments..).unwrap_or_default();
        // Start of the packet being collected in `data`, when it began on this page.
        let mut start: Option<usize> = None;
        for &lacing in table {
            let len = usize::from(lacing);
            let (segment, rest) = body.split_at(len.min(body.len()));
            body = rest;
            if drop_tail {
                if lacing < 255 {
                    drop_tail = false;
                }
                continue;
            }
            if self.have_partial {
                // Continuing a packet from earlier pages.
                if self.partial.len() + len > MAX_PACKET_LEN {
                    self.poisoned = true;
                    self.partial.clear();
                }
                if !self.poisoned {
                    self.partial.extend_from_slice(segment);
                }
                if lacing < 255 {
                    self.have_partial = false;
                    if !std::mem::take(&mut self.poisoned) {
                        let s = self.data.len();
                        self.data.extend_from_slice(&self.partial);
                        self.spans.push(Span {
                            start: s,
                            end: self.data.len(),
                            granule: None,
                        });
                    }
                    self.partial.clear();
                }
                continue;
            }
            let s = *start.get_or_insert(self.data.len());
            self.data.extend_from_slice(segment);
            if lacing < 255 {
                self.spans.push(Span {
                    start: s,
                    end: self.data.len(),
                    granule: None,
                });
                start = None;
            }
        }
        // A packet left open at the end of the page continues on the next one.
        if let Some(s) = start {
            self.partial.clear();
            self.partial.extend_from_slice(self.data.get(s..).unwrap_or_default());
            self.data.truncate(s);
            self.have_partial = true;
        }
        if header.granule != NO_GRANULE
            && let Some(last) = self.spans.last_mut()
        {
            last.granule = Some(header.granule);
        }
    }

    /// The next packet completed on the last page ingested.
    pub(crate) fn next_packet(&mut self) -> Option<Packet<'_>> {
        let span = *self.spans.get(self.next)?;
        self.next += 1;
        Some(Packet {
            data: self.data.get(span.start..span.end).unwrap_or_default(),
            granule: span.granule,
            eos: self.page_eos,
        })
    }
}

/// Builds the pages of one logical stream.
///
/// A page ends when it holds 255 segments, when its body reaches the size limit after a packet
/// completes, or on [`flush`](Self::flush). The writer keeps the sequence numbers and the
/// continued, first-page and last-page flags.
#[derive(Debug)]
pub(crate) struct PageWriter {
    serial: u32,
    sequence: u32,
    segments: Vec<u8>,
    body: Vec<u8>,
    granule: u64,
    continued: bool,
    first: bool,
    max_body: usize,
}

impl PageWriter {
    /// A writer for the stream `serial`, ending pages once `max_body` bytes of body are reached.
    pub(crate) fn new(serial: u32, max_body: usize) -> Self {
        PageWriter {
            serial,
            sequence: 0,
            segments: Vec::with_capacity(255),
            body: Vec::with_capacity(max_body + 255),
            granule: NO_GRANULE,
            continued: false,
            first: true,
            max_body,
        }
    }

    /// Appends one packet that ends at `granule`, writing finished pages into `out`. With `eos`,
    /// the page the packet ends on is the stream's last and is written at once.
    pub(crate) fn push(&mut self, out: &mut Vec<u8>, packet: &[u8], granule: u64, eos: bool) {
        let mut rest = packet;
        loop {
            // 255-byte segments and a final short one; a packet of a multiple of 255 bytes ends
            // with a zero-length segment.
            let take = rest.len().min(255);
            let (segment, tail) = rest.split_at(take);
            self.segments.push(take as u8);
            self.body.extend_from_slice(segment);
            rest = tail;
            let done = take < 255;
            if done {
                self.granule = granule;
            }
            if self.segments.len() == 255 {
                self.emit(out, eos && done);
                self.continued = !done;
                if done {
                    return;
                }
            }
            if done {
                break;
            }
        }
        if eos || self.body.len() >= self.max_body {
            self.emit(out, eos);
        }
    }

    /// Writes the page being filled, if it holds anything.
    pub(crate) fn flush(&mut self, out: &mut Vec<u8>) {
        if !self.segments.is_empty() {
            self.emit(out, false);
        }
    }

    /// Writes a last page with no packets, for a stream whose last packet was written without
    /// the end flag.
    pub(crate) fn end_empty(&mut self, out: &mut Vec<u8>, granule: u64) {
        self.flush(out);
        self.granule = granule;
        self.emit(out, true);
    }

    fn emit(&mut self, out: &mut Vec<u8>, eos: bool) {
        let mut flags = 0;
        if self.continued {
            flags |= FLAG_CONTINUED;
        }
        if self.first {
            flags |= FLAG_BOS;
        }
        if eos {
            flags |= FLAG_EOS;
        }
        let start = out.len();
        out.extend_from_slice(&CAPTURE);
        out.push(0);
        out.push(flags);
        out.extend_from_slice(&self.granule.to_le_bytes());
        out.extend_from_slice(&self.serial.to_le_bytes());
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.push(self.segments.len() as u8);
        out.extend_from_slice(&self.segments);
        out.extend_from_slice(&self.body);
        let crc = crc32(0, out.get(start..).unwrap_or_default());
        if let Some(field) = out.get_mut(start + 22..start + 26) {
            field.copy_from_slice(&crc.to_le_bytes());
        }
        self.sequence = self.sequence.wrapping_add(1);
        self.segments.clear();
        self.body.clear();
        self.granule = NO_GRANULE;
        self.continued = false;
        self.first = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(bytes: &[u8]) -> Vec<(PageHeader, &[u8])> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            match check_page(&bytes[at..]) {
                PageCheck::Page(h) => {
                    out.push((h, &bytes[at..at + h.len()]));
                    at += h.len();
                },
                other => panic!("bad page at {at}: {other:?}"),
            }
        }
        out
    }

    #[test]
    fn writer_and_assembler_round_trip_packets_of_every_size() {
        let sizes = [0usize, 1, 254, 255, 256, 510, 4000, 70_000, 3, 65_025];
        let packets: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| (0..n).map(|j| (i * 31 + j) as u8).collect())
            .collect();
        let mut w = PageWriter::new(7, 4096);
        let mut out = Vec::new();
        for (i, p) in packets.iter().enumerate() {
            w.push(&mut out, p, i as u64 * 10, i + 1 == packets.len());
        }
        let mut a = Assembler::default();
        let mut got = Vec::new();
        let mut granules = Vec::new();
        let all = pages(&out);
        assert!(all.first().unwrap().0.bos);
        assert!(all.last().unwrap().0.eos);
        for (h, page) in all {
            assert_eq!(h.serial, 7);
            a.ingest(page, &h);
            while let Some(p) = a.next_packet() {
                got.push(p.data.to_vec());
                granules.push(p.granule);
            }
        }
        assert_eq!(got, packets);
        assert_eq!(granules.last().copied().flatten(), Some(90));
    }

    #[test]
    fn corrupt_crc_is_invalid_and_missing_page_drops_spanning_packet() {
        let mut w = PageWriter::new(1, 100);
        let mut out = Vec::new();
        w.push(&mut out, &[1; 50], 1, false);
        // Spans three pages: 255 segments end a page.
        w.push(&mut out, &vec![2; 130_000], 2, false);
        w.push(&mut out, &[3; 10], 3, true);
        let all = pages(&out);
        let mut bad = all[0].1.to_vec();
        bad[30] ^= 1;
        assert_eq!(check_page(&bad), PageCheck::Invalid);
        assert!(matches!(check_page(&all[0].1[..20]), PageCheck::NeedMore(27)));
        assert!(all.len() >= 3, "{}", all.len());
        assert!(all[1].0.continued);
        // Skip the second page: the packet spanning it is lost, never returned in part.
        let mut a = Assembler::default();
        let mut got = Vec::new();
        for (i, (h, page)) in all.iter().enumerate() {
            if i == 1 {
                continue;
            }
            a.ingest(page, h);
            while let Some(p) = a.next_packet() {
                got.push(p.data.to_vec());
            }
        }
        assert!(got.iter().all(|p| p.iter().all(|&b| b != 2)));
        assert_eq!(got.last().unwrap(), &vec![3u8; 10]);
    }
}

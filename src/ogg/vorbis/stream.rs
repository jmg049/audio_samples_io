//! The Ogg Vorbis decoding core: links, granule positions, trimming and seeking.
//!
//! A physical stream is one or more links (chained streams), each with its own headers. Samples
//! are numbered by granule position within a link. Each link's decoded samples are trimmed to
//! `first_pos..last_granule`: `first_pos` comes from the first page carrying a granule position
//! (samples before position 0 are the encoder's lead-in, dropped as libvorbis does), and
//! `last_granule` from the link's last page (the encoder's padding past it is dropped). The
//! output is the links' trimmed samples back to back.

use std::collections::VecDeque;
use std::io::{Read, Seek};

use audio_samples::traits::StandardSample;
use ruvorbis::{VorbisDecoder, VorbisHeaders};

use crate::error::{Error, Result};
use crate::format::Format;
use crate::ogg::codec::OggCodec;
use crate::ogg::page::{Assembler, MAX_PAGE_LEN, first_packet};
use crate::ogg::reader::PageReader;

/// The most links a chained stream may have. Each link keeps its header packets in memory.
const MAX_LINKS: usize = 1 << 16;

/// Bytes read from the end of the stream to find its last granule position, doubled until a
/// page of the stream is found.
const TAIL_LEN: u64 = 64 * 1024;

/// A malformed-stream error for Ogg.
pub(crate) fn malformed(what: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::malformed(Some(Format::Ogg), what)
}

/// A malformed-stream error carrying a ruvorbis error.
fn codec_error<E>(what: &'static str, e: E) -> Error
where
    E: std::error::Error + Send + Sync + 'static,
{
    Error::Malformed(Box::new(crate::error::Malformed {
        format: Some(Format::Ogg),
        offset: None,
        what: format!("{what}: {e}").into(),
        source: Some(Box::new(e)),
    }))
}

/// One link of a chained stream: where it is, its header packets and its trimmed length.
#[derive(Debug, Clone)]
pub(crate) struct Link {
    pub(crate) serial: u32,
    /// The three header packets, parsed again when decoding enters the link.
    headers: [Vec<u8>; 3],
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    /// Where audio packets are read from, and how many header packets there are still to skip.
    data_start: u64,
    skip: usize,
    /// Offset where the link's pages end: the next link's first page, or the stream's end.
    end: u64,
    /// Granule position of the first sample the link's first packets output; negative when the
    /// encoder's lead-in is dropped.
    base: i64,
    /// Granule position of the first output sample (`base`, at least 0), and one past the last.
    first_pos: i64,
    last_granule: i64,
    /// Output frames before this link.
    frame_offset: u64,
    /// The link's sizes from its headers.
    pub(crate) block_sizes: [u16; 2],
}

impl Link {
    /// Frames the link outputs.
    pub(crate) fn frames(&self) -> u64 {
        u64::try_from(self.last_granule - self.first_pos).unwrap_or(0)
    }
}

/// A link's headers as read from its first pages.
struct OpenedLink {
    link: Link,
    headers: VorbisHeaders,
    /// Serials of every stream starting with the link, Vorbis or not.
    group: Vec<u32>,
}

/// Packets read past a seek point, up to the first that carries a granule position.
struct Anchor {
    packets: VecDeque<Vec<u8>>,
    /// Granule position of the end of the first packet.
    first_end: i64,
    /// The granule position came from the stream's last page, which may trim the last packet, so
    /// it does not give the packets' positions.
    eos: bool,
}

/// Decodes an Ogg Vorbis stream into planar samples, with exact lengths and seeks.
pub(crate) struct VorbisStream<R> {
    pages: PageReader<R>,
    asm: Assembler,
    links: Vec<Link>,
    /// The link being decoded, its headers and decoder.
    link: usize,
    headers: VorbisHeaders,
    decoder: Box<VorbisDecoder>,
    /// Header packets still to skip at the start of the link.
    skip: usize,
    /// Packets read while finding a granule position, decoded before the next page.
    queue: VecDeque<Vec<u8>>,
    /// Whether `abs` is known: false at a link start or after a seek until a granule is found.
    anchored: bool,
    /// Granule position of the next sample the decoder outputs.
    abs: i64,
    /// Samples before this granule position are dropped (the link's start, or a seek target).
    clip: i64,
    /// The link has output all its frames; its remaining packets are skipped.
    link_done: bool,
    /// The stream has ended: no more links.
    ended: bool,
    /// Decoded samples not yet delivered: planar in Vorbis channel order, `left_stride` apart.
    left: Vec<f32>,
    left_stride: usize,
    left_off: usize,
    left_len: usize,
    /// Output frame of the next frame delivered.
    position: u64,
    total: u64,
    channels: usize,
    sample_rate: u32,
    /// Output channel `c` is Vorbis channel `map[c]`.
    map: Vec<usize>,
    /// Bytes in the source, for the bit rate.
    source_len: u64,
    /// Offset of the stream's first byte in the source.
    start_offset: u64,
}

impl<R: Read + Seek> VorbisStream<R> {
    /// Reads the headers of every link, the first granule position of each and the last, and
    /// leaves the stream at its first frame. A stream of one link costs the header pages, the
    /// first audio page and one read of the stream's last 64 KiB; a chained stream is scanned
    /// page by page (headers only, nothing decoded) to find its links.
    pub(crate) fn open(reader: R) -> Result<Self> {
        let mut pages = PageReader::new(reader)?;
        let start_offset = pages.position();
        let mut asm = Assembler::default();
        let first = open_link(&mut pages, &mut asm, start_offset, 0)?;
        let source_len = pages.source_len()?;
        let mut link0 = first.link.clone();
        link0.base = first_position(&mut pages, &mut asm, &link0, &first.headers)?;
        link0.first_pos = link0.base.max(0);
        let links = match tail_granule(&mut pages, &link0, &first.group, source_len)? {
            Some(last) => {
                link0.last_granule = last;
                link0.end = source_len;
                vec![link0]
            },
            None => scan_links(&mut pages, &mut asm, start_offset, source_len, &first)?,
        };
        let total = links.iter().map(Link::frames).sum();
        let channels = usize::from(first.link.channels);
        let long = usize::from(first.link.block_sizes[1]);
        let mut stream = VorbisStream {
            pages,
            asm,
            decoder: Box::new(VorbisDecoder::new(&first.headers)),
            headers: first.headers,
            links,
            link: 0,
            skip: 0,
            queue: VecDeque::new(),
            anchored: false,
            abs: 0,
            clip: 0,
            link_done: false,
            ended: false,
            left: vec![0.0; channels * long / 2],
            left_stride: long / 2,
            left_off: 0,
            left_len: 0,
            position: 0,
            total,
            channels,
            sample_rate: first.link.sample_rate,
            map: vorbis_to_wave(channels),
            source_len: source_len.saturating_sub(start_offset),
            start_offset,
        };
        stream.enter_link(0, false)?;
        Ok(stream)
    }

    /// A stream over `reader`, which holds the same bytes, with this stream's links already
    /// known: no header, first-page or tail reads. It starts at frame 0.
    pub(crate) fn reopen<R2: Read + Seek>(&self, reader: R2) -> Result<VorbisStream<R2>> {
        let link0 = self.links.first().ok_or_else(|| malformed("no Vorbis stream"))?;
        let headers = if self.link == 0 {
            self.headers.clone()
        } else {
            parse_headers(link0)?
        };
        let mut stream = VorbisStream {
            pages: PageReader::new(reader)?,
            asm: Assembler::default(),
            decoder: Box::new(VorbisDecoder::new(&headers)),
            headers,
            links: self.links.clone(),
            link: 0,
            skip: 0,
            queue: VecDeque::new(),
            anchored: false,
            abs: 0,
            clip: 0,
            link_done: false,
            ended: false,
            left: vec![0.0; self.left.len()],
            left_stride: self.left_stride,
            left_off: 0,
            left_len: 0,
            position: 0,
            total: self.total,
            channels: self.channels,
            sample_rate: self.sample_rate,
            map: self.map.clone(),
            source_len: self.source_len,
            start_offset: self.start_offset,
        };
        stream.enter_link(0, false)?;
        Ok(stream)
    }

    pub(crate) fn channels(&self) -> usize {
        self.channels
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub(crate) fn total_frames(&self) -> u64 {
        self.total
    }

    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    pub(crate) fn links(&self) -> &[Link] {
        &self.links
    }

    /// Headers of the link being decoded.
    pub(crate) fn headers(&self) -> &VorbisHeaders {
        &self.headers
    }

    /// Bytes of the stream in the source.
    pub(crate) fn source_len(&self) -> u64 {
        self.source_len
    }

    /// Starts decoding link `index` at its first packet. With `parse`, its headers are parsed
    /// and a new decoder made for them.
    fn enter_link(&mut self, index: usize, parse: bool) -> Result<()> {
        let Some(link) = self.links.get(index) else {
            self.ended = true;
            return Ok(());
        };
        if parse {
            self.headers = parse_headers(link)?;
            *self.decoder = VorbisDecoder::new(&self.headers);
            let half = usize::from(link.block_sizes[1]) / 2;
            if half > self.left_stride {
                self.left = vec![0.0; self.channels * half];
                self.left_stride = half;
            }
        }
        self.link = index;
        self.pages.seek_to(link.data_start)?;
        self.asm.reset();
        self.skip = link.skip;
        self.queue.clear();
        // At the link's start the first packet only primes the decoder, and the samples after it
        // start at the link's base position.
        self.decoder.reset();
        self.anchored = true;
        self.abs = link.base;
        self.clip = link.first_pos;
        self.link_done = false;
        self.ended = false;
        self.left_len = 0;
        self.left_off = 0;
        Ok(())
    }

    /// Makes the assembler hold the link's next packet. Returns false when the link has no more
    /// (its end, the stream's end, or the next link's first page).
    fn fill_packet(&mut self) -> Result<bool> {
        let Some(link) = self.links.get(self.link) else {
            return Ok(false);
        };
        let serial = link.serial;
        loop {
            if !self.asm.is_drained() {
                if self.skip > 0 {
                    self.skip -= 1;
                    let _ = self.asm.next_packet();
                    continue;
                }
                return Ok(true);
            }
            let Some(page) = self.pages.next_page()? else {
                return Ok(false);
            };
            if page.header.bos {
                return Ok(false);
            }
            if page.header.serial == serial {
                self.asm.ingest(page.bytes, &page.header);
            }
        }
    }

    /// Moves to the next link once this one is done. Returns false at the stream's end.
    fn next_link(&mut self) -> Result<bool> {
        if self.link + 1 >= self.links.len() {
            self.ended = true;
            return Ok(false);
        }
        self.enter_link(self.link + 1, true)?;
        Ok(true)
    }

    /// Reads packets up to the first carrying a granule position, from the current position, and
    /// finds the granule position each will end at.
    fn read_anchor(&mut self) -> Result<Option<Anchor>> {
        let mut packets: VecDeque<Vec<u8>> = VecDeque::new();
        let mut sizes: Vec<usize> = Vec::new();
        loop {
            if !self.fill_packet()? {
                return Ok(None);
            }
            let Some(p) = self.asm.next_packet() else {
                continue;
            };
            let (granule, eos) = (p.granule, p.eos);
            if let Ok(size) = self.headers.packet_block_size(p.data) {
                packets.push_back(p.data.to_vec());
                sizes.push(size);
            }
            if let Some(g) = granule
                && !packets.is_empty()
            {
                let g = i64::try_from(g).map_err(|_| malformed(format!("granule position {g} is out of range")))?;
                let overlap: i64 = sizes
                    .iter()
                    .zip(sizes.iter().skip(1))
                    .map(|(a, b)| (a / 4 + b / 4) as i64)
                    .sum();
                return Ok(Some(Anchor {
                    packets,
                    first_end: g - overlap,
                    eos,
                }));
            }
        }
    }

    /// Finds the granule position of the next sample after a seek into the middle of a link:
    /// reads to the first granule position, decodes the first packet read (it outputs nothing
    /// after a reset), and queues the rest. Returns `None` when the link has no packet left, and
    /// otherwise whether the granule position came from the last page (see [`Anchor::eos`]).
    fn anchor(&mut self) -> Result<Option<bool>> {
        let Some(mut anchor) = self.read_anchor()? else {
            return Ok(None);
        };
        self.decoder.reset();
        if let Some(first) = anchor.packets.pop_front() {
            // Primes the overlap; a packet after a reset completes no samples.
            let _ = self.decoder.decode(&first);
        }
        self.queue = anchor.packets;
        self.abs = anchor.first_end;
        self.anchored = true;
        Ok(Some(anchor.eos))
    }

    /// Decodes the next frames into `out`, which holds `out.len() / channels` frames planar (all
    /// of channel 0, then channel 1, ...) in WAVE channel order, converted to `T`. Returns the
    /// frames written: all of them unless the stream ends first.
    pub(crate) fn read_planar<T: StandardSample>(&mut self, out: &mut [T]) -> Result<usize> {
        let frames = out.len() / self.channels.max(1);
        if frames == 0 {
            return Ok(0);
        }
        let mut channels: Vec<&mut [T]> = out.chunks_exact_mut(frames).collect();
        self.read_channels(&mut channels)
    }

    /// Decodes the next frames into `outs`, one slice per channel in WAVE order, all of the same
    /// length, converted to `T`. Returns the frames written: all of them unless the stream ends
    /// first.
    pub(crate) fn read_channels<T: StandardSample>(&mut self, outs: &mut [&mut [T]]) -> Result<usize> {
        let channels = self.channels;
        if outs.len() != channels {
            return Err(Error::invalid_input(format!(
                "{} output channels for a stream of {channels}",
                outs.len()
            )));
        }
        let frames = outs.first().map_or(0, |o| o.len());
        let mut done = self.take_left(outs, 0);
        while done < frames && !self.ended {
            if self.link_done {
                if !self.next_link()? {
                    break;
                }
                continue;
            }
            if !self.anchored {
                if self.anchor()?.is_none() {
                    // No granule position in the rest of the link: nothing more to output.
                    self.link_done = true;
                }
                continue;
            }
            let last = self.links.get(self.link).map_or(0, |l| l.last_granule);
            let decoded = if let Some(packet) = self.queue.pop_front() {
                self.decoder.decode(&packet)
            } else {
                if !self.fill_packet()? {
                    self.link_done = true;
                    continue;
                }
                match self.asm.next_packet() {
                    Some(p) => self.decoder.decode(p.data),
                    None => continue,
                }
            };
            // A packet the decoder rejects is skipped, as libvorbis does; it outputs nothing.
            let Ok(decoded) = decoded else {
                continue;
            };
            let n = decoded.frames() as i64;
            let lo = (self.clip - self.abs).clamp(0, n) as usize;
            let hi = (last - self.abs).clamp(0, n) as usize;
            self.abs += n;
            if self.abs >= last {
                self.link_done = true;
            }
            if lo >= hi {
                continue;
            }
            let take = (hi - lo).min(frames - done);
            for (c, &v) in self.map.iter().enumerate() {
                let Some(src) = decoded.channel(v).and_then(|s| s.get(lo..lo + take)) else {
                    continue;
                };
                let Some(dst) = outs.get_mut(c).and_then(|o| o.get_mut(done..done + take)) else {
                    continue;
                };
                convert_into(src, dst);
            }
            done += take;
            let rest = hi - lo - take;
            if rest > 0 {
                for v in 0..channels {
                    let src = decoded.channel(v).and_then(|s| s.get(lo + take..hi));
                    let dst = self.left.get_mut(v * self.left_stride..v * self.left_stride + rest);
                    if let (Some(src), Some(dst)) = (src, dst) {
                        dst.copy_from_slice(src);
                    }
                }
                self.left_off = 0;
                self.left_len = rest;
            }
        }
        self.position += done as u64;
        Ok(done)
    }

    /// Delivers buffered samples into `outs` from frame `done`; returns the new `done`.
    fn take_left<T: StandardSample>(&mut self, outs: &mut [&mut [T]], done: usize) -> usize {
        if self.left_len == 0 {
            return done;
        }
        let frames = outs.first().map_or(0, |o| o.len());
        let take = self.left_len.min(frames.saturating_sub(done));
        for (c, &v) in self.map.iter().enumerate() {
            let at = v * self.left_stride + self.left_off;
            let src = self.left.get(at..at + take);
            let dst = outs.get_mut(c).and_then(|o| o.get_mut(done..done + take));
            if let (Some(src), Some(dst)) = (src, dst) {
                convert_into(src, dst);
            }
        }
        self.left_off += take;
        self.left_len -= take;
        done + take
    }

    /// Moves to output frame `frame` (at most the length), so the next read starts there.
    pub(crate) fn seek(&mut self, frame: u64) -> Result<()> {
        if frame > self.total {
            return Err(Error::seek_error(format!(
                "frame {frame} is past the end ({} frames)",
                self.total
            )));
        }
        if frame == self.total {
            self.left_len = 0;
            self.queue.clear();
            self.ended = true;
            self.position = frame;
            return Ok(());
        }
        // The link holding the frame: the last starting at or before it with frames.
        let index = self
            .links
            .iter()
            .rposition(|l| l.frame_offset <= frame && l.frames() > 0)
            .unwrap_or(0);
        let Some(link) = self.links.get(index).cloned() else {
            return Err(malformed("no Vorbis stream"));
        };
        let target = link.first_pos + (frame - link.frame_offset) as i64;
        self.enter_link(index, index != self.link)?;
        // Start at least two long blocks before the target: the packet read first only primes
        // the decoder, and one packet that spans the start page may be dropped. Positions come
        // from the first granule position read; one from the last page does not give them (it
        // trims), so start earlier until it is not, or from the link's start.
        let mut margin = 2 * i64::from(link.block_sizes[1]);
        loop {
            if target - margin <= link.first_pos {
                break;
            }
            let at = self.bisect(&link, target - margin)?;
            if at <= link.data_start {
                // Bisection moved the page reader; start the link again.
                self.enter_link(index, false)?;
                break;
            }
            self.pages.seek_to(at)?;
            self.asm.reset();
            self.skip = 0;
            match self.anchor()? {
                Some(false) if self.abs <= target => break,
                _ => {},
            }
            margin = margin.saturating_mul(4);
            self.enter_link(index, false)?;
        }
        self.clip = target.max(link.first_pos);
        self.position = frame;
        Ok(())
    }

    /// The offset just after the last page of `link` whose granule position is at most `target`
    /// (the link's data start if there is none), by bisection over the link's bytes.
    fn bisect(&mut self, link: &Link, target: i64) -> Result<u64> {
        let mut lo = link.data_start;
        let mut hi = link.end;
        let mut best = link.data_start;
        // Bisect while the range is larger than a couple of pages, then scan.
        while hi.saturating_sub(lo) > 2 * MAX_PAGE_LEN as u64 {
            let mid = lo + (hi - lo) / 2;
            self.pages.seek_to(mid)?;
            let mut found = None;
            while let Some(page) = self.pages.next_page()? {
                if page.offset >= hi || page.header.bos {
                    break;
                }
                if page.header.serial == link.serial && page.header.granule != crate::ogg::page::NO_GRANULE {
                    found = Some((page.offset + page.bytes.len() as u64, page.header.granule));
                    break;
                }
            }
            match found {
                Some((end, g)) if i64::try_from(g).is_ok_and(|g| g <= target) => {
                    best = end;
                    lo = end;
                },
                _ => hi = mid,
            }
        }
        self.pages.seek_to(lo)?;
        while let Some(page) = self.pages.next_page()? {
            if page.offset >= hi || page.header.bos {
                break;
            }
            if page.header.serial == link.serial && page.header.granule != crate::ogg::page::NO_GRANULE {
                if i64::try_from(page.header.granule).is_ok_and(|g| g <= target) {
                    best = page.offset + page.bytes.len() as u64;
                } else {
                    break;
                }
            }
        }
        Ok(best)
    }

    /// Offset of the stream's first byte in the source.
    #[allow(dead_code)]
    pub(crate) fn start_offset(&self) -> u64 {
        self.start_offset
    }
}

/// Converts `src` into `dst`, which have the same length.
#[inline]
fn convert_into<T: StandardSample>(src: &[f32], dst: &mut [T]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = T::convert_from(s);
    }
}

/// Output channel order for `channels` channels: output channel `c` is Vorbis channel `map[c]`.
/// Vorbis orders 3 to 8 channels with the centre second (§4.3.9); WAVE puts it third and LFE
/// fourth. Beyond 8 channels the order is undefined and kept.
pub(crate) fn vorbis_to_wave(channels: usize) -> Vec<usize> {
    match channels {
        3 => vec![0, 2, 1],
        5 => vec![0, 2, 1, 3, 4],
        6 => vec![0, 2, 1, 5, 3, 4],
        7 => vec![0, 2, 1, 6, 5, 3, 4],
        8 => vec![0, 2, 1, 7, 5, 6, 3, 4],
        n => (0..n).collect(),
    }
}

/// The inverse of [`vorbis_to_wave`]: Vorbis channel `v` is WAVE channel `map[v]`.
pub(crate) fn wave_to_vorbis(channels: usize) -> Vec<usize> {
    let forward = vorbis_to_wave(channels);
    let mut inverse = vec![0; channels];
    for (wave, &vorbis) in forward.iter().enumerate() {
        if let Some(slot) = inverse.get_mut(vorbis) {
            *slot = wave;
        }
    }
    inverse
}

/// Parses a link's stored header packets.
fn parse_headers(link: &Link) -> Result<VorbisHeaders> {
    let [id, comments, setup] = &link.headers;
    VorbisHeaders::parse(id, comments, setup).map_err(|e| codec_error("invalid Vorbis headers", e))
}

/// Reads the headers of the link whose first page is at `at`: the BOS pages of every stream in
/// the link, then the three Vorbis header packets of the first Vorbis stream among them.
fn open_link<R: Read + Seek>(
    pages: &mut PageReader<R>,
    asm: &mut Assembler,
    at: u64,
    index: usize,
) -> Result<OpenedLink> {
    pages.seek_to(at)?;
    asm.reset();
    let mut group: Vec<u32> = Vec::new();
    let mut serial: Option<u32> = None;
    let mut first_other: Option<OggCodec> = None;
    let mut packets: Vec<Vec<u8>> = Vec::with_capacity(3);
    loop {
        let Some(page) = pages.next_page()? else {
            return Err(match serial {
                None if index == 0 => malformed("no Ogg page holds a Vorbis header"),
                _ => malformed("the stream ends inside the Vorbis headers"),
            });
        };
        if page.header.bos {
            if !packets.is_empty() {
                // A new link before this one's headers finished.
                return Err(malformed("the stream ends inside the Vorbis headers"));
            }
            if group.len() >= 256 {
                return Err(malformed("more than 256 logical streams start together"));
            }
            group.push(page.header.serial);
            if serial.is_none() {
                match OggCodec::identify(first_packet(page.bytes, &page.header)) {
                    OggCodec::Vorbis => serial = Some(page.header.serial),
                    other => {
                        first_other.get_or_insert(other);
                    },
                }
            }
        } else if serial.is_none() {
            let codec = first_other.map_or("no audio", OggCodec::name);
            return Err(Error::unsupported(
                Some(Format::Ogg),
                format!("link {index} of this Ogg file holds {codec}, not Vorbis"),
            ));
        }
        if Some(page.header.serial) != serial {
            continue;
        }
        asm.ingest(page.bytes, &page.header);
        let mut on_page = 0usize;
        let mut more = false;
        while let Some(p) = asm.next_packet() {
            if packets.len() < 3 {
                packets.push(p.data.to_vec());
                on_page += 1;
            } else {
                more = true;
                break;
            }
        }
        if packets.len() == 3 {
            let (data_start, skip) = if more {
                // Audio packets share the setup header's page: start there and skip the header
                // packets a fresh read of the page returns (a continued first packet is dropped).
                (page.offset, on_page - usize::from(page.header.continued))
            } else {
                (page.offset + page.bytes.len() as u64, 0)
            };
            let serial = page.header.serial;
            let mut it = packets.into_iter();
            let headers_raw = [
                it.next().unwrap_or_default(),
                it.next().unwrap_or_default(),
                it.next().unwrap_or_default(),
            ];
            let [id, comments, setup] = &headers_raw;
            let headers =
                VorbisHeaders::parse(id, comments, setup).map_err(|e| codec_error("invalid Vorbis headers", e))?;
            if headers.ident.channels == 0 || headers.ident.sample_rate == 0 {
                return Err(malformed(
                    "the Vorbis identification header gives no channels or no rate",
                ));
            }
            let link = Link {
                serial,
                sample_rate: headers.ident.sample_rate,
                channels: headers.ident.channels,
                block_sizes: headers.ident.block_sizes,
                headers: headers_raw,
                data_start,
                skip,
                end: 0,
                base: 0,
                first_pos: 0,
                last_granule: 0,
                frame_offset: 0,
            };
            return Ok(OpenedLink { link, headers, group });
        }
    }
}

/// The granule position of a link's first output sample: from the first page carrying a granule
/// position, less the samples its packets complete. Negative when the encoder's lead-in is to be
/// dropped.
fn first_position<R: Read + Seek>(
    pages: &mut PageReader<R>,
    asm: &mut Assembler,
    link: &Link,
    headers: &VorbisHeaders,
) -> Result<i64> {
    pages.seek_to(link.data_start)?;
    asm.reset();
    let mut skip = link.skip;
    let mut prev = 0usize;
    let mut overlap = 0i64;
    let mut any = false;
    while let Some(page) = pages.next_page()? {
        if page.header.bos {
            break;
        }
        if page.header.serial != link.serial {
            continue;
        }
        asm.ingest(page.bytes, &page.header);
        while let Some(p) = asm.next_packet() {
            if skip > 0 {
                skip -= 1;
                continue;
            }
            if let Ok(size) = headers.packet_block_size(p.data) {
                if any {
                    overlap += (prev / 4 + size / 4) as i64;
                }
                prev = size;
                any = true;
            }
            if let Some(g) = p.granule
                && any
            {
                let g = i64::try_from(g).map_err(|_| malformed(format!("granule position {g} is out of range")))?;
                // On the last page the granule position may trim the end instead, so a stream
                // that ends on its first audio page starts at 0 unless it says otherwise.
                return Ok(if p.eos { (g - overlap).max(0) } else { g - overlap });
            }
        }
    }
    // No audio page: the link is empty.
    Ok(0)
}

/// The last granule position of a stream of one link, from the end of the source. `None` when
/// the end holds pages of another link (a chained stream), which needs a scan.
fn tail_granule<R: Read + Seek>(
    pages: &mut PageReader<R>,
    link: &Link,
    group: &[u32],
    source_len: u64,
) -> Result<Option<i64>> {
    let mut window = TAIL_LEN;
    loop {
        let from = source_len.saturating_sub(window).max(link.data_start);
        pages.seek_to(from)?;
        let mut last = None;
        while let Some(page) = pages.next_page()? {
            if page.header.bos || !group.contains(&page.header.serial) {
                return Ok(None);
            }
            if page.header.serial == link.serial && page.header.granule != crate::ogg::page::NO_GRANULE {
                last = Some(page.header.granule);
            }
        }
        if let Some(g) = last {
            let g = i64::try_from(g).map_err(|_| malformed(format!("granule position {g} is out of range")))?;
            return Ok(Some(g.max(link.first_pos)));
        }
        if from <= link.data_start {
            // No audio page at all.
            return Ok(Some(link.first_pos));
        }
        window = window.saturating_mul(2);
    }
}

/// Finds every link of a chained stream by walking its pages from `start` (headers only, no
/// audio decoded). Each link must have the first link's rate and channel count.
fn scan_links<R: Read + Seek>(
    pages: &mut PageReader<R>,
    asm: &mut Assembler,
    start: u64,
    source_len: u64,
    first: &OpenedLink,
) -> Result<Vec<Link>> {
    let mut links: Vec<Link> = Vec::new();
    let mut at = start;
    let mut frame_offset = 0u64;
    loop {
        let opened = if links.is_empty() {
            OpenedLink {
                link: first.link.clone(),
                headers: first.headers.clone(),
                group: first.group.clone(),
            }
        } else {
            open_link(pages, asm, at, links.len())?
        };
        let mut link = opened.link;
        if link.sample_rate != first.link.sample_rate || link.channels != first.link.channels {
            return Err(Error::unsupported(
                Some(Format::Ogg),
                format!(
                    "link {} of this chained Ogg file is {} Hz with {} channels, the first {} Hz with {}; \
                     links that change format are not read",
                    links.len(),
                    link.sample_rate,
                    link.channels,
                    first.link.sample_rate,
                    first.link.channels
                ),
            ));
        }
        link.base = first_position(pages, asm, &link, &opened.headers)?;
        link.first_pos = link.base.max(0);
        pages.seek_to(link.data_start)?;
        let mut last = None;
        let mut next = None;
        while let Some(page) = pages.next_page()? {
            if page.header.bos {
                next = Some(page.offset);
                break;
            }
            if page.header.serial == link.serial && page.header.granule != crate::ogg::page::NO_GRANULE {
                last = Some(page.header.granule);
            }
        }
        link.end = next.unwrap_or(source_len);
        link.last_granule = match last {
            Some(g) => i64::try_from(g)
                .map_err(|_| malformed(format!("granule position {g} is out of range")))?
                .max(link.first_pos),
            None => link.first_pos,
        };
        link.frame_offset = frame_offset;
        frame_offset += link.frames();
        links.push(link);
        match next {
            Some(n) if n > at && links.len() < MAX_LINKS => at = n,
            Some(_) => return Err(malformed("too many chained links")),
            None => return Ok(links),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_maps_are_inverse() {
        for n in 1..=10 {
            let f = vorbis_to_wave(n);
            let i = wave_to_vorbis(n);
            for c in 0..n {
                assert_eq!(i[f[c]], c);
            }
        }
    }
}

#![deny(clippy::indexing_slicing)]
//! The AAC track of an MP4 file (ISO/IEC 14496-12 and 14496-14, and QuickTime): its codec
//! configuration, where each access unit lies, and what the file says about delay and length.
//!
//! The index (`moov`, and every `moof` of a fragmented file) is read into memory and parsed from
//! there. Every table is checked against the file once, here: each access unit lies inside the
//! file, and all of them together are no longer than it, so the index cannot describe more audio
//! than the file has room for.

use std::io::{Read, Seek, SeekFrom};

use super::{Unit, config_error};
use crate::error::{Error, Result};
use crate::format::Format;

/// An AAC track.
#[derive(Debug)]
pub(super) struct Track {
    pub(super) config: ruaac::AudioSpecificConfig,
    /// The access units in order, at offsets in the source's own positions.
    pub(super) units: Vec<Unit>,
    times: Times,
    /// The track's duration.
    ticks: u64,
    pub(super) fragmented: bool,
}

impl Track {
    /// Where the audio starts and how many samples per channel there are from there on, for a
    /// decoder that gives `unit` samples at `rate` Hz for each access unit. The start is `None`
    /// where the file does not record it, the length where the audio runs to the last decoded
    /// sample.
    pub(super) fn audio_range(&self, rate: u32, unit: usize) -> (Option<u64>, Option<u64>) {
        let decoded = self.units.len() as u64 * unit as u64;
        self.times.audio_range(rate, decoded, self.ticks)
    }
}

fn malformed(what: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::malformed(Some(Format::Mp4), what)
}

fn unsupported(what: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::unsupported(Some(Format::Mp4), what)
}

/// A cursor over big-endian fields.
#[derive(Clone, Copy)]
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or_else(|| malformed("a box ends inside one of its fields"))?;
        self.0 = rest;
        Ok(*head)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.0 = self
            .0
            .get(n..)
            .ok_or_else(|| malformed("a box ends inside one of its fields"))?;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.take()?))
    }

    /// 64 bits in version 1 of a box, 32 in version 0.
    fn sized(&mut self, version: u8) -> Result<u64> {
        if version == 1 {
            self.u64()
        } else {
            self.u32().map(u64::from)
        }
    }

    /// The version and flags of a full box.
    fn version(&mut self) -> Result<(u8, u32)> {
        let [version, a, b, c] = self.take()?;
        Ok((version, u32::from_be_bytes([0, a, b, c])))
    }
}

/// The boxes in `data`, one after another. A box that claims more bytes than its parent has is cut
/// to them, as other readers do; trailing bytes too few for a header end the list.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let &[s0, s1, s2, s3, k0, k1, k2, k3, ref rest @ ..] = data else {
            return None;
        };
        let size = u32::from_be_bytes([s0, s1, s2, s3]);
        let (body, len) = match size {
            // To the end of the parent.
            0 => (rest, rest.len()),
            1 => {
                let (large, rest) = rest.split_first_chunk::<8>()?;
                let len = u64::from_be_bytes(*large).checked_sub(16)?;
                (rest, usize::try_from(len).unwrap_or(usize::MAX))
            },
            _ => (rest, usize::try_from(size.checked_sub(8)?).unwrap_or(usize::MAX)),
        };
        let (body, rest) = body.split_at(len.min(body.len()));
        data = rest;
        Some(([k0, k1, k2, k3], body))
    })
}

/// The first box of type `kind` in `data`.
fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _)| k == kind).map(|(_, body)| body)
}

fn required<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8]> {
    child(data, kind).ok_or_else(|| malformed(format!("the '{}' box is missing", kind.escape_ascii())))
}

/// `count` fields of `N` bytes from `fields`.
fn table<'a, const N: usize>(fields: Fields<'a>, count: u32) -> Result<&'a [[u8; N]]> {
    let (entries, _) = fields.0.as_chunks::<N>();
    usize::try_from(count)
        .ok()
        .and_then(|n| entries.get(..n))
        .ok_or_else(|| malformed("a table is longer than its box"))
}

/// Reads the AAC track of the MP4 file that starts at the reader's position.
pub(super) fn read_track<R: Read + Seek>(reader: &mut R) -> Result<Track> {
    let origin = reader.stream_position()?;
    let end = reader.seek(SeekFrom::End(0))?;
    let mut moov: Option<Vec<u8>> = None;
    let mut moofs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut at = origin;
    while let Some((kind, body, next)) = box_header(reader, at, end)? {
        match &kind {
            b"moov" if moov.is_none() => moov = Some(read_body(reader, body, next)?),
            b"moof" => moofs.push((at, read_body(reader, body, next)?)),
            _ => {},
        }
        at = next;
    }
    let moov = moov.ok_or_else(|| malformed("no 'moov' box: the file was not finished, or is cut short"))?;
    let movie = Movie::parse(&moov)?;
    let mut units = UnitList {
        units: Vec::new(),
        bytes: 0,
        ticks: 0,
        origin,
        end,
    };
    units.add_sample_table(movie.stbl)?;
    for (at, body) in &moofs {
        for (kind, traf) in boxes(body) {
            if &kind == b"traf" {
                units.add_fragment(*at, traf, &movie)?;
            }
        }
    }
    let channels = movie.config.channels().max(1) as u64;
    let count = units.units.len() as u64;
    if count == 0 {
        return Err(malformed("the AAC track holds no audio"));
    }
    // A channel of silence takes over three bytes in an access unit.
    if units.bytes < count * channels {
        return Err(malformed("the access units are too small for the channels they state"));
    }
    Ok(Track {
        config: movie.config,
        units: units.units,
        times: movie.times,
        ticks: units.ticks,
        fragmented: !moofs.is_empty(),
    })
}

/// The type of the box at `at` with the offsets of its body and of the next box. `None` where too
/// few bytes are left for one.
fn box_header<R: Read + Seek>(reader: &mut R, at: u64, end: u64) -> Result<Option<([u8; 4], u64, u64)>> {
    if at.saturating_add(8) > end {
        return Ok(None);
    }
    let mut head = [0u8; 8];
    reader.seek(SeekFrom::Start(at))?;
    reader.read_exact(&mut head)?;
    let [s0, s1, s2, s3, kind @ ..] = head;
    let (header, len) = match u32::from_be_bytes([s0, s1, s2, s3]) {
        0 => (8, end - at),
        1 => {
            if at.saturating_add(16) > end {
                return Ok(None);
            }
            let mut large = [0u8; 8];
            reader.read_exact(&mut large)?;
            (16, u64::from_be_bytes(large))
        },
        n => (8, u64::from(n)),
    };
    if len < header {
        return Err(Error::Malformed(Box::new(crate::error::Malformed {
            format: Some(Format::Mp4),
            offset: Some(at),
            what: "a box is shorter than its header".into(),
            source: None,
        })));
    }
    Ok(Some((kind, at + header, at.saturating_add(len).min(end))))
}

/// The bytes `[from, to)`, which lie inside the file.
fn read_body<R: Read + Seek>(reader: &mut R, from: u64, to: u64) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    reader.seek(SeekFrom::Start(from))?;
    reader.take(to.saturating_sub(from)).read_to_end(&mut body)?;
    Ok(body)
}

/// What the file records about where the audio starts and ends.
#[derive(Clone, Copy, Debug)]
struct Times {
    /// Ticks per second of the track's times, and of the movie's.
    timescale: u32,
    movie_timescale: u32,
    /// The first edit that plays audio: where it starts in the track and how long it is in the
    /// movie (0 where not stated).
    edit: Option<(u64, u64)>,
    /// `iTunSMPB`: delay, padding and length, in the track's ticks.
    itunes: Option<(u64, u64, u64)>,
}

/// What `moov` says about the AAC track.
struct Movie<'a> {
    config: ruaac::AudioSpecificConfig,
    track_id: u32,
    times: Times,
    stbl: &'a [u8],
    /// The duration and size a fragment's samples have by default.
    trex: (u32, u32),
}

impl<'a> Movie<'a> {
    fn parse(moov: &'a [u8]) -> Result<Self> {
        let mut first_error = None;
        for (kind, trak) in boxes(moov) {
            if &kind != b"trak" {
                continue;
            }
            match Self::parse_track(moov, trak) {
                Ok(Some(movie)) => return Ok(movie),
                Ok(None) => {},
                Err(e) => first_error = first_error.or(Some(e)),
            }
        }
        Err(first_error.unwrap_or_else(|| unsupported("MP4 files without an audio track")))
    }

    /// `None` for a track that is not audio.
    fn parse_track(moov: &'a [u8], trak: &'a [u8]) -> Result<Option<Self>> {
        let mdia = required(trak, b"mdia")?;
        let mut hdlr = Fields(required(mdia, b"hdlr")?);
        hdlr.skip(8)?;
        if &hdlr.take::<4>()? != b"soun" {
            return Ok(None);
        }
        let stbl = required(required(mdia, b"minf")?, b"stbl")?;
        let config = sample_description(required(stbl, b"stsd")?)?;

        let mut tkhd = Fields(required(trak, b"tkhd")?);
        let (version, _) = tkhd.version()?;
        tkhd.skip(if version == 1 { 16 } else { 8 })?;
        let track_id = tkhd.u32()?;
        let timescale = timescale(required(mdia, b"mdhd")?)?;
        let movie_timescale = timescale_or(child(moov, b"mvhd"), timescale)?;

        let edit = match child(trak, b"edts").and_then(|edts| child(edts, b"elst")) {
            Some(elst) => first_edit(elst)?,
            None => None,
        };
        let mut trex = (0, 0);
        for (kind, body) in child(moov, b"mvex").into_iter().flat_map(boxes) {
            let mut f = Fields(body);
            if &kind == b"trex" {
                f.version()?;
                if f.u32()? == track_id {
                    f.skip(4)?;
                    trex = (f.u32()?, f.u32()?);
                }
            }
        }
        Ok(Some(Movie {
            config,
            track_id,
            times: Times {
                timescale,
                movie_timescale,
                edit,
                itunes: itunes_gapless(moov),
            },
            stbl,
            trex,
        }))
    }
}

impl Times {
    /// Where the audio starts in `decoded` samples per channel and how long it is, where the file
    /// records each, at `rate` Hz, the decoder's output rate. `ticks` is the track's duration.
    fn audio_range(&self, rate: u32, decoded: u64, ticks: u64) -> (Option<u64>, Option<u64>) {
        let rate = u64::from(rate);
        let scale = u64::from(self.timescale);
        // The file counts in its own ticks; HE-AAC files may count at half the output's rate.
        let samples = |ticks: u64, scale: u64| {
            let n = (u128::from(ticks) * u128::from(rate) + u128::from(scale / 2)) / u128::from(scale.max(1));
            u64::try_from(n).unwrap_or(u64::MAX)
        };
        let edit = self
            .edit
            .map(|(start, len)| (samples(start, scale), len))
            .filter(|&(start, _)| start < decoded);
        if let Some((delay, _, len)) = self.itunes {
            let (delay, len) = (samples(delay, scale), samples(len, scale));
            // An edit made after iTunes wrote its tag starts elsewhere, and the edit counts.
            if edit.is_none_or(|(start, _)| start == delay)
                && len > 0
                && delay.checked_add(len).is_some_and(|end| end <= decoded)
            {
                return (Some(delay), Some(len));
            }
        }
        // A file that does not say where the audio starts, as fragmented ones from ffmpeg, is read
        // whole.
        let Some((from, len)) = edit else {
            return (None, None);
        };
        // The durations of the samples add up to the end of the audio where the track counts in
        // samples, or in pairs of them: the last one is short by the padding.
        let end = if (2 * scale).is_multiple_of(rate) {
            samples(ticks, scale).min(decoded)
        } else {
            decoded
        };
        let mut keep = Some(end.saturating_sub(from)).filter(|&n| n > 0 && end < decoded);
        if len > 0 {
            let movie = u64::from(self.movie_timescale);
            let (len, tick) = (samples(len, movie), rate.div_ceil(movie.max(1)));
            // The movie's clock is often too coarse to count samples: it shortens the audio only
            // where it ends earlier by more than its own rounding, or counts in samples itself.
            let have = end.saturating_sub(from);
            if len > 0 && (len.saturating_add(tick) < have || (movie.is_multiple_of(rate) && len < have)) {
                keep = Some(len);
            }
        }
        (Some(from), keep)
    }
}

/// The ticks per second in an `mvhd` or `mdhd` box.
fn timescale(body: &[u8]) -> Result<u32> {
    let mut f = Fields(body);
    let (version, _) = f.version()?;
    f.skip(if version == 1 { 16 } else { 8 })?;
    match f.u32()? {
        0 => Err(malformed("a timescale is zero")),
        n => Ok(n),
    }
}

fn timescale_or(body: Option<&[u8]>, default: u32) -> Result<u32> {
    body.map_or(Ok(default), timescale)
}

/// The first edit that plays part of the track: its start in the track and its length in the movie.
fn first_edit(elst: &[u8]) -> Result<Option<(u64, u64)>> {
    let mut f = Fields(elst);
    let (version, _) = f.version()?;
    let count = f.u32()?;
    let empty = if version == 1 { u64::MAX } else { u64::from(u32::MAX) };
    for _ in 0..count {
        let len = f.sized(version)?;
        let start = f.sized(version)?;
        f.skip(4)?;
        // A start of -1 is a pause before the audio.
        if start != empty {
            return Ok(Some((start, len)));
        }
    }
    Ok(None)
}

/// The delay, padding and length in samples from iTunes' `iTunSMPB` tag.
fn itunes_gapless(moov: &[u8]) -> Option<(u64, u64, u64)> {
    let meta = child(child(moov, b"udta")?, b"meta")?;
    // `meta` is a full box in MP4 and a plain one in QuickTime.
    let ilst = child(meta, b"ilst").or_else(|| child(meta.get(4..)?, b"ilst"))?;
    boxes(ilst).filter(|(k, _)| k == b"----").find_map(|(_, item)| {
        if child(item, b"name")?.get(4..)? != b"iTunSMPB" {
            return None;
        }
        let text = std::str::from_utf8(child(item, b"data")?.get(8..)?).ok()?;
        let mut words = text.split_whitespace().skip(1).map(|w| u64::from_str_radix(w, 16).ok());
        Some((words.next()??, words.next()??, words.next()??))
    })
}

/// The AAC configuration in the sample description box.
fn sample_description(stsd: &[u8]) -> Result<ruaac::AudioSpecificConfig> {
    let entries = stsd.get(8..).unwrap_or_default();
    let mut descriptions = boxes(entries);
    let (kind, entry) = descriptions
        .next()
        .ok_or_else(|| malformed("the audio track describes no codec"))?;
    if descriptions.next().is_some() {
        return Err(unsupported("audio tracks whose codec settings change"));
    }
    match &kind {
        b"mp4a" => {},
        b"enca" => return Err(unsupported("encrypted audio")),
        b"alac" => return Err(unsupported("ALAC in MP4")),
        other => return Err(unsupported(format!("'{}' audio in MP4", other.escape_ascii()))),
    }
    // Six reserved bytes and the data reference, then the QuickTime version, which says how many
    // fields follow the 28 bytes every version has.
    let mut f = Fields(entry);
    f.skip(8)?;
    let [_, version, ..] = f.take::<8>()?;
    f.skip(12)?;
    f.skip(match version {
        1 => 16,
        2 => 36,
        _ => 0,
    })?;
    let esds = child(f.0, b"esds")
        .or_else(|| child(child(f.0, b"wave")?, b"esds"))
        .ok_or_else(|| malformed("the 'esds' box is missing"))?;
    let bytes = decoder_config(esds.get(4..).unwrap_or_default())?;
    ruaac::AudioSpecificConfig::parse(bytes).map_err(|e| config_error(e, Format::Mp4))
}

/// The `AudioSpecificConfig` in the descriptors of an `esds` box.
fn decoder_config(data: &[u8]) -> Result<&[u8]> {
    const ES: u8 = 3;
    const DECODER_CONFIG: u8 = 4;
    const DECODER_SPECIFIC: u8 = 5;
    let missing = || malformed("the 'esds' box holds no AAC configuration");
    let (tag, es) = descriptor(data).ok_or_else(missing)?;
    if tag != ES {
        return Err(missing());
    }
    let mut f = Fields(es);
    let [_, _, flags] = f.take()?;
    if flags & 0x80 != 0 {
        f.skip(2)?;
    }
    if flags & 0x40 != 0 {
        let [len] = f.take()?;
        f.skip(usize::from(len))?;
    }
    if flags & 0x20 != 0 {
        f.skip(2)?;
    }
    let (_, config) = descriptor(f.0).filter(|d| d.0 == DECODER_CONFIG).ok_or_else(missing)?;
    let mut f = Fields(config);
    let [object_type] = f.take()?;
    match object_type {
        // MPEG-4 audio, and the MPEG-2 AAC profiles.
        0x40 | 0x66..=0x68 => {},
        0x69 | 0x6B => return Err(unsupported("MP3 in MP4")),
        other => return Err(unsupported(format!("audio of object type {other:#04x} in MP4"))),
    }
    f.skip(12)?;
    match descriptor(f.0) {
        Some((DECODER_SPECIFIC, config)) => Ok(config),
        _ => Err(missing()),
    }
}

/// The tag and contents of the descriptor at the start of `data`, cut to the bytes there are.
fn descriptor(data: &[u8]) -> Option<(u8, &[u8])> {
    let (&tag, mut rest) = data.split_first()?;
    let mut len = 0usize;
    for _ in 0..4 {
        let (&b, after) = rest.split_first()?;
        rest = after;
        len = len << 7 | usize::from(b & 0x7F);
        if b & 0x80 == 0 {
            break;
        }
    }
    rest.get(..len.min(rest.len())).map(|body| (tag, body))
}

/// The access units found so far.
struct UnitList {
    units: Vec<Unit>,
    /// The sum of their lengths.
    bytes: u64,
    /// The sum of their durations in the track's ticks.
    ticks: u64,
    /// Where the MP4 file starts in the source, and ends.
    origin: u64,
    end: u64,
}

impl UnitList {
    /// Checks that `count` more units of `total` bytes together are not more than the file holds.
    fn reserve(&mut self, count: u64, total: u64) -> Result<()> {
        self.bytes = self.bytes.saturating_add(total);
        let room = self.end - self.origin;
        // Each unit is at least a byte long on average, checked again for the channels at the end.
        if self.bytes > room || (self.units.len() as u64).saturating_add(count) > room {
            return Err(malformed("the access units are longer than the file"));
        }
        Ok(())
    }

    /// Adds a unit at `offset` in the source and returns the offset after it.
    fn push(&mut self, offset: u64, len: u32) -> Result<u64> {
        match offset.checked_add(u64::from(len)).filter(|&next| next <= self.end) {
            Some(next) => {
                self.units.push(Unit { offset, len });
                Ok(next)
            },
            None => Err(malformed("an access unit lies outside the file")),
        }
    }

    /// Adds the units of a sample table. It is empty in a fragmented file.
    fn add_sample_table(&mut self, stbl: &[u8]) -> Result<()> {
        let Some(sizes) = sample_sizes(stbl)? else {
            return Ok(());
        };
        self.reserve(sizes.count(), sizes.total())?;

        let mut f = Fields(required(stbl, b"stts")?);
        f.version()?;
        let count = f.u32()?;
        for &[c0, c1, c2, c3, d0, d1, d2, d3] in table::<8>(f, count)? {
            let (n, ticks) = (
                u32::from_be_bytes([c0, c1, c2, c3]),
                u32::from_be_bytes([d0, d1, d2, d3]),
            );
            self.ticks = self.ticks.saturating_add(u64::from(n) * u64::from(ticks));
        }

        let mut f = Fields(required(stbl, b"stsc")?);
        f.version()?;
        let count = f.u32()?;
        // First chunk (from 1) and samples in each chunk from there on.
        let mut runs = Vec::new();
        for &[a0, a1, a2, a3, b0, b1, b2, b3, ..] in table::<12>(f, count)? {
            runs.push((
                u32::from_be_bytes([a0, a1, a2, a3]),
                u32::from_be_bytes([b0, b1, b2, b3]),
            ));
        }
        let offsets: Vec<u64> = if let Some(stco) = child(stbl, b"stco") {
            let mut f = Fields(stco);
            f.version()?;
            let count = f.u32()?;
            let entries = table::<4>(f, count)?;
            entries.iter().map(|&b| u64::from(u32::from_be_bytes(b))).collect()
        } else {
            let mut f = Fields(required(stbl, b"co64")?);
            f.version()?;
            let count = f.u32()?;
            table::<8>(f, count)?.iter().map(|&b| u64::from_be_bytes(b)).collect()
        };

        let wanted = usize::try_from(sizes.count()).unwrap_or(usize::MAX);
        let mut sizes = sizes.iter();
        let mut runs = runs.into_iter().peekable();
        let mut per_chunk = 0;
        'chunks: for (i, &chunk) in offsets.iter().enumerate() {
            while let Some((_, n)) = runs.next_if(|&(first, _)| u64::from(first) <= i as u64 + 1) {
                per_chunk = n;
            }
            let mut at = self.origin.saturating_add(chunk);
            for _ in 0..per_chunk {
                let Some(len) = sizes.next() else { break 'chunks };
                at = self.push(at, len)?;
            }
        }
        if self.units.len() < wanted {
            return Err(malformed("the chunks hold fewer samples than the size table lists"));
        }
        Ok(())
    }

    /// Adds the units of the track fragment `traf`, in the fragment that starts at `moof`.
    fn add_fragment(&mut self, moof: u64, traf: &[u8], movie: &Movie<'_>) -> Result<()> {
        let mut f = Fields(required(traf, b"tfhd")?);
        let (_, flags) = f.version()?;
        if f.u32()? != movie.track_id {
            return Ok(());
        }
        let base = if flags & 0x1 != 0 {
            self.origin.saturating_add(f.u64()?)
        } else {
            moof
        };
        if flags & 0x2 != 0 {
            f.skip(4)?;
        }
        let duration = if flags & 0x8 != 0 { f.u32()? } else { movie.trex.0 };
        let size = if flags & 0x10 != 0 { f.u32()? } else { movie.trex.1 };

        let mut at = base;
        for (kind, trun) in boxes(traf) {
            if &kind != b"trun" {
                continue;
            }
            let mut f = Fields(trun);
            let (_, flags) = f.version()?;
            let count = f.u32()?;
            if flags & 0x1 != 0 {
                let offset = i32::from_be_bytes(f.take()?);
                at = base
                    .checked_add_signed(i64::from(offset))
                    .ok_or_else(|| malformed("a fragment's data lies before the file"))?;
            }
            if flags & 0x4 != 0 {
                f.skip(4)?;
            }
            if flags & 0x200 == 0 {
                self.reserve(u64::from(count), u64::from(count) * u64::from(size))?;
            }
            for _ in 0..count {
                let ticks = if flags & 0x100 != 0 { f.u32()? } else { duration };
                let len = if flags & 0x200 != 0 {
                    let len = f.u32()?;
                    self.reserve(1, u64::from(len))?;
                    len
                } else {
                    size
                };
                if flags & 0x400 != 0 {
                    f.skip(4)?;
                }
                if flags & 0x800 != 0 {
                    f.skip(4)?;
                }
                at = self.push(at, len)?;
                self.ticks = self.ticks.saturating_add(u64::from(ticks));
            }
        }
        Ok(())
    }
}

/// The sizes of a track's samples.
enum Sizes<'a> {
    Same {
        count: u32,
        size: u32,
    },
    Each(&'a [[u8; 4]]),
    /// 16, 8 or 4 bits each.
    Compact(Vec<u16>),
}

impl Sizes<'_> {
    fn count(&self) -> u64 {
        match self {
            Sizes::Same { count, .. } => u64::from(*count),
            Sizes::Each(sizes) => sizes.len() as u64,
            Sizes::Compact(sizes) => sizes.len() as u64,
        }
    }

    fn total(&self) -> u64 {
        match self {
            Sizes::Same { count, size } => u64::from(*count) * u64::from(*size),
            Sizes::Each(sizes) => sizes.iter().map(|&b| u64::from(u32::from_be_bytes(b))).sum(),
            Sizes::Compact(sizes) => sizes.iter().map(|&n| u64::from(n)).sum(),
        }
    }

    fn iter(&self) -> Box<dyn Iterator<Item = u32> + '_> {
        match self {
            Sizes::Same { count, size } => Box::new((0..*count).map(|_| *size)),
            Sizes::Each(sizes) => Box::new(sizes.iter().map(|&b| u32::from_be_bytes(b))),
            Sizes::Compact(sizes) => Box::new(sizes.iter().map(|&n| u32::from(n))),
        }
    }
}

/// The sample sizes in `stsz` or `stz2`, or `None` when the track lists no sample.
fn sample_sizes(stbl: &[u8]) -> Result<Option<Sizes<'_>>> {
    let sizes = if let Some(stsz) = child(stbl, b"stsz") {
        let mut f = Fields(stsz);
        f.version()?;
        let (size, count) = (f.u32()?, f.u32()?);
        if size == 0 {
            Sizes::Each(table::<4>(f, count)?)
        } else {
            Sizes::Same { count, size }
        }
    } else if let Some(stz2) = child(stbl, b"stz2") {
        let mut f = Fields(stz2);
        f.version()?;
        let [_, _, _, bits] = f.take()?;
        let count = f.u32()?;
        Sizes::Compact(match bits {
            16 => table::<2>(f, count)?.iter().map(|&b| u16::from_be_bytes(b)).collect(),
            8 => table::<1>(f, count)?.iter().map(|&[b]| u16::from(b)).collect(),
            4 => {
                let pairs = table::<1>(f, count.div_ceil(2))?;
                let nibbles = pairs.iter().flat_map(|&[b]| [u16::from(b >> 4), u16::from(b & 0xF)]);
                nibbles.take(usize::try_from(count).unwrap_or(usize::MAX)).collect()
            },
            _ => return Err(malformed("the sample size table has fields of an unknown width")),
        })
    } else {
        return Ok(None);
    };
    Ok(Some(sizes).filter(|s| s.count() > 0))
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn make(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn boxes_of_every_size_form() {
        let mut data = make(b"aaaa", &[1, 2, 3]);
        data.extend_from_slice(&[0, 0, 0, 1, b'b', b'b', b'b', b'b', 0, 0, 0, 0, 0, 0, 0, 18, 4, 5]);
        data.extend_from_slice(&[0, 0, 0, 0, b'c', b'c', b'c', b'c', 6, 7, 8]);
        let found: Vec<_> = boxes(&data).collect();
        assert_eq!(
            found,
            [
                (*b"aaaa", &[1u8, 2, 3][..]),
                (*b"bbbb", &[4, 5][..]),
                (*b"cccc", &[6, 7, 8][..])
            ]
        );
        // Sizes shorter than a header end the list; longer than the parent are cut.
        assert_eq!(boxes(&[0, 0, 0, 7, b'x', b'x', b'x', b'x', 0]).count(), 0);
        assert_eq!(
            boxes(&[0, 0, 1, 0, b'x', b'x', b'x', b'x', 9]).next(),
            Some((*b"xxxx", &[9u8][..]))
        );
    }

    /// Every field of the index set to extreme values, and the file cut anywhere: the result is an
    /// error, or units that lie in the file.
    #[test]
    fn a_damaged_index_never_leads_outside_the_file() {
        let stereo = std::fs::read("resources/ffmpeg_aac_stereo_44100.m4a").unwrap();
        let fragmented = std::fs::read("resources/ffmpeg_aac_5.1_48000_fragmented.m4a").unwrap();
        let mut read = 0;
        for file in [stereo, fragmented] {
            let len = file.len() as u64;
            let mut check = |bytes: &[u8]| {
                let Ok(track) = read_track(&mut std::io::Cursor::new(bytes)) else {
                    return;
                };
                read += 1;
                let end = bytes.len() as u64;
                assert!(!track.units.is_empty() && track.units.len() as u64 <= end);
                assert!(track.units.iter().all(|u| u.offset + u64::from(u.len) <= end));
                assert!(track.units.iter().map(|u| u64::from(u.len)).sum::<u64>() <= end);
                for (rate, unit) in [
                    (track.config.sample_rate(), 1024),
                    (2 * track.config.sample_rate(), 2048),
                ] {
                    let (start, keep) = track.audio_range(rate, unit);
                    let decoded = track.units.len() as u64 * unit as u64;
                    assert!(start.unwrap_or(0) + keep.unwrap_or(0) <= decoded);
                }
            };
            for at in 0..file.len() {
                check(&file[..at]);
                for value in [0, 1, 2, 0xFF, 0xFFFF, 0x7FFF_FFFF, u32::MAX, len as u32, len as u32 + 1] {
                    let mut bytes = file.clone();
                    for (b, v) in bytes[at..].iter_mut().zip(value.to_be_bytes()) {
                        *b = v;
                    }
                    check(&bytes);
                }
            }
        }
        // Most of either file is audio, which the index does not depend on.
        assert!(read > 10_000, "{read}");
    }

    fn times(timescale: u32, movie_timescale: u32) -> Times {
        Times {
            timescale,
            movie_timescale,
            edit: None,
            itunes: None,
        }
    }

    #[test]
    fn audio_range_from_what_the_file_records() {
        const DECODED: u64 = 46 * 1024;
        let full = DECODED;
        // Nothing recorded.
        assert_eq!(times(44_100, 1000).audio_range(44_100, DECODED, full), (None, None));
        let range = times(44_100, 1000).audio_range(44_100, DECODED, full - 500);
        assert_eq!(range, (None, None));
        // An edit that skips the delay, with the padding left out of the track's duration.
        let mut m = times(44_100, 1000);
        m.edit = Some((1024, 1000));
        assert_eq!(m.audio_range(44_100, DECODED, 45_124), (Some(1024), Some(44_100)));
        // The movie's milliseconds round 44 110 samples down: the track's duration counts.
        assert_eq!(m.audio_range(44_100, DECODED, 45_134), (Some(1024), Some(44_110)));
        // An edit that plays half a second.
        m.edit = Some((1024, 500));
        assert_eq!(m.audio_range(44_100, DECODED, 45_124), (Some(1024), Some(22_050)));
        // A movie that counts in samples is exact.
        let mut m = times(44_100, 44_100);
        m.edit = Some((2112, 44_100));
        assert_eq!(m.audio_range(44_100, DECODED, full), (Some(2112), Some(44_100)));
        // iTunes' tag, with and without the edit that agrees with it.
        let mut m = times(44_100, 600);
        m.itunes = Some((2112, 892, 44_100));
        assert_eq!(m.audio_range(44_100, DECODED, full), (Some(2112), Some(44_100)));
        m.edit = Some((2112, 600));
        assert_eq!(m.audio_range(44_100, DECODED, full), (Some(2112), Some(44_100)));
        // A later edit starts elsewhere.
        m.edit = Some((22_050, 150));
        assert_eq!(m.audio_range(44_100, DECODED, full), (Some(22_050), Some(11_025)));
        // Lengths the stream cannot hold are not believed.
        m.edit = None;
        m.itunes = Some((2112, 0, u64::MAX));
        assert_eq!(m.audio_range(44_100, DECODED, full), (None, None));
        // HE-AAC at 88.2 kHz, in a file that counts at that rate and in one that counts the core's.
        for (scale, ticks) in [(88_200, 2), (44_100, 1)] {
            let mut m = times(scale, scale);
            m.edit = Some((2529 * ticks, 44_100 * ticks));
            let range = m.audio_range(88_200, 2 * DECODED, ticks * full);
            assert_eq!(range, (Some(5058), Some(88_200)));
        }
    }
}

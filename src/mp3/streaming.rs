#![deny(clippy::indexing_slicing)]
//! Streamed MP3 reading with sample-accurate seeking.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use audio_samples::{AudioSamples, traits::StandardSample};
use rump3::{Decoder, FrameHeader, FrameRecord, MAX_SAMPLES_PER_FRAME, VbrHeader, VbrKind};

use super::source::{MARGIN, Scan, Window, audio_end, leading_underflow, next_frame, no_frames, skip_id3v2};
use crate::error::{Error, Result};
use crate::format::{Codec, Format};
use crate::info::{AudioInfo, ChannelLayout, FormatDetails, Mp3ChannelMode, Mp3Details, MpegVersion};
use crate::types::{BaseAudioInfo, ValidatedSampleType};
use crate::{ReadOptions, ReadSeek};

/// Frames scanned at open to find the frames whose bit-reservoir data is missing.
const LEAD_PROBE: usize = 16;

/// Frames before a seek target whose headers are given to `rump3::preroll_frames`: more than
/// the bit reservoir (511 bytes) and the filterbank history can reach back at any bit rate.
const PREROLL_SPAN: usize = 64;

/// One frame of the stream, as the index keeps it.
#[derive(Debug, Clone, Copy)]
struct Entry {
    offset: u64,
    len: u16,
    main_data_begin: u16,
    main_data_len: u16,
}

/// Reads an MP3 stream a block of frames at a time, from a file or any `Read + Seek` source,
/// and seeks to the exact frame.
///
/// It reads the source in blocks of 64 KiB and keeps a 16-byte entry for each frame it has
/// passed, so a seek back costs no scan. Reads are gapless unless
/// [`ReadOptions::gapless`](crate::ReadOptions::gapless) is off; see the [module docs](super).
/// After [`seek`](crate::AudioReader::seek), the samples equal those of a read from the start,
/// bit for bit.
pub struct StreamedMp3File<R>
where
    R: ReadSeek,
{
    window: Window<R>,
    path: PathBuf,
    /// The first frame's header.
    first: FrameHeader,
    channels: usize,
    sample_rate: u32,
    /// Samples per channel in one frame.
    spf: u64,
    /// The frames found so far, in order from the first audio frame.
    index: Vec<Entry>,
    /// Where the scan for more frames continues.
    scan: Scan,
    /// Whether the scan has reached the end of the audio.
    scan_done: bool,
    /// The index entry of the next frame to decode.
    next: usize,
    /// Frames at the start that the decoder drops (missing bit-reservoir data).
    lead: usize,
    /// Decoded samples per channel removed at the start (encoder and decoder delay).
    start_skip: u64,
    /// Output frames at most, from the gapless length.
    keep: Option<u64>,
    /// Decoded samples per channel still to drop before output starts.
    skip: u64,
    /// Output frames in the stream, once known.
    total: Option<u64>,
    /// Output position.
    pos: u64,
    decoder: Box<Decoder>,
    /// The last decoded frame, interleaved, and the part of it not yet given out.
    scratch: Vec<f32>,
    scratch_at: usize,
    scratch_len: usize,
    /// Boxed to keep `StreamedAudioReader` no larger than its other variants.
    info: Box<AudioInfo>,
}

impl<R> std::fmt::Debug for StreamedMp3File<R>
where
    R: ReadSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedMp3File")
            .field("path", &self.path)
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("position", &self.pos)
            .field("frames", &self.total)
            .finish_non_exhaustive()
    }
}

impl<R> StreamedMp3File<R>
where
    R: ReadSeek,
{
    /// Opens the MP3 stream that starts at the source's current position, gapless.
    ///
    /// # Errors
    ///
    /// An I/O error, or a source with no MPEG audio frame.
    pub fn new(reader: R) -> Result<Self> {
        Self::with_options(reader, PathBuf::new(), &ReadOptions::default())
    }

    /// As [`new`](Self::new), with the path that error messages and
    /// [`file_path`](Self::file_path) report and the gapless setting of `opts`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_options(reader: R, path: PathBuf, opts: &ReadOptions) -> Result<Self> {
        Self::open(reader, path, opts.is_gapless(), false)
    }

    /// Opens the stream. With `count`, a stream whose header gives no length is scanned to the
    /// end now, so that the length is known.
    pub(crate) fn open(mut reader: R, path: PathBuf, gapless: bool, count: bool) -> Result<Self> {
        use std::io::SeekFrom;
        let origin = reader.stream_position()?;
        let file_end = reader.seek(SeekFrom::End(0))?;
        if file_end <= origin {
            return Err(no_frames());
        }
        let end = audio_end(&mut reader, origin, file_end)?;
        let mut window = Window::new(reader, end);
        let mut scan = Scan {
            pos: skip_id3v2(&mut window, origin)?,
            first: None,
            free_len: None,
        };
        let first = next_frame(&mut window, &mut scan)?.ok_or_else(no_frames)?;
        let vbr = window
            .get(first.offset, first.len)?
            .get(..first.len)
            .and_then(|frame| VbrHeader::parse(&first.header, frame));
        let audio_start = if vbr.is_some() { scan.pos } else { first.offset };
        scan.pos = audio_start;
        let spf = first.header.samples_per_frame() as u64;
        let mut me = StreamedMp3File {
            window,
            path,
            first: first.header,
            channels: first.header.channels(),
            sample_rate: first.header.sample_rate(),
            spf,
            index: Vec::new(),
            scan,
            scan_done: false,
            next: 0,
            lead: 0,
            start_skip: 0,
            keep: None,
            skip: 0,
            total: None,
            pos: 0,
            decoder: Box::new(Decoder::new()),
            scratch: vec![0.0; MAX_SAMPLES_PER_FRAME],
            scratch_at: 0,
            scratch_len: 0,
            info: Box::new(placeholder_info()),
        };
        // The first audio frames: their channel count and the frames the decoder drops.
        let mut audio_header = first.header;
        if let Some(found) = me.scan_one()? {
            audio_header = found.header;
            me.channels = found.header.channels();
        }
        me.extend_index(LEAD_PROBE)?;
        let layer = me.first.layer();
        me.lead = leading_underflow(me.index.iter().map(|e| (layer, e.main_data_begin, e.main_data_len)));

        // The length: from the VBR header when it is believable, else by scanning when asked to
        // or when the gapless end needs it.
        let stream_bytes = me.window.end().saturating_sub(audio_start);
        // No frame of this stream is shorter than one at the lowest bit rate: a count the stream
        // cannot hold is not believed, so a lying header cannot size an allocation beyond what a
        // real file of this length needs.
        let lowest_bps = if first.header.version().is_lsf() && first.header.layer() != rump3::Layer::Layer1 {
            8_000
        } else {
            32_000
        };
        let shortest = first.header.frame_len_at(lowest_bps).max(1) as u64;
        let header_frames = vbr
            .as_ref()
            .and_then(|v| v.frames)
            .map(u64::from)
            .filter(|&n| n <= stream_bytes / shortest + 1);
        let gapless_info = vbr.as_ref().and_then(|v| v.gapless).filter(|_| gapless);
        let frames = match header_frames {
            Some(n) => Some(n),
            None if count || gapless_info.is_some() => {
                me.extend_index(usize::MAX)?;
                Some(me.index.len() as u64)
            },
            None => None,
        };
        if let (Some(_), Some(n)) = (gapless_info, frames) {
            let stream = rump3::StreamInfo {
                first_frame: 0,
                header: first.header,
                vbr: vbr.clone(),
                audio_start: 0,
            };
            if let Some((start, keep)) = stream.gapless_range(n) {
                me.start_skip = start;
                me.keep = Some(keep);
            }
        }
        me.skip = me.start_skip;
        me.total = frames.map(|n| me.output_frames(n));
        if me.scan_done {
            me.on_scan_end();
        }
        me.info = Box::new(me.build_info(&audio_header, vbr.as_ref(), audio_start));
        Ok(me)
    }

    /// Output frames for a stream of `frames` frames.
    fn output_frames(&self, frames: u64) -> u64 {
        let raw = frames.saturating_sub(self.lead as u64).saturating_mul(self.spf);
        let out = raw.saturating_sub(self.start_skip);
        self.keep.map_or(out, |k| out.min(k))
    }

    /// The scan has found every frame: the length is the smaller of the header's and the frames'.
    fn on_scan_end(&mut self) {
        let counted = self.output_frames(self.index.len() as u64);
        self.set_total(self.total.map_or(counted, |t| t.min(counted)));
    }

    fn set_total(&mut self, total: u64) {
        self.total = Some(total);
        self.info.frames = Some(total);
    }

    /// Scans the next frame into the index.
    fn scan_one(&mut self) -> Result<Option<super::source::Found>> {
        if self.scan_done {
            return Ok(None);
        }
        let found = next_frame(&mut self.window, &mut self.scan)?;
        match found {
            Some(f) => self.index.push(Entry {
                offset: f.offset,
                len: f.len as u16,
                main_data_begin: f.main_data_begin,
                main_data_len: f.main_data_len,
            }),
            None => self.scan_done = true,
        }
        Ok(found)
    }

    /// Scans until the index holds `frames` frames or the audio ends.
    fn extend_index(&mut self, frames: usize) -> Result<()> {
        let was_done = self.scan_done;
        while self.index.len() < frames && self.scan_one()?.is_some() {}
        if self.scan_done && !was_done {
            self.on_scan_end();
        }
        Ok(())
    }

    fn build_info(&self, header: &FrameHeader, vbr: Option<&VbrHeader>, audio_start: u64) -> AudioInfo {
        let channels = std::num::NonZeroU32::new(self.channels as u32).unwrap_or(std::num::NonZeroU32::MIN);
        let sample_rate = std::num::NonZeroU32::new(self.sample_rate).unwrap_or(std::num::NonZeroU32::MIN);
        let stream_bytes = self.window.end().saturating_sub(audio_start);
        let header_frames = vbr.and_then(|v| v.frames).map(u64::from);
        let frames_for_rate = header_frames.or(if self.scan_done {
            Some(self.index.len() as u64)
        } else {
            None
        });
        let bitrate = match frames_for_rate {
            Some(n) if n > 0 => {
                let seconds = (n * self.spf) as f64 / f64::from(self.sample_rate);
                Some((stream_bytes as f64 * 8.0 / seconds).round() as u32)
            },
            _ => header.bitrate_kbps().map(|k| u32::from(k) * 1000),
        };
        let gapless = vbr.and_then(|v| v.gapless);
        let encoder = vbr
            .and_then(|v| v.encoder)
            .map(|e| String::from_utf8_lossy(&e).trim_end_matches(['\0', ' ']).to_string());
        AudioInfo {
            format: Format::Mp3,
            codec: Codec::Mp3,
            sample_rate,
            channels,
            channel_layout: ChannelLayout::default_for(channels.get()),
            frames: self.total,
            sample_type: ValidatedSampleType::F32,
            bits_per_sample: None,
            bitrate,
            details: FormatDetails::Mp3(Mp3Details {
                version: match header.version() {
                    rump3::Version::Mpeg1 => MpegVersion::Mpeg1,
                    rump3::Version::Mpeg2 => MpegVersion::Mpeg2,
                    rump3::Version::Mpeg25 => MpegVersion::Mpeg25,
                },
                layer: match header.layer() {
                    rump3::Layer::Layer1 => 1,
                    rump3::Layer::Layer2 => 2,
                    rump3::Layer::Layer3 => 3,
                },
                mode: match header.mode() {
                    rump3::ChannelMode::Stereo => Mp3ChannelMode::Stereo,
                    rump3::ChannelMode::JointStereo => Mp3ChannelMode::JointStereo,
                    rump3::ChannelMode::DualChannel => Mp3ChannelMode::DualChannel,
                    rump3::ChannelMode::Mono => Mp3ChannelMode::Mono,
                },
                vbr: vbr.is_some_and(|v| matches!(v.kind, VbrKind::Xing | VbrKind::Vbri)),
                encoder_delay: gapless.map(|g| g.encoder_delay),
                padding: gapless.map(|g| g.padding),
                encoder,
                gapless: self.keep.is_some(),
            }),
        }
    }

    /// The frame the next read starts at.
    pub const fn current_frame(&self) -> u64 {
        self.pos
    }

    /// The source, positioned wherever the last read left it.
    pub fn into_inner(self) -> R {
        self.window.into_inner()
    }

    /// The source.
    pub const fn get_ref(&self) -> &R {
        self.window.reader()
    }

    /// Decodes the next frame into the scratch buffer, dropping what the start trim or a seek
    /// leaves out. Returns `false` at the end of the stream.
    fn fill_scratch(&mut self) -> Result<bool> {
        let spf = self.spf as usize;
        loop {
            if self.next >= self.index.len() {
                self.extend_index(self.next + 1)?;
            }
            let Some(&entry) = self.index.get(self.next) else {
                return Ok(false);
            };
            let k = self.next;
            self.next += 1;
            let data = self.window.get(entry.offset, usize::from(entry.len) + MARGIN)?;
            let decoded = self.decoder.decode_frame(data, &mut self.scratch);
            if k < self.lead {
                // Decoded only to fill the bit reservoir.
                continue;
            }
            let wanted = spf * self.channels;
            match decoded {
                Ok(f) if f.samples == spf && f.channels == self.channels => {},
                Ok(f) if f.samples == spf && f.channels == 1 && self.channels == 2 => upmix(&mut self.scratch, spf),
                Ok(_) => {
                    return Err(Error::Malformed(Box::new(crate::error::Malformed {
                        format: Some(Format::Mp3),
                        offset: Some(entry.offset),
                        what: "the stream changes from mono to stereo".into(),
                        source: None,
                    })));
                },
                // A damaged frame is silence, so the frames after it keep their positions.
                Err(_) => {
                    if let Some(s) = self.scratch.get_mut(..wanted) {
                        s.fill(0.0);
                    }
                },
            }
            let mut at = 0;
            if self.skip > 0 {
                let drop = self.skip.min(spf as u64);
                self.skip -= drop;
                at = drop as usize;
                if at == spf {
                    continue;
                }
            }
            self.scratch_at = at;
            self.scratch_len = spf;
            return Ok(true);
        }
    }

    /// Decodes up to `stride` frames into `out`, which holds `stride` samples of each channel
    /// one channel after another, and returns how many it decoded.
    fn decode_into<T: StandardSample>(&mut self, out: &mut [T], stride: usize) -> Result<usize> {
        let mut done = 0;
        while done < stride {
            if self.scratch_at == self.scratch_len && !self.fill_scratch()? {
                break;
            }
            let take = (stride - done).min(self.scratch_len - self.scratch_at);
            let ch = self.channels;
            let src = self
                .scratch
                .get(self.scratch_at * ch..(self.scratch_at + take) * ch)
                .unwrap_or_default();
            emit(out, stride, done, src, ch);
            done += take;
            self.scratch_at += take;
        }
        Ok(done)
    }

    /// Decodes up to `frames` frames into `buffer`, converted to `T`, and returns how many it
    /// decoded: fewer at the end of the stream, and 0 once it has ended.
    ///
    /// # Errors
    ///
    /// A buffer whose channel count or rate differs from the stream's (the buffer and position
    /// are then unchanged), an I/O error, or a stream that turns from mono to stereo.
    pub fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frames: NonZeroUsize,
    ) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        let ch = self.channels;
        crate::traits::check_read_buffer(buffer, ch, self.sample_rate)?;
        let mut want = frames.get();
        if let Some(total) = self.total {
            want = want.min(usize::try_from(total.saturating_sub(self.pos)).unwrap_or(usize::MAX));
        }
        let Some(want) = NonZeroUsize::new(want) else {
            return Ok(0);
        };
        // At least one frame must come before the buffer is touched.
        if self.scratch_at == self.scratch_len && !self.fill_scratch()? {
            self.set_total(self.pos);
            return Ok(0);
        }
        let stride = want.get();
        let done = match crate::traits::planar_slice_for(buffer, want) {
            Some(out) => {
                let done = self.decode_into(out, stride)?;
                if let Some(d) = NonZeroUsize::new(done)
                    && done < stride
                {
                    buffer.truncate_frames(d)?;
                }
                done
            },
            None => {
                let mut planar = vec![T::default(); stride * ch];
                let done = self.decode_into(&mut planar, stride)?;
                if done < stride {
                    // Close the gaps between the channels.
                    for c in 1..ch {
                        planar.copy_within(c * stride..c * stride + done, c * done);
                    }
                    planar.truncate(done * ch);
                }
                crate::traits::fill_planar(buffer, planar, ch)?;
                done
            },
        };
        if done < stride {
            self.set_total(self.pos + done as u64);
        }
        self.pos += done as u64;
        Ok(done)
    }

    /// Decodes up to `max` frames (all that are left with `None`) from the position into one
    /// interleaved vector, converted to `T`, and moves the position past them. Memory is reserved
    /// once where the length is known, and each frame is converted in order with no scatter.
    pub(crate) fn read_interleaved<T: StandardSample>(&mut self, max: Option<u64>) -> Result<Vec<T>> {
        let left = match (self.total, max) {
            (Some(t), Some(m)) => Some(t.saturating_sub(self.pos).min(m)),
            (Some(t), None) => Some(t.saturating_sub(self.pos)),
            (None, m) => m,
        };
        let ch = self.channels;
        let mut out: Vec<T> = Vec::new();
        if let Some(n) = left.and_then(|n| usize::try_from(n).ok()) {
            out.reserve_exact(n.saturating_mul(ch));
        }
        let mut wanted = left.map_or(usize::MAX, |n| usize::try_from(n).unwrap_or(usize::MAX));
        while wanted > 0 {
            if self.scratch_at == self.scratch_len && !self.fill_scratch()? {
                break;
            }
            let take = wanted.min(self.scratch_len - self.scratch_at);
            let src = self
                .scratch
                .get(self.scratch_at * ch..(self.scratch_at + take) * ch)
                .unwrap_or_default();
            out.extend(src.iter().map(|&s| T::convert_from(s)));
            self.scratch_at += take;
            wanted -= take;
        }
        let done = (out.len() / ch) as u64;
        // The loop stops early only at the end of the stream.
        if wanted > 0 {
            self.set_total(self.pos + done);
        }
        self.pos += done;
        Ok(out)
    }

    /// Decodes the whole stream from the start on up to `threads` threads into one interleaved
    /// vector, as [`read_interleaved`](Self::read_interleaved) would. `bytes` are the bytes of the
    /// source the reader was opened on, from offset 0. Each thread decodes a run of frames into
    /// its own part of the output, after decoding the frames before the run that the bit
    /// reservoir and filterbank need (`rump3::preroll_frames`), so the result equals a serial
    /// decode bit for bit. `None` when the stream is too short to split, or the length is unknown.
    pub(crate) fn read_interleaved_parallel<T>(&mut self, bytes: &[u8], threads: usize) -> Result<Option<Vec<T>>>
    where
        T: StandardSample + Send,
    {
        self.extend_index(usize::MAX)?;
        let (Some(total), true) = (self.total, self.pos == 0 && self.next == 0) else {
            return Ok(None);
        };
        let n = self.index.len();
        let threads = threads.min(n / 16);
        let Ok(total) = usize::try_from(total) else {
            return Ok(None);
        };
        if threads < 2 || u64::try_from(bytes.len()).map_or(true, |len| len < self.window.end()) {
            return Ok(None);
        }
        let records: Vec<FrameRecord> = self
            .index
            .iter()
            .map(|e| FrameRecord {
                offset: usize::try_from(e.offset).unwrap_or(usize::MAX),
                len: usize::from(e.len),
                header: self.first,
                main_data_begin: e.main_data_begin,
                main_data_len: e.main_data_len,
            })
            .collect();
        let (spf, ch, lead) = (self.spf as usize, self.channels, self.lead);
        let skip = usize::try_from(self.start_skip).unwrap_or(usize::MAX);
        // The output frame where frame `k`'s samples start, clamped to the output.
        let out_at = |k: usize| (k.saturating_sub(lead) * spf).saturating_sub(skip).min(total);
        let mut out = vec![T::default(); total * ch];
        let mut parts: Vec<(usize, usize, &mut [T])> = Vec::with_capacity(threads);
        let mut rest: &mut [T] = &mut out;
        let mut done = 0;
        for t in 0..threads {
            let (a, b) = (n * t / threads, n * (t + 1) / threads);
            let len = (out_at(b) - out_at(a)) * ch;
            let all = std::mem::take(&mut rest);
            let (part, tail) = all.split_at_mut(len.min(all.len()));
            rest = tail;
            done += part.len();
            parts.push((a, b, part));
        }
        if done != total * ch {
            return Ok(None);
        }
        let mono_stream = ch == 1;
        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = parts
                .into_iter()
                .map(|(a, b, part)| {
                    let records = &records;
                    std::thread::Builder::new()
                        .stack_size(2 << 20)
                        .spawn_scoped(scope, move || {
                            decode_run(
                                bytes,
                                records,
                                a,
                                b,
                                part,
                                RunLayout {
                                    spf,
                                    ch,
                                    lead,
                                    skip,
                                    total,
                                    out_at: out_at(a),
                                    mono_stream,
                                },
                            )
                        })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h {
                    Ok(h) => h
                        .join()
                        .unwrap_or_else(|_| Err(Error::malformed(Some(Format::Mp3), "decoder thread failed"))),
                    Err(e) => Err(Error::Io(e)),
                })
                .collect()
        });
        for r in results {
            r?;
        }
        self.pos = total as u64;
        self.next = n;
        Ok(Some(out))
    }

    /// Moves to `frame`, so that the next read starts there and gives the samples a read from
    /// the start would give.
    ///
    /// # Errors
    ///
    /// A frame past the end ([`Error::InvalidInput`](crate::Error::InvalidInput)), or an I/O
    /// error.
    pub fn seek_to(&mut self, frame: u64) -> Result<()> {
        let past_end = |total: u64| {
            Error::invalid_input(format!("frame {frame} is past the end of the stream ({total} frames)"))
        };
        if let Some(total) = self.total
            && frame > total
        {
            return Err(past_end(total));
        }
        let raw = frame.saturating_add(self.start_skip);
        let target = usize::try_from(raw / self.spf)
            .unwrap_or(usize::MAX)
            .saturating_add(self.lead);
        self.extend_index(target.saturating_add(1))?;
        if target >= self.index.len() {
            // Past the last frame: only the end itself is a position.
            let total = self.total.unwrap_or(self.pos);
            if frame != total {
                return Err(past_end(total));
            }
            self.next = self.index.len();
        } else {
            let span_start = target.saturating_sub(PREROLL_SPAN);
            let records: Vec<FrameRecord> = self
                .index
                .get(span_start..=target)
                .unwrap_or_default()
                .iter()
                .map(|e| FrameRecord {
                    offset: 0,
                    len: usize::from(e.len),
                    header: self.first,
                    main_data_begin: e.main_data_begin,
                    main_data_len: e.main_data_len,
                })
                .collect();
            let preroll = rump3::preroll_frames(&records, target - span_start);
            self.decoder.reset();
            for k in target - preroll..target {
                let Some(&entry) = self.index.get(k) else { break };
                let data = self.window.get(entry.offset, usize::from(entry.len) + MARGIN)?;
                // Decoded for the decoder's state only.
                let _ = self.decoder.decode_frame(data, &mut self.scratch);
            }
            self.next = target;
        }
        self.skip = raw % self.spf;
        self.scratch_at = 0;
        self.scratch_len = 0;
        self.pos = frame;
        Ok(())
    }

    pub(crate) fn base_audio_info(&self) -> BaseAudioInfo {
        let ch = self.channels as u16;
        let frames = usize::try_from(self.total.unwrap_or(0)).unwrap_or(usize::MAX);
        BaseAudioInfo::new(
            self.info.sample_rate,
            ch,
            32,
            4,
            self.sample_rate * u32::from(ch) * 4,
            ch * 4,
            frames.saturating_mul(self.channels),
            self.info.duration().unwrap_or_default(),
            crate::Format::Mp3,
            ValidatedSampleType::F32.into(),
        )
    }
}

/// What a thread of [`StreamedMp3File::read_interleaved_parallel`] needs to place its frames.
#[derive(Clone, Copy)]
struct RunLayout {
    spf: usize,
    ch: usize,
    lead: usize,
    skip: usize,
    total: usize,
    /// The output frame where the thread's part starts.
    out_at: usize,
    mono_stream: bool,
}

/// Decodes frames `a..b` of `records` into `part`, after the frames before `a` that the decoder
/// state needs, with the same rules as the serial reader: frames before `lead` only fill the
/// reservoir, a damaged frame is silence, a mono frame of a stereo stream is on both channels.
fn decode_run<T: StandardSample>(
    bytes: &[u8],
    records: &[FrameRecord],
    a: usize,
    b: usize,
    part: &mut [T],
    l: RunLayout,
) -> Result<()> {
    let mut decoder = Box::new(Decoder::new());
    let mut scratch = vec![0.0f32; MAX_SAMPLES_PER_FRAME];
    let preroll = rump3::preroll_frames(records, a);
    for r in records.get(a - preroll..a).unwrap_or_default() {
        let _ = decoder.decode_frame(bytes.get(r.offset..).unwrap_or_default(), &mut scratch);
    }
    for (k, r) in records.iter().enumerate().take(b).skip(a) {
        let decoded = decoder.decode_frame(bytes.get(r.offset..).unwrap_or_default(), &mut scratch);
        if k < l.lead {
            continue;
        }
        match decoded {
            Ok(f) if f.samples == l.spf && f.channels == l.ch => {},
            Ok(f) if f.samples == l.spf && f.channels == 1 && l.ch == 2 => upmix(&mut scratch, l.spf),
            Ok(_) if l.mono_stream => {
                return Err(Error::Malformed(Box::new(crate::error::Malformed {
                    format: Some(Format::Mp3),
                    offset: Some(r.offset as u64),
                    what: "the stream changes from mono to stereo".into(),
                    source: None,
                })));
            },
            _ => {
                if let Some(s) = scratch.get_mut(..l.spf * l.ch) {
                    s.fill(0.0);
                }
            },
        }
        // Raw sample positions of this frame, then the part of them in the output.
        let raw = (k - l.lead) * l.spf;
        let from = raw.max(l.skip);
        let to = (raw + l.spf).min(l.skip.saturating_add(l.total));
        if from >= to {
            continue;
        }
        let src = scratch.get((from - raw) * l.ch..(to - raw) * l.ch).unwrap_or_default();
        let at = (from - l.skip).saturating_sub(l.out_at) * l.ch;
        if let Some(dst) = part.get_mut(at..at + src.len()) {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = T::convert_from(s);
            }
        }
    }
    Ok(())
}

/// Spreads the `spf` mono samples at the start of `scratch` over two interleaved channels.
#[allow(clippy::indexing_slicing)]
fn upmix(scratch: &mut [f32], spf: usize) {
    if scratch.len() < 2 * spf {
        return;
    }
    // Backwards, so each sample is read before it is overwritten. Indices: i < spf and
    // 2i + 1 < 2 spf <= scratch.len(), checked above.
    for i in (0..spf).rev() {
        let v = scratch[i];
        scratch[2 * i] = v;
        scratch[2 * i + 1] = v;
    }
}

/// Converts the interleaved samples `src` of `ch` channels into `out` at frame `at`, where `out`
/// holds `stride` samples per channel, one channel after another.
#[inline]
fn emit<T: StandardSample>(out: &mut [T], stride: usize, at: usize, src: &[f32], ch: usize) {
    if ch == 1 {
        if let Some(dst) = out.get_mut(at..at + src.len()) {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = T::convert_from(s);
            }
        }
    } else {
        let (pairs, _) = src.as_chunks::<2>();
        let n = pairs.len();
        let (left, right) = out.split_at_mut(stride.min(out.len()));
        if let (Some(left), Some(right)) = (left.get_mut(at..at + n), right.get_mut(at..at + n)) {
            for ((l, r), &[a, b]) in left.iter_mut().zip(right.iter_mut()).zip(pairs) {
                *l = T::convert_from(a);
                *r = T::convert_from(b);
            }
        }
    }
}

/// The info of a reader that is being opened.
fn placeholder_info() -> AudioInfo {
    AudioInfo {
        format: Format::Raw,
        codec: Codec::Mp3,
        sample_rate: std::num::NonZeroU32::MIN,
        channels: std::num::NonZeroU32::MIN,
        channel_layout: None,
        frames: None,
        sample_type: ValidatedSampleType::F32,
        bits_per_sample: None,
        bitrate: None,
        details: FormatDetails::Mp3(default_details()),
    }
}

impl<R> crate::traits::AudioReader for StreamedMp3File<R>
where
    R: ReadSeek,
{
    fn info(&self) -> &AudioInfo {
        &self.info
    }

    #[inline]
    fn position(&self) -> u64 {
        self.pos
    }

    fn seek(&mut self, frame: u64) -> Result<()> {
        self.seek_to(frame)
    }

    #[inline]
    fn read_into<T>(&mut self, buffer: &mut AudioSamples<'_, T>, frames: NonZeroUsize) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        self.read_frames_into(buffer, frames)
    }
}

impl<R> StreamedMp3File<R>
where
    R: ReadSeek,
{
}

impl<R> StreamedMp3File<R>
where
    R: ReadSeek,
{
    /// The path the file was opened from, as given to the constructor.
    pub fn file_path(&self) -> &Path {
        &self.path
    }
}

/// Details for a reader that is being opened.
fn default_details() -> Mp3Details {
    Mp3Details {
        version: MpegVersion::Mpeg1,
        layer: 3,
        mode: Mp3ChannelMode::Stereo,
        vbr: false,
        encoder_delay: None,
        padding: None,
        encoder: None,
        gapless: false,
    }
}

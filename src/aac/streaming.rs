#![deny(clippy::indexing_slicing)]
//! Streamed AAC reading with sample-accurate seeking.

use std::fs::File;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruaac::{AacDecoder, AudioSpecificConfig, SbrSignal, SbrStatus};

use super::{UNIT_FRAMES, Unit, adts, config_error, demux, wave_order};
use crate::error::{Error, Result};
use crate::format::{Codec, Format};
use crate::info::{AacDetails, AudioInfo, FormatDetails};
use crate::registry::PrefixedReader;
use crate::types::{BaseAudioInfo, ValidatedSampleType};
use crate::window::Window;
use crate::{ReadOptions, ReadSeek};

/// Access units decoded at open to find the channels of a stream that states them only there, and
/// HE-AAC data the configuration does not mention.
const PROBE_UNITS: usize = 2;

/// Access units searched for the headers of an HE-AAC stream, which one that starts in the middle
/// repeats only now and then: one to two seconds.
const HEADER_UNITS: usize = 40;

/// Access units a whole-file read decodes in one piece: six seconds at 44.1 kHz. The pieces do not
/// depend on the number of threads, so neither do the samples.
const PIECE_UNITS: usize = 256;

/// Reads AAC from an MP4 or ADTS file a block of frames at a time, from a file or any
/// `Read + Seek` source, and seeks to the exact frame.
///
/// It reads the source in blocks of 64 KiB and keeps 16 bytes for each access unit it knows of.
/// MP4 reads are gapless unless [`ReadOptions::gapless`](crate::ReadOptions::gapless) is off; see
/// the [module docs](super).
pub struct StreamedAacFile<R>
where
    R: ReadSeek,
{
    window: Window<R>,
    path: PathBuf,
    /// The access units found so far, all of them for MP4.
    units: Vec<Unit>,
    /// The scan for more access units, until it reaches the end of an ADTS stream.
    scan: Option<adts::Scan>,
    /// Samples per channel an access unit decodes to: 1024, or 2048 for HE-AAC.
    unit_frames: usize,
    /// The next unit to decode.
    next: usize,
    /// Decoded samples per channel before the audio starts.
    start: u64,
    /// Decoded samples per channel still to drop before output starts.
    skip: u64,
    /// Output frames in the stream, once known.
    total: Option<u64>,
    /// Output position.
    pos: u64,
    decoder: Box<AacDecoder>,
    /// The decoder's channel for each output channel.
    order: Vec<usize>,
    /// The last decoded unit, channel by channel, and how many frames of it were given out.
    scratch: Vec<f32>,
    scratch_at: usize,
    /// Boxed to keep `StreamedAudioReader` no larger than its other variants.
    info: Box<AudioInfo>,
}

impl<R> std::fmt::Debug for StreamedAacFile<R>
where
    R: ReadSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedAacFile")
            .field("path", &self.path)
            .field("format", &self.info.format)
            .field("channels", &self.info.channels)
            .field("sample_rate", &self.info.sample_rate)
            .field("position", &self.pos)
            .field("frames", &self.total)
            .finish_non_exhaustive()
    }
}

impl<R> StreamedAacFile<R>
where
    R: ReadSeek,
{
    /// Opens the MP4 or ADTS file that starts at the source's current position, gapless.
    ///
    /// # Errors
    ///
    /// An I/O error, a file with no AAC in it, or AAC of a profile this crate does not decode.
    pub fn new(reader: R) -> Result<Self> {
        Self::with_options(reader, PathBuf::new(), &ReadOptions::default())
    }

    /// As [`new`](Self::new), with the path that error messages and
    /// [`file_path`](Self::file_path) report, and the format and gapless settings of `opts`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_options(mut reader: R, path: PathBuf, opts: &ReadOptions) -> Result<Self> {
        let mp4 = match opts.forced_format() {
            Some(format) => format == Format::Mp4,
            None => crate::registry::sniff_reader(&mut reader)? == Some(Format::Mp4),
        };
        Self::open(reader, path, mp4, opts.is_gapless(), false)
    }

    /// Opens an MP4 file, or an ADTS stream. With `count`, an ADTS stream is scanned to its end
    /// now, so that the length is known.
    pub(crate) fn open(mut reader: R, path: PathBuf, mp4: bool, gapless: bool, count: bool) -> Result<Self> {
        use std::io::SeekFrom;
        let origin = reader.stream_position()?;
        let track = if mp4 {
            Some(demux::read_track(&mut reader)?)
        } else {
            None
        };
        let end = reader.seek(SeekFrom::End(0))?;
        let mut window = Window::new(reader, end);
        let format = if mp4 { Format::Mp4 } else { Format::Adts };

        let (config, units, scan, track) = match track {
            Some(mut track) => {
                let units = std::mem::take(&mut track.units);
                (track.config.clone(), units, None, Some(track))
            },
            None => {
                let mut scan = adts::Scan {
                    pos: adts::skip_id3v2(&mut window, origin)?,
                    stream: None,
                };
                let first = adts::next_unit(&mut window, &mut scan)?;
                let (Some(first), Some(s)) = (first, scan.stream) else {
                    return Err(Error::malformed(Some(format), "no ADTS frame found"));
                };
                let config = AudioSpecificConfig::from_adts(s.profile, s.rate_index, s.channels)
                    .map_err(|e| config_error(e, format))?;
                (config, vec![first], Some(scan), None)
            },
        };
        let sample_rate = NonZeroU32::new(config.output_sample_rate())
            .ok_or_else(|| Error::malformed(Some(format), "the sample rate is zero"))?;
        let decoder = AacDecoder::new(&config).map_err(|e| config_error(e, format))?;
        let mut me = StreamedAacFile {
            window,
            path,
            units,
            scan,
            unit_frames: config.frame_length(),
            next: 0,
            start: 0,
            skip: 0,
            total: None,
            pos: 0,
            decoder: Box::new(decoder),
            order: Vec::new(),
            scratch: Vec::new(),
            scratch_at: config.frame_length(),
            info: Box::new(AudioInfo {
                format,
                codec: Codec::Aac,
                sample_rate,
                channels: NonZeroU32::MIN,
                channel_layout: None,
                frames: None,
                sample_type: ValidatedSampleType::F32,
                bits_per_sample: None,
                bitrate: None,
                details: FormatDetails::Aac(AacDetails::default()),
            }),
        };
        let mut details = AacDetails {
            fragmented: track.as_ref().is_some_and(|t| t.fragmented),
            ..AacDetails::default()
        };
        me.probe()?;
        if let SbrSignal::Present { ps, .. } = me.decoder.config().sbr() {
            details.sbr = true;
            details.parametric_stereo = ps;
        }
        if count {
            me.extend_units(usize::MAX)?;
        }

        if me.scan.is_none() {
            let decoded = me.units.len() as u64 * me.unit_frames as u64;
            let (start, keep) = match track {
                Some(mut track) => {
                    std::mem::swap(&mut track.units, &mut me.units);
                    let range = track.audio_range(me.info.sample_rate.get(), me.unit_frames);
                    me.units = track.units;
                    range
                },
                None => (None, None),
            };
            let from = start.unwrap_or(0);
            let keep = keep.unwrap_or(decoded.saturating_sub(from));
            details.encoder_delay = start;
            if start.is_some() {
                details.padding = Some(decoded.saturating_sub(from + keep));
            }
            details.gapless = gapless && start.is_some();
            me.start = if gapless { from } else { 0 };
            me.total = Some(if gapless { keep } else { decoded });
        }
        me.skip = me.start;
        me.info.frames = me.total;
        me.info.bitrate = me.bitrate();
        me.info.details = FormatDetails::Aac(details);
        Ok(me)
    }

    /// Decodes the first units to learn what the configuration may leave out: the channel layout,
    /// and that the stream is HE-AAC. The decoder is then reset.
    fn probe(&mut self) -> Result<()> {
        self.extend_units(PROBE_UNITS)?;
        let mut sbr = matches!(self.decoder.config().sbr(), SbrSignal::Present { .. });
        if !sbr {
            self.scratch = vec![0.0; ruaac::MAX_CHANNELS * self.unit_frames];
            for k in 0..PROBE_UNITS {
                sbr |= self.decode_unit(k)? == Some(SbrStatus::NotDecoded);
            }
        }
        if sbr {
            self.probe_sbr()?;
        }
        let positions = self.decoder.channel_layout();
        let Some(channels) = NonZeroU32::new(positions.len() as u32) else {
            return Err(Error::malformed(
                Some(self.info.format),
                "the stream does not state its channels",
            ));
        };
        let (order, layout) = wave_order(positions);
        self.order = order;
        self.info.channels = channels;
        self.info.channel_layout = layout;
        self.scratch = vec![0.0; positions.len() * self.unit_frames];
        self.decoder.reset();
        Ok(())
    }

    /// Finds how an HE-AAC stream decodes and sets the decoder up for it, with the stream's headers
    /// read, so that a seek finds them too.
    fn probe_sbr(&mut self) -> Result<()> {
        self.extend_units(HEADER_UNITS)?;
        let mut first = Vec::new();
        for k in 0..self.units.len().min(HEADER_UNITS) {
            first.push(self.unit_data(k)?.to_vec());
        }
        let format = self.info.format;
        // The search stops at the access unit that settles it.
        let mut searched = 0;
        let config = self
            .decoder
            .config()
            .detect_sbr(first.iter().map(Vec::as_slice).inspect(|_| searched += 1))
            .map_err(|e| config_error(e, format))?;
        self.info.sample_rate = NonZeroU32::new(config.output_sample_rate())
            .ok_or_else(|| Error::malformed(Some(format), "the sample rate is zero"))?;
        self.unit_frames = config.frame_length();
        self.scratch_at = self.unit_frames;
        *self.decoder = AacDecoder::new(&config).map_err(|e| config_error(e, format))?;
        self.scratch = vec![0.0; ruaac::MAX_CHANNELS * self.unit_frames];
        for unit in first.iter().take(searched.max(PROBE_UNITS)) {
            // Only for the headers: a unit that does not decode has none.
            let _ = self.decoder.decode(unit, &mut self.scratch);
        }
        Ok(())
    }

    /// The average bit rate of the units known so far.
    fn bitrate(&self) -> Option<u32> {
        let bytes: u64 = self.units.iter().map(|u| u64::from(u.len)).sum();
        let frames = self.units.len() as u64 * self.unit_frames as u64;
        let bits = u128::from(bytes) * 8 * u128::from(self.info.sample_rate.get());
        // A couple of units say nothing about the average.
        if self.scan.is_some() {
            return None;
        }
        u32::try_from(bits.checked_div(u128::from(frames))?).ok()
    }

    /// Finds units until `count` of them are known or the stream ends.
    fn extend_units(&mut self, count: usize) -> Result<()> {
        while self.units.len() < count {
            let Some(scan) = &mut self.scan else {
                return Ok(());
            };
            match adts::next_unit(&mut self.window, scan)? {
                Some(unit) => self.units.push(unit),
                None => {
                    self.scan = None;
                    let decoded = self.units.len() as u64 * self.unit_frames as u64;
                    self.set_total(decoded);
                    self.info.bitrate = self.bitrate();
                },
            }
        }
        Ok(())
    }

    fn set_total(&mut self, total: u64) {
        self.total = Some(total);
        self.info.frames = Some(total);
    }

    /// Decodes unit `k` into the scratch buffer and returns whether it carried HE-AAC data, or
    /// `None` for a unit that fails to decode or does not exist.
    fn decode_unit(&mut self, k: usize) -> Result<Option<SbrStatus>> {
        let Some(unit) = self.units.get(k) else {
            return Ok(None);
        };
        let data = unit_bytes(&mut self.window, *unit)?;
        Ok(self.decoder.decode(data, &mut self.scratch).ok().map(|info| info.sbr))
    }

    /// The bytes of unit `k`, none where it does not exist.
    fn unit_data(&mut self, k: usize) -> Result<&[u8]> {
        match self.units.get(k) {
            Some(&unit) => unit_bytes(&mut self.window, unit),
            None => Ok(&[]),
        }
    }

    /// The frame the next read starts at.
    pub const fn current_frame(&self) -> u64 {
        self.pos
    }

    /// The path the file was opened from, as given to the constructor.
    pub fn file_path(&self) -> &Path {
        &self.path
    }

    /// The source, positioned wherever the last read left it.
    pub fn into_inner(self) -> R {
        self.window.into_inner()
    }

    /// The source.
    pub const fn get_ref(&self) -> &R {
        self.window.reader()
    }

    /// Decodes the next unit into the scratch buffer, dropping what the start trim or a seek leaves
    /// out. Returns `false` at the end of the stream.
    fn fill_scratch(&mut self) -> Result<bool> {
        loop {
            self.extend_units(self.next.saturating_add(1))?;
            if self.next >= self.units.len() {
                return Ok(false);
            }
            if self.decode_unit(self.next)?.is_none() {
                // A damaged unit is silence, so the units after it keep their positions.
                self.scratch.fill(0.0);
            }
            self.next += 1;
            let drop = self.skip.min(self.unit_frames as u64);
            self.skip -= drop;
            self.scratch_at = drop as usize;
            if self.scratch_at < self.unit_frames {
                return Ok(true);
            }
        }
    }

    /// Decodes up to `stride` frames into `out`, which holds `stride` samples of each channel one
    /// channel after another, and returns how many it decoded.
    fn decode_into<T: StandardSample>(&mut self, out: &mut [T], stride: usize) -> Result<usize> {
        let mut done = 0;
        while done < stride {
            if self.scratch_at == self.unit_frames && !self.fill_scratch()? {
                break;
            }
            let take = (stride - done).min(self.unit_frames - self.scratch_at);
            for (channel, &coded) in out.chunks_exact_mut(stride).zip(&self.order) {
                let from = coded * self.unit_frames + self.scratch_at;
                let src = self.scratch.get(from..from + take).unwrap_or_default();
                let dst = channel.get_mut(done..done + take).unwrap_or_default();
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = T::convert_from(s);
                }
            }
            done += take;
            self.scratch_at += take;
        }
        Ok(done)
    }

    /// Frames from the position to the end, where the length is known.
    fn left(&self) -> Option<u64> {
        self.total.map(|total| total.saturating_sub(self.pos))
    }

    /// Decodes up to `frames` frames into `buffer`, converted to `T`, and returns how many it
    /// decoded: fewer at the end of the stream, and 0 once it has ended.
    ///
    /// # Errors
    ///
    /// A buffer whose channel count or rate differs from the stream's (the buffer and position are
    /// then unchanged), an I/O error, or an ADTS stream that changes its rate or channels.
    pub fn read_frames_into<T>(&mut self, buffer: &mut AudioSamples<'_, T>, frames: NonZeroUsize) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        let channels = self.order.len();
        crate::traits::check_read_buffer(buffer, channels, self.info.sample_rate.get())?;
        let want = self.left().map_or(frames.get(), |left| {
            frames.get().min(usize::try_from(left).unwrap_or(usize::MAX))
        });
        let Some(want) = NonZeroUsize::new(want) else {
            return Ok(0);
        };
        // At least one frame must come before the buffer is touched.
        if self.scratch_at == self.unit_frames && !self.fill_scratch()? {
            self.set_total(self.pos);
            return Ok(0);
        }
        let stride = want.get();
        let done = match crate::traits::planar_slice_for(buffer, want) {
            Some(out) => {
                let done = self.decode_into(out, stride)?;
                if let Some(d) = NonZeroUsize::new(done).filter(|_| done < stride) {
                    buffer.truncate_frames(d)?;
                }
                done
            },
            None => {
                let mut planar = vec![T::default(); stride * channels];
                let done = self.decode_into(&mut planar, stride)?;
                close_gaps(&mut planar, channels, stride, done);
                crate::traits::fill_planar(buffer, planar, channels)?;
                done
            },
        };
        self.pos += done as u64;
        if done < stride {
            self.set_total(self.pos);
        }
        Ok(done)
    }

    /// Decodes up to `max` frames (all that are left with `None`) into new audio and moves the
    /// position past them. The length is known: the stream was opened with `count`.
    pub(crate) fn read_rest<T>(&mut self, max: Option<u64>) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let left = self.left().unwrap_or(0);
        let channels = self.order.len();
        let stride = usize::try_from(max.map_or(left, |m| m.min(left))).unwrap_or(usize::MAX);
        let nothing = || Error::invalid_input("the range holds no frame of this file");
        let samples = stride.checked_mul(channels).ok_or_else(nothing)?;
        let mut planar = vec![T::default(); samples];
        let done = self.decode_into(&mut planar, stride)?;
        if done == 0 {
            return Err(nothing());
        }
        close_gaps(&mut planar, channels, stride, done);
        self.pos += done as u64;
        self.audio(planar, done)
    }

    /// Audio of `done` frames from samples that lie one channel after another.
    fn audio<T>(&self, planar: Vec<T>, done: usize) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let channels = self.order.len();
        let rate = self.info.sample_rate;
        Ok(if channels == 1 {
            AudioSamples::new_mono(ndarray::Array1::from_vec(planar), rate)?
        } else {
            let array = ndarray::Array2::from_shape_vec((channels, done), planar)
                .map_err(|e| Error::malformed(Some(self.info.format), format!("buffer shape: {e}")))?;
            AudioSamples::new_multi_channel(array, rate)?
        })
    }

    /// Moves to `frame`, so that the next read starts there. The samples equal those of a read from
    /// the start, except in bands coded as noise; see the [module docs](super).
    ///
    /// # Errors
    ///
    /// A frame past the end ([`Error::InvalidInput`](crate::Error::InvalidInput)), or an I/O error.
    pub fn seek_to(&mut self, frame: u64) -> Result<()> {
        let past_end =
            |total: u64| Error::invalid_input(format!("frame {frame} is past the end of the stream ({total} frames)"));
        if let Some(total) = self.total.filter(|&total| frame > total) {
            return Err(past_end(total));
        }
        let decoded = frame.saturating_add(self.start);
        let target = usize::try_from(decoded / self.unit_frames as u64).unwrap_or(usize::MAX);
        self.extend_units(target.saturating_add(1))?;
        if let Some(total) = self.total.filter(|&total| frame > total) {
            return Err(past_end(total));
        }
        // A seek to the end of the last unit leaves no unit to decode.
        let target = target.min(self.units.len());
        self.decoder.reset();
        for k in target.saturating_sub(self.decoder.seek_preroll())..target {
            // Decoded for the decoder's state only.
            self.decode_unit(k)?;
        }
        self.next = target;
        self.skip = decoded % self.unit_frames as u64;
        self.scratch_at = self.unit_frames;
        self.pos = frame;
        Ok(())
    }

    pub(crate) fn base_audio_info(&self) -> BaseAudioInfo {
        let channels = self.order.len() as u16;
        let frames = usize::try_from(self.total.unwrap_or(0)).unwrap_or(usize::MAX);
        BaseAudioInfo::new(
            self.info.sample_rate,
            channels,
            32,
            4,
            self.info.sample_rate.get().saturating_mul(u32::from(channels) * 4),
            channels * 4,
            frames.saturating_mul(self.order.len()),
            self.info.duration().unwrap_or_default(),
            self.info.format,
            ValidatedSampleType::F32.into(),
        )
    }
}

impl StreamedAacFile<File> {
    /// Decodes the whole file on several threads, or `None` when it is too short to split or the
    /// reader has moved. The file is decoded in pieces of [`PIECE_UNITS`], each as after a seek to
    /// its start, so the samples are the same on any number of threads.
    pub(crate) fn read_pieces<T>(&self) -> Result<Option<AudioSamples<'static, T>>>
    where
        T: StandardSample + 'static,
    {
        if self.unit_frames != UNIT_FRAMES || matches!(self.decoder.config().sbr(), SbrSignal::Present { .. }) {
            // The high band of HE-AAC depends on everything before it.
            return Ok(None);
        }
        let pieces = self.units.len().div_ceil(PIECE_UNITS);
        let (Some(total), true) = (self.total, self.pos == 0 && self.next == 0 && pieces > 1) else {
            return Ok(None);
        };
        let (Ok(total), Ok(start)) = (usize::try_from(total), usize::try_from(self.start)) else {
            return Ok(None);
        };
        let channels = self.order.len();
        let Some(samples) = total.checked_mul(channels).filter(|&n| n > 0) else {
            return Ok(None);
        };
        let mut planar = vec![T::default(); samples];

        // The output frame where piece `k` starts.
        let edge = |k: usize| (k * PIECE_UNITS * UNIT_FRAMES).saturating_sub(start).min(total);
        let mut jobs: Vec<Piece<'_, T>> = (0..pieces)
            .map(|k| Piece {
                first: k * PIECE_UNITS,
                skip: start.saturating_sub(k * PIECE_UNITS * UNIT_FRAMES),
                out: Vec::with_capacity(channels),
            })
            .collect();
        for channel in planar.chunks_exact_mut(total) {
            let mut rest = channel;
            for (k, job) in jobs.iter_mut().enumerate() {
                // The last piece takes what is left.
                let len = if k + 1 == pieces {
                    rest.len()
                } else {
                    edge(k + 1) - edge(k)
                };
                let (part, tail) = rest.split_at_mut(len.min(rest.len()));
                job.out.push(part);
                rest = tail;
            }
        }

        let permit = crate::fastio::ThreadsPermit::try_acquire();
        let threads = permit.threads(crate::fastio::decode_threads().min(pieces));
        let queue = std::sync::Mutex::new(jobs.into_iter());
        let work = || -> Result<()> {
            let mut worker = PieceDecoder::new(self)?;
            loop {
                // A lock is only poisoned by a thread that panicked, which the join reports.
                let job = queue.lock().ok().and_then(|mut queue| queue.next());
                match job {
                    Some(piece) => worker.decode(&self.units, &self.order, piece)?,
                    None => return Ok(()),
                }
            }
        };
        std::thread::scope(|scope| {
            let helpers: Vec<_> = (1..threads)
                .map_while(|_| std::thread::Builder::new().spawn_scoped(scope, work).ok())
                .collect();
            let mut result = work();
            for helper in helpers {
                let failed = || Err(Error::malformed(Some(self.info.format), "decoder thread failed"));
                result = result.and(helper.join().unwrap_or_else(|_| failed()));
            }
            result
        })?;
        self.audio(planar, total).map(Some)
    }
}

/// A run of access units and where its samples go.
struct Piece<'a, T> {
    /// The first unit.
    first: usize,
    /// Decoded samples per channel to drop before the first one kept.
    skip: usize,
    /// The output of each channel.
    out: Vec<&'a mut [T]>,
}

/// What a thread needs to decode pieces: its own decoder, and its own window over the file.
struct PieceDecoder<'a> {
    window: Window<PrefixedReader<'a>>,
    decoder: AacDecoder,
    scratch: Vec<f32>,
}

impl<'a> PieceDecoder<'a> {
    fn new(stream: &'a StreamedAacFile<File>) -> Result<Self> {
        let end = stream.window.end();
        let format = stream.info.format;
        Ok(PieceDecoder {
            window: Window::new(PrefixedReader::new(stream.window.reader(), &[], end), end),
            decoder: AacDecoder::new(stream.decoder.config()).map_err(|e| config_error(e, format))?,
            scratch: vec![0.0; stream.order.len() * UNIT_FRAMES],
        })
    }

    /// Decodes one unit into the scratch buffer, as silence when it is damaged.
    fn unit(&mut self, unit: Unit) -> Result<()> {
        let data = unit_bytes(&mut self.window, unit)?;
        if self.decoder.decode(data, &mut self.scratch).is_err() {
            self.scratch.fill(0.0);
        }
        Ok(())
    }

    fn decode<T: StandardSample>(&mut self, units: &[Unit], order: &[usize], piece: Piece<'_, T>) -> Result<()> {
        let Piece {
            first,
            mut skip,
            mut out,
        } = piece;
        self.decoder.reset();
        for &unit in units
            .get(first.saturating_sub(self.decoder.seek_preroll())..first)
            .unwrap_or_default()
        {
            self.unit(unit)?;
        }
        let mut done = 0;
        for &unit in units.iter().skip(first).take(PIECE_UNITS) {
            self.unit(unit)?;
            let drop = skip.min(UNIT_FRAMES);
            skip -= drop;
            for (channel, &coded) in out.iter_mut().zip(order) {
                let src = self.scratch.get(coded * UNIT_FRAMES + drop..(coded + 1) * UNIT_FRAMES);
                let dst = channel.get_mut(done..).unwrap_or_default();
                // The output ends before the last unit does.
                for (d, &s) in dst.iter_mut().zip(src.unwrap_or_default()) {
                    *d = T::convert_from(s);
                }
            }
            done += UNIT_FRAMES - drop;
        }
        Ok(())
    }
}

/// The bytes of `unit`, fewer where the file is cut short.
fn unit_bytes<R: ReadSeek>(window: &mut Window<R>, unit: Unit) -> Result<&[u8]> {
    let len = unit.len as usize;
    let data = window.get(unit.offset, len)?;
    Ok(data.get(..len.min(data.len())).unwrap_or_default())
}

/// Moves each channel's first `done` samples of `stride` next to the channel before it and drops
/// the rest.
fn close_gaps<T: Copy>(planar: &mut Vec<T>, channels: usize, stride: usize, done: usize) {
    if done < stride {
        for c in 1..channels {
            planar.copy_within(c * stride..c * stride + done, c * done);
        }
        planar.truncate(channels * done);
    }
}

impl<R> crate::traits::AudioReader for StreamedAacFile<R>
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

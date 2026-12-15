#![deny(clippy::indexing_slicing)]
//! AAC writing: a whole file, or a block of frames at a time, as MP4 or ADTS.

use std::io::{Seek, SeekFrom, Write};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruaac::AacEncoder;

use super::{UNIT_FRAMES, adts, encode_error, mux, new_encoder, wave_order};
use crate::WriteOptions;
use crate::error::{Error, Result};
use crate::format::Format;

/// Turns audio into access units, and keeps what the container needs to describe them.
struct Encoding {
    /// Boxed: the encoder state is large, and it sits in `StreamedAudioWriter`.
    encoder: Box<AacEncoder>,
    format: Format,
    /// The codec's channel for each input channel.
    order: Vec<usize>,
    /// One unit of input, channel by channel in the codec's order, and the frames it holds.
    pcm: Vec<f32>,
    filled: usize,
    /// The last access unit.
    unit: Vec<u8>,
    /// What every ADTS header states.
    stream: adts::Stream,
    /// The length of each access unit written (MP4 only).
    sizes: Vec<u32>,
    frames: u64,
}

impl Encoding {
    fn new(format: Format, channels: u32, rate: u32, opts: &WriteOptions) -> Result<Self> {
        let encoder = new_encoder(opts, format, rate, channels)?;
        let config = encoder.config();
        let (order, _) = wave_order(config.channel_layout());
        let stream = adts::Stream {
            // AAC-LC.
            profile: 1,
            rate_index: config.sampling_frequency_index().unwrap_or_default(),
            channels: config.channel_configuration(),
        };
        Ok(Encoding {
            pcm: vec![0.0; order.len() * UNIT_FRAMES],
            encoder: Box::new(encoder),
            format,
            order,
            filled: 0,
            unit: Vec::new(),
            stream,
            sizes: Vec::new(),
            frames: 0,
        })
    }

    /// Encodes `audio`, handing the bytes of each finished access unit to `sink`.
    fn write<T, F>(&mut self, audio: &AudioSamples<'_, T>, mut sink: F) -> Result<()>
    where
        T: StandardSample + 'static,
        F: FnMut(&[u8]) -> Result<()>,
    {
        let (channels, rate) = (audio.num_channels().get(), audio.sample_rate().get());
        if channels as usize != self.order.len() || rate != self.encoder.sample_rate() {
            return Err(Error::invalid_input(format!(
                "the writer takes {} channels at {} Hz; this audio has {channels} at {rate} Hz",
                self.order.len(),
                self.encoder.sample_rate(),
            )));
        }
        let view = crate::types::channel_frame_view(audio);
        let frames = view.ncols();
        let mut at = 0;
        while at < frames {
            let take = (UNIT_FRAMES - self.filled).min(frames - at);
            for (row, &coded) in view.rows().into_iter().zip(&self.order) {
                let from = coded * UNIT_FRAMES + self.filled;
                let dst = self.pcm.get_mut(from..from + take).unwrap_or_default();
                let src = row.slice_move(ndarray::s![at..at + take]);
                match src.as_slice() {
                    Some(src) => convert(dst, src.iter()),
                    None => convert(dst, src.iter()),
                }
            }
            at += take;
            self.filled += take;
            if self.filled == UNIT_FRAMES {
                self.filled = 0;
                if self
                    .encoder
                    .encode(&self.pcm, &mut self.unit)
                    .map_err(|e| encode_error(e, self.format))?
                {
                    self.emit(&mut sink)?;
                }
            }
        }
        self.frames += frames as u64;
        Ok(())
    }

    /// Encodes what is left over and flushes the encoder.
    fn finish<F>(&mut self, mut sink: F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        if self.filled > 0 {
            // The last, short unit: its channels have to follow one another.
            for c in 1..self.order.len() {
                let from = c * UNIT_FRAMES;
                self.pcm.copy_within(from..from + self.filled, c * self.filled);
            }
            let last = self.pcm.get(..self.order.len() * self.filled).unwrap_or_default();
            if self
                .encoder
                .encode(last, &mut self.unit)
                .map_err(|e| encode_error(e, self.format))?
            {
                self.emit(&mut sink)?;
            }
            self.filled = 0;
        }
        if self.frames == 0 {
            return Ok(());
        }
        while self
            .encoder
            .finish(&mut self.unit)
            .map_err(|e| encode_error(e, self.format))?
        {
            self.emit(&mut sink)?;
        }
        Ok(())
    }

    /// Hands the last access unit to `sink`, after its header in ADTS.
    fn emit<F>(&mut self, sink: &mut F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        if self.format == Format::Adts {
            let header = adts::header(self.stream, self.unit.len()).ok_or_else(|| {
                Error::unsupported(
                    Some(Format::Adts),
                    "an access unit is too long for an ADTS frame; lower the bit rate, or write MP4",
                )
            })?;
            sink(&header)?;
        } else {
            self.sizes.push(self.unit.len() as u32);
        }
        sink(&self.unit)
    }

    /// The index of an MP4 file whose access units start `data` bytes into it, or `data` bytes
    /// after the index when that comes first.
    fn moov(&self, data: u64, before_data: bool) -> Vec<u8> {
        mux::Track {
            config: &self.encoder.config().to_bytes(),
            rate: self.encoder.sample_rate(),
            channels: self.order.len() as u16,
            sizes: &self.sizes,
            delay: self.encoder.priming() as u64,
            frames: self.frames,
        }
        .moov(data, before_data)
    }
}

fn convert<'a, T: StandardSample>(dst: &mut [f32], src: impl Iterator<Item = &'a T>) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.convert_to();
    }
}

/// Encodes blocks of frames to AAC in an MP4 or ADTS file on any `Write + Seek` destination.
///
/// An MP4 file is complete only after [`finish`](crate::AudioWriter::finish), which writes its
/// index after the audio, with the encoder delay and exact length, so a read gives back exactly the
/// frames written. ADTS frames are complete as they are written; see the [module docs](super).
pub struct StreamedAacWriter<W>
where
    W: Write + Seek,
{
    writer: W,
    encoding: Encoding,
    /// Where the MP4 file starts in the destination.
    origin: u64,
    /// Bytes of access units written.
    bytes: u64,
}

/// Bytes of an MP4 file before its access units, when they come before the index.
const MP4_HEAD: u64 = mux::FTYP.len() as u64 + 16;

impl<W> std::fmt::Debug for StreamedAacWriter<W>
where
    W: Write + Seek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedAacWriter")
            .field("format", &self.encoding.format)
            .field("channels", &self.encoding.order.len())
            .field("sample_rate", &self.encoding.encoder.sample_rate())
            .field("frames_written", &self.encoding.frames)
            .finish_non_exhaustive()
    }
}

impl<W> StreamedAacWriter<W>
where
    W: Write + Seek,
{
    /// A writer of `channels` channels at `sample_rate` Hz, with the bit rate or quality of `opts`.
    /// It writes MP4, or ADTS when `opts` names [`Format::Adts`](crate::Format::Adts).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) for a rate or channel count AAC is not
    /// written with or another format in `opts`, [`Error::InvalidInput`](crate::Error::InvalidInput)
    /// for a bit rate or quality out of range, or an I/O error.
    pub fn new(mut writer: W, channels: u16, sample_rate: u32, opts: &WriteOptions) -> Result<Self> {
        let format = opts.forced_format().unwrap_or(Format::Mp4);
        if !matches!(format, Format::Mp4 | Format::Adts) {
            return Err(Error::unsupported(Some(format), "AAC is written in MP4 and ADTS"));
        }
        let encoding = Encoding::new(format, u32::from(channels), sample_rate, opts)?;
        let mut origin = 0;
        if format == Format::Mp4 {
            origin = writer.stream_position()?;
            writer.write_all(mux::FTYP)?;
            writer.write_all(&mux::mdat_header(0))?;
        }
        Ok(StreamedAacWriter {
            writer,
            encoding,
            origin,
            bytes: 0,
        })
    }

    /// Encodes `audio`, which must have the writer's channel count and sample rate, and writes the
    /// access units finished so far.
    ///
    /// # Errors
    ///
    /// Audio of another layout or rate, or an I/O error.
    pub fn write_audio<T>(&mut self, audio: &AudioSamples<'_, T>) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        let (writer, bytes) = (&mut self.writer, &mut self.bytes);
        self.encoding.write(audio, |unit| {
            writer.write_all(unit)?;
            *bytes += unit.len() as u64;
            Ok(())
        })
    }

    /// Writes the last access units and, for MP4, the index and the size of the audio.
    fn complete(&mut self) -> Result<()> {
        let (writer, bytes) = (&mut self.writer, &mut self.bytes);
        self.encoding.finish(|unit| {
            writer.write_all(unit)?;
            *bytes += unit.len() as u64;
            Ok(())
        })?;
        if self.encoding.format == Format::Mp4 {
            self.writer.write_all(&self.encoding.moov(MP4_HEAD, false))?;
            let end = self.writer.stream_position()?;
            self.writer
                .seek(SeekFrom::Start(self.origin + mux::FTYP.len() as u64))?;
            self.writer.write_all(&mux::mdat_header(self.bytes))?;
            self.writer.seek(SeekFrom::Start(end))?;
        }
        self.writer.flush()?;
        Ok(())
    }
}

/// Writes `audio` to `writer` as a whole AAC file in `format`. An MP4 file is encoded in memory
/// first, so that its index comes before the audio.
pub(crate) fn write_aac_to<T, W>(
    mut writer: W,
    audio: &AudioSamples<'_, T>,
    format: Format,
    opts: &WriteOptions,
) -> Result<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    let mut encoding = Encoding::new(format, audio.num_channels().get(), audio.sample_rate().get(), opts)?;
    let mut data = Vec::new();
    let mut sink = |bytes: &[u8]| {
        data.extend_from_slice(bytes);
        Ok(())
    };
    encoding.write(audio, &mut sink)?;
    encoding.finish(&mut sink)?;
    if format == Format::Mp4 {
        writer.write_all(mux::FTYP)?;
        writer.write_all(&encoding.moov(MP4_HEAD, true))?;
        writer.write_all(&mux::mdat_header(data.len() as u64))?;
    }
    writer.write_all(&data)?;
    writer.flush()?;
    Ok(())
}

impl<W> crate::traits::AudioWriter for StreamedAacWriter<W>
where
    W: Write + Seek,
{
    type Inner = W;

    #[inline]
    fn write<T>(&mut self, audio: &AudioSamples<'_, T>) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        self.write_audio(audio)
    }

    fn frames_written(&self) -> u64 {
        self.encoding.frames
    }

    /// Flushes the destination. Access units reach it as each `write` finishes them.
    fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }

    fn finish(mut self) -> Result<W> {
        self.complete()?;
        Ok(self.writer)
    }
}

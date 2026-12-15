//! Streamed Ogg Vorbis writing.

use std::io::Write;

use audio_samples::{AudioSamples, ConvertTo, traits::StandardSample};
use ruvorbis::{EncodedPacket, EncoderOptions, VorbisEncoder};

use super::stream::wave_to_vorbis;
use crate::error::{Error, Result};
use crate::ogg::page::PageWriter;

/// A serial number for a new logical stream: random, as libogg, oggenc and ffmpeg choose them,
/// so files written here can be concatenated into a valid chained stream (each link needs its
/// own serial).
fn new_serial() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64),
    );
    h.finish() as u32
}

/// Page bodies end once they reach this size, as libvorbis's do: about 4 KiB per page keeps
/// seeking fine-grained.
const PAGE_BODY: usize = 4096;

/// Encodes audio to an Ogg Vorbis stream a block of frames at a time, to any `Write`.
///
/// It needs no `Seek`, so it can write to a pipe or a socket. The headers are written when it is
/// made, each page once it fills, and the last page by [`finish`](crate::AudioWriter::finish).
/// The granule positions record the exact length, so the stream reads back as exactly the frames
/// written.
///
/// Channels are taken in WAVE order and stored in Vorbis order. Any rate and 1 to 255 channels
/// are accepted. Each stream gets a random serial number, so the same audio written twice gives
/// the same packets in pages that differ in their serial number and CRC.
pub struct StreamedVorbisWriter<W>
where
    W: Write,
{
    /// The destination, until `finish` gives it back.
    writer: Option<W>,
    encoder: Box<VorbisEncoder>,
    pages: PageWriter,
    /// Page bytes not yet written.
    out: Vec<u8>,
    channels: u16,
    sample_rate: u32,
    frames_written: u64,
    /// Vorbis channel `v` is input channel `map[v]`.
    map: Vec<usize>,
    /// One `f32` buffer per channel for the block being encoded, in Vorbis order.
    planar: Vec<Vec<f32>>,
    /// Granule position of the last packet written, and whether it ended the stream.
    last_granule: u64,
    ended: bool,
}

impl<W> std::fmt::Debug for StreamedVorbisWriter<W>
where
    W: Write,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedVorbisWriter")
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("frames_written", &self.frames_written)
            .field("finished", &self.writer.is_none())
            .finish_non_exhaustive()
    }
}

impl<W> StreamedVorbisWriter<W>
where
    W: Write,
{
    /// Makes a writer at the encoder's default quality (5 on the -1 to 10 scale) and writes the
    /// headers.
    ///
    /// # Errors
    ///
    /// No channels, more than 255, a rate of 0, or an I/O error.
    pub fn new(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::with_options(writer, channels, sample_rate, EncoderOptions::default())
    }

    /// As [`new`](Self::new), with ruvorbis's encoder options.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), and options out of range.
    pub fn with_options(mut writer: W, channels: u16, sample_rate: u32, options: EncoderOptions) -> Result<Self> {
        let channels8 = u8::try_from(channels).ok().filter(|&c| c > 0).ok_or_else(|| {
            Error::unsupported(
                Some(crate::Format::Ogg),
                format!("Vorbis stores 1 to 255 channels, not {channels}"),
            )
        })?;
        let encoder = VorbisEncoder::new(channels8, sample_rate, options).map_err(encode_error)?;
        let mut pages = PageWriter::new(new_serial(), PAGE_BODY);
        let mut out = Vec::with_capacity(PAGE_BODY * 2);
        let [id, comments, setup] = encoder.header_packets();
        // The identification header alone on the first page; the comment and setup headers end
        // the second (Vorbis I §A.2).
        pages.push(&mut out, id, 0, false);
        pages.flush(&mut out);
        pages.push(&mut out, comments, 0, false);
        pages.push(&mut out, setup, 0, false);
        pages.flush(&mut out);
        writer.write_all(&out)?;
        out.clear();
        let n = usize::from(channels);
        Ok(StreamedVorbisWriter {
            writer: Some(writer),
            encoder: Box::new(encoder),
            pages,
            out,
            channels,
            sample_rate,
            frames_written: 0,
            map: wave_to_vorbis(n),
            planar: vec![Vec::new(); n],
            last_granule: 0,
            ended: false,
        })
    }

    /// Encodes a `(channels, frames)` view whose channel count the caller has checked.
    pub(crate) fn encode_view<T>(&mut self, view: ndarray::ArrayView2<'_, T>) -> Result<()>
    where
        T: StandardSample,
    {
        for (buf, &src) in self.planar.iter_mut().zip(&self.map) {
            buf.clear();
            buf.extend(view.row(src).iter().map(|&s| ConvertTo::<f32>::convert_to(s)));
        }
        let refs: Vec<&[f32]> = self.planar.iter().map(Vec::as_slice).collect();
        let packets = self.encoder.encode(&refs).map_err(encode_error)?;
        self.put(packets)
    }

    /// Writes packets into pages and the finished pages to the destination.
    fn put(&mut self, packets: Vec<EncodedPacket>) -> Result<()> {
        for p in packets {
            self.pages.push(&mut self.out, &p.data, p.granule, p.last);
            self.last_granule = p.granule;
            self.ended |= p.last;
        }
        if !self.out.is_empty() {
            if let Some(w) = self.writer.as_mut() {
                w.write_all(&self.out)?;
            }
            self.out.clear();
        }
        Ok(())
    }

    /// Encodes the rest and writes the last page; gives back the destination.
    fn end(&mut self) -> Result<W> {
        let Some(mut writer) = self.writer.take() else {
            return Err(Error::invalid_input("the Vorbis writer has finished"));
        };
        let packets = self.encoder.finish().map_err(encode_error)?;
        for p in packets {
            self.pages.push(&mut self.out, &p.data, p.granule, p.last);
            self.last_granule = p.granule;
            self.ended |= p.last;
        }
        if !self.ended {
            self.pages.end_empty(&mut self.out, self.last_granule);
        }
        writer.write_all(&self.out)?;
        self.out.clear();
        writer.flush()?;
        Ok(writer)
    }
}

/// Converts a ruvorbis encoder error.
pub(crate) fn encode_error(e: ruvorbis::EncodeError) -> Error {
    match e {
        ruvorbis::EncodeError::InvalidOption(_)
        | ruvorbis::EncodeError::InvalidChannels
        | ruvorbis::EncodeError::InvalidSampleRate => {
            Error::unsupported(Some(crate::Format::Ogg), format!("Vorbis: {e}"))
        },
        _ => Error::invalid_input(format!("Vorbis: {e}")),
    }
}

impl<W> StreamedVorbisWriter<W>
where
    W: Write,
{
    /// Flushes the destination. Pages are written as they fill, so this does not change the
    /// stream.
    pub(crate) fn flush_output(&mut self) -> Result<()> {
        match self.writer.as_mut() {
            Some(w) => Ok(w.flush()?),
            None => Ok(()),
        }
    }

    pub(crate) fn frame_count(&self) -> usize {
        usize::try_from(self.frames_written).unwrap_or(usize::MAX)
    }
}

impl<W> StreamedVorbisWriter<W>
where
    W: Write,
{
    /// Encodes `samples`, which must have the writer's sample rate and channel count.
    pub(crate) fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        if self.writer.is_none() {
            return Err(Error::invalid_input("the Vorbis writer has finished"));
        }
        if samples.num_channels().get() != u32::from(self.channels) {
            return Err(Error::invalid_input(format!(
                "the writer has {} channels and the audio {}",
                self.channels,
                samples.num_channels()
            )));
        }
        if samples.sample_rate().get() != self.sample_rate {
            return Err(Error::invalid_input(format!(
                "the writer is at {} Hz and the audio at {} Hz",
                self.sample_rate,
                samples.sample_rate()
            )));
        }
        self.encode_view(crate::types::channel_frame_view(samples))?;
        let frames = samples.samples_per_channel().get();
        self.frames_written += frames as u64;
        Ok(frames)
    }
}

crate::traits::impl_audio_writer!(StreamedVorbisWriter, std::io::Write, w => {
    let mut w = w;
    w.end()
});

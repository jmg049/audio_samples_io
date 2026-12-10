#![deny(clippy::indexing_slicing)]
//! MP3 writing: a whole file, or a block of frames at a time.

use std::io::{Seek, SeekFrom, Write};

use audio_samples::{AudioSamples, ConvertTo, traits::StandardSample};
use rump3::Encoder;

use super::{check_layout, encode_error, encoder_options};
use crate::WriteOptions;
use crate::error::{Error, Result};

/// Frames encoded per call: four MPEG-1 frames.
const BLOCK_FRAMES: usize = 4 * 1152;

/// Encodes blocks of frames to MP3 (Layer III) on any `Write + Seek` destination.
///
/// The first bytes written are a placeholder for the Info frame, which
/// [`finish`](crate::AudioWriter::finish) writes over with the frame count, seek table, encoder
/// delay and padding, so a read of the file gives exactly the frames written. A destination
/// whose position cannot be read when the writer is made gets no Info frame and still holds a
/// valid stream; see the [module docs](super).
pub struct StreamedMp3Writer<W>
where
    W: Write + Seek,
{
    writer: W,
    /// Boxed: the encoder state is large, and this type sits in `StreamedAudioWriter`.
    encoder: Box<Encoder>,
    channels: usize,
    sample_rate: u32,
    /// Where the Info frame goes, for a destination that can seek.
    info_at: Option<u64>,
    /// Encoded bytes not yet written.
    out: Vec<u8>,
    /// Interleaved `f32` samples of one block.
    pcm: Vec<f32>,
    frames: u64,
    finished: bool,
}

impl<W> std::fmt::Debug for StreamedMp3Writer<W>
where
    W: Write + Seek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedMp3Writer")
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("frames_written", &self.frames)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<W> StreamedMp3Writer<W>
where
    W: Write + Seek,
{
    /// A writer of `channels` channels at `sample_rate` Hz, with the bit rate, quality and
    /// complexity of `opts`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) for a rate MP3 cannot carry or more than
    /// two channels, [`Error::InvalidInput`](crate::Error::InvalidInput) for a bit rate, quality
    /// or complexity out of range.
    pub fn new(mut writer: W, channels: u16, sample_rate: u32, opts: &WriteOptions) -> Result<Self> {
        check_layout(sample_rate, u32::from(channels))?;
        let mut options = encoder_options(opts, sample_rate)?;
        let info_at = writer.stream_position().ok();
        options.info_frame = info_at.is_some();
        let encoder = Encoder::new(sample_rate, usize::from(channels), options).map_err(encode_error)?;
        Ok(StreamedMp3Writer {
            writer,
            encoder: Box::new(encoder),
            channels: usize::from(channels),
            sample_rate,
            info_at,
            out: Vec::new(),
            pcm: Vec::new(),
            frames: 0,
            finished: false,
        })
    }

    /// Encodes `audio`, which must have the writer's channel count and sample rate, and writes
    /// the frames finished so far.
    ///
    /// # Errors
    ///
    /// Audio of another layout or rate, a write after [`finish`](crate::AudioWriter::finish), or
    /// an I/O error.
    pub fn write_audio<T>(&mut self, audio: &AudioSamples<'_, T>) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        if self.finished {
            return Err(Error::invalid_input("the MP3 writer is finished"));
        }
        if audio.num_channels().get() as usize != self.channels || audio.sample_rate().get() != self.sample_rate {
            return Err(Error::invalid_input(format!(
                "the writer takes {} channels at {} Hz; this audio has {} at {} Hz",
                self.channels,
                self.sample_rate,
                audio.num_channels(),
                audio.sample_rate()
            )));
        }
        let writer = &mut self.writer;
        encode_audio(&mut self.encoder, audio, &mut self.pcm, &mut self.out, |bytes| {
            writer.write_all(bytes)?;
            Ok(())
        })?;
        self.frames += audio.samples_per_channel().get() as u64;
        Ok(())
    }

    /// Flushes the encoder, writes the last frames and the Info frame, and flushes the
    /// destination.
    fn complete(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let info = self.encoder.finish(&mut self.out).map_err(encode_error)?;
        self.writer.write_all(&self.out)?;
        self.out.clear();
        if let Some(at) = self.info_at
            && !info.is_empty()
        {
            let end = self.writer.stream_position()?;
            self.writer.seek(SeekFrom::Start(at))?;
            self.writer.write_all(&info)?;
            self.writer.seek(SeekFrom::Start(end))?;
        }
        self.writer.flush()?;
        Ok(())
    }
}

/// Encodes `audio` with `encoder` a block at a time, handing each block's bytes to `sink`, which
/// takes them.
fn encode_audio<T, F>(
    encoder: &mut Encoder,
    audio: &AudioSamples<'_, T>,
    pcm: &mut Vec<f32>,
    out: &mut Vec<u8>,
    mut sink: F,
) -> Result<()>
where
    T: StandardSample + 'static,
    F: FnMut(&[u8]) -> Result<()>,
{
    let view = crate::types::channel_frame_view(audio);
    let frames = view.ncols();
    let mut start = 0;
    while start < frames {
        let end = (start + BLOCK_FRAMES).min(frames);
        interleave(view.slice(ndarray::s![.., start..end]), pcm);
        encoder.encode(pcm, out).map_err(encode_error)?;
        sink(out)?;
        out.clear();
        start = end;
    }
    Ok(())
}

/// Replaces `pcm` with the samples of a `(channels, frames)` view of one or two channels,
/// interleaved and converted to `f32`.
fn interleave<T: StandardSample>(view: ndarray::ArrayView2<'_, T>, pcm: &mut Vec<f32>) {
    pcm.clear();
    let mut rows = view.rows().into_iter();
    match (rows.next(), rows.next()) {
        (Some(left), Some(right)) => {
            pcm.reserve(left.len() * 2);
            for (&l, &r) in left.iter().zip(right.iter()) {
                pcm.push(l.convert_to());
                pcm.push(r.convert_to());
            }
        },
        (Some(mono), None) => pcm.extend(mono.iter().map(|&s| ConvertTo::<f32>::convert_to(s))),
        _ => {},
    }
}

/// Writes `audio` to `writer` as a whole MP3 file. The file is encoded in memory first, so the
/// Info frame is in place without a seek.
pub(crate) fn write_mp3_to<T, W>(mut writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    let rate = audio.sample_rate().get();
    check_layout(rate, audio.num_channels().get())?;
    let options = encoder_options(opts, rate)?;
    let channels = audio.num_channels().get() as usize;
    let mut encoder = Encoder::new(rate, channels, options).map_err(encode_error)?;
    let mut pcm = Vec::new();
    let mut block = Vec::new();
    let mut file = Vec::new();
    encode_audio(&mut encoder, audio, &mut pcm, &mut block, |bytes| {
        file.extend_from_slice(bytes);
        Ok(())
    })?;
    let info = encoder.finish(&mut file).map_err(encode_error)?;
    if let Some(head) = file.get_mut(..info.len()) {
        head.copy_from_slice(&info);
    }
    writer.write_all(&file)?;
    writer.flush()?;
    Ok(())
}

impl<W> crate::traits::AudioWriter for StreamedMp3Writer<W>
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
        self.frames
    }

    /// Writes nothing new: frames reach the destination as each `write` finishes them.
    fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }

    fn finish(mut self) -> Result<W> {
        self.complete()?;
        Ok(self.writer)
    }
}

impl<W> StreamedMp3Writer<W>
where
    W: Write + Seek,
{
}

impl<W> StreamedMp3Writer<W>
where
    W: Write + Seek,
{
}

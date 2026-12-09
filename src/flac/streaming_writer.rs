//! Streaming FLAC file writer for memory-efficient incremental encoding.
//!
//! This module provides [`StreamedFlacWriter`], a streaming writer that writes the FLAC
//! marker and a placeholder STREAMINFO block on construction, then encodes audio one
//! block at a time as frames are supplied. This enables writing large files without
//! buffering the whole stream in memory.
//!
//! # Why streaming FLAC is different from streaming WAV
//!
//! Unlike WAV, FLAC is a *block-based* codec: samples are grouped into fixed-size blocks
//! and each block is entropy-coded into a self-contained frame. The writer therefore
//! buffers incoming samples until a full block (`block_size`) is available, encodes that
//! block with the same routine used by the bulk [`write_flac`](super::write_flac) path,
//! and flushes the encoded frame. Any trailing partial block is encoded by
//! [`finish`](crate::AudioWriter::finish).
//!
//! The total sample count and block sizes in STREAMINFO are unknown up front, so the
//! writer requires a [`WriteSeek`] destination and back-patches the STREAMINFO block on
//! finalize, along with the MD5 signature of the samples.

use std::io::SeekFrom;

use audio_samples::{AudioSamples, traits::StandardSample};

use super::{
    CompressionLevel,
    constants::FLAC_MARKER,
    encoder::{EncoderConfig, FrameEncoder},
    flac_file::{append_channel_i32, flac_bits_per_sample, interleave_le},
    md5::Md5,
    metadata::StreamInfo,
};
use crate::{
    WriteSeek,
    error::{Error, Result},
    types::{ValidatedSampleType, channel_frame_view},
};

/// A streaming FLAC writer that encodes audio incrementally, block by block.
///
/// Unlike [`write_flac`](super::write_flac), which requires the whole signal in memory,
/// `StreamedFlacWriter` writes the FLAC marker and a placeholder STREAMINFO on
/// construction and encodes frames as they are provided. This suits:
/// - Writing files larger than available memory
/// - Real-time recording / capture pipelines
/// - Streaming to seekable network destinations
///
/// # Bit depth
///
/// The output bit depth is fixed at construction from the configured sample type, matching
/// [`write_flac`](crate::flac::write_flac): 16-bit for `i16`, 24-bit for every other supported type. Each call to
/// [`write`](crate::AudioWriter::write) must supply samples that map to the
/// same bit depth.
///
/// # Finalization
///
/// Call [`finish`](crate::AudioWriter::finish) when done to encode the trailing partial
/// block and back-patch STREAMINFO with the final sample count. If the writer is dropped
/// without `finish`, it finalizes on a best-effort basis (errors are swallowed, since
/// [`Drop`] cannot report them); prefer calling `finish` yourself so I/O errors surface.
pub struct StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    /// The underlying seekable writer.
    /// `None` only after `AudioWriter::finish` has taken it back.
    writer: Option<W>,
    /// Number of channels.
    channels: u16,
    /// Sample rate in Hz.
    sample_rate: u32,
    /// FLAC output bit depth (16 or 24).
    bits_per_sample: u8,
    /// Encoding block size (samples per channel per full frame).
    block_size: u32,
    /// Frame encoder, with buffers kept between frames.
    encoder: Box<FrameEncoder>,
    /// MD5 of the samples so far.
    md5: Box<Md5>,
    /// Interleaved bytes of a block, for `md5`.
    md5_bytes: Vec<u8>,
    /// Per-channel buffer of i32 samples not yet emitted as a full block.
    accum: Vec<Vec<i32>>,
    /// Next frame number (FLAC fixed-blocksize frame counter).
    frame_number: u64,
    /// Total frames (samples per channel) accepted so far.
    frames_written: usize,
    /// File offset of the 34-byte STREAMINFO body (for back-patching on finalize).
    streaminfo_offset: u64,
    /// Whether finalize() has run.
    finalized: bool,
}

impl<W> StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    /// Create a streaming FLAC writer for 16-bit output.
    pub fn new_i16(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::new(
            writer,
            channels,
            sample_rate,
            ValidatedSampleType::I16,
            CompressionLevel::default(),
        )
    }

    /// Create a streaming FLAC writer for 24-bit output from 24-bit PCM input.
    pub fn new_i24(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::new(
            writer,
            channels,
            sample_rate,
            ValidatedSampleType::I24,
            CompressionLevel::default(),
        )
    }

    /// Create a streaming FLAC writer for 24-bit output from 32-bit PCM input.
    pub fn new_i32(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::new(
            writer,
            channels,
            sample_rate,
            ValidatedSampleType::I32,
            CompressionLevel::default(),
        )
    }

    /// Create a streaming FLAC writer for 24-bit output from 32-bit float input.
    pub fn new_f32(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::new(
            writer,
            channels,
            sample_rate,
            ValidatedSampleType::F32,
            CompressionLevel::default(),
        )
    }

    /// Create a streaming FLAC writer for 24-bit output from 64-bit float input.
    pub fn new_f64(writer: W, channels: u16, sample_rate: u32) -> Result<Self> {
        Self::new(
            writer,
            channels,
            sample_rate,
            ValidatedSampleType::F64,
            CompressionLevel::default(),
        )
    }

    /// Create a streaming FLAC writer with an explicit sample type and compression level.
    ///
    /// The bit depth is derived from `sample_type` exactly as [`write_flac`](super::write_flac):
    /// 16-bit for [`ValidatedSampleType::I16`], 24-bit otherwise.
    pub fn new(
        mut writer: W,
        channels: u16,
        sample_rate: u32,
        sample_type: ValidatedSampleType,
        level: CompressionLevel,
    ) -> Result<Self> {
        if channels == 0 || channels > 8 {
            return Err(Error::corrupted_data_simple(
                "Invalid channel count for FLAC",
                format!("FLAC supports 1-8 channels, got {channels}"),
            ));
        }

        let bits_per_sample = flac_bits_for(sample_type);
        let block_size = level.block_size();

        // Write the FLAC marker and a placeholder STREAMINFO block. total_samples and the
        // final block sizes are back-patched in finalize() once they are known.
        writer.write_all(&FLAC_MARKER)?;
        let stream_info = StreamInfo {
            min_block_size: block_size as u16,
            max_block_size: block_size as u16,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate,
            channels: channels as u8,
            bits_per_sample,
            total_samples: 0,
            md5_signature: [0; 16],
        };
        let streaminfo_bytes = stream_info.to_bytes();
        writer.write_all(&[0x80])?; // Last metadata block, type 0 (STREAMINFO)
        writer.write_all(&[(streaminfo_bytes.len() >> 16) as u8])?;
        writer.write_all(&[(streaminfo_bytes.len() >> 8) as u8])?;
        writer.write_all(&[streaminfo_bytes.len() as u8])?;
        let streaminfo_offset = writer.stream_position()?;
        writer.write_all(&streaminfo_bytes)?;

        let accum = (0..channels as usize)
            .map(|_| Vec::with_capacity(block_size as usize))
            .collect();

        Ok(Self {
            writer: Some(writer),
            channels,
            sample_rate,
            bits_per_sample,
            block_size,
            encoder: Box::new(FrameEncoder::new(
                EncoderConfig::for_level(level, bits_per_sample, block_size),
                channels as usize,
                block_size as usize,
            )),
            md5: Box::new(Md5::new()),
            md5_bytes: vec![0; block_size as usize * channels as usize * (usize::from(bits_per_sample) / 8)],
            accum,
            frame_number: 0,
            frames_written: 0,
            streaminfo_offset,
            finalized: false,
        })
    }
}

/// FLAC output bit depth for a configured sample type, matching `write_flac`'s rule.
const fn flac_bits_for(sample_type: ValidatedSampleType) -> u8 {
    match sample_type {
        ValidatedSampleType::I16 => 16,
        _ => 24,
    }
}

impl<W> std::fmt::Debug for StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedFlacWriter")
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("bits_per_sample", &self.bits_per_sample)
            .field("block_size", &self.block_size)
            .field("frames_written", &self.frames_written)
            .field("finalized", &self.finalized)
            .finish_non_exhaustive()
    }
}

impl<W> StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    /// Encode `accum[..][start..start + len]` as one frame and write it.
    fn encode_block(&mut self, start: usize, len: usize) -> Result<()> {
        let width = usize::from(self.bits_per_sample) / 8;
        self.md5.update(interleave_le(
            &self.accum.iter().map(|c| &c[start..start + len]).collect::<Vec<_>>(),
            len,
            width,
            &mut self.md5_bytes,
        ));
        let mut slices = [&[][..]; 8];
        for (slice, channel) in slices.iter_mut().zip(&self.accum) {
            *slice = &channel[start..start + len];
        }
        let frame = self
            .encoder
            .encode(
                &slices[..self.accum.len()],
                self.bits_per_sample,
                self.sample_rate,
                self.frame_number,
            )
            .map_err(Error::from)?;
        self.writer
            .as_mut()
            .ok_or_else(|| Error::invalid_input("the FLAC writer has finished"))?
            .write_all(frame)?;
        self.frame_number += 1;
        Ok(())
    }
}

impl<W> StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    /// The destination; an error once [`AudioWriter::finish`](crate::AudioWriter::finish) has
    /// taken it back.
    fn out(&mut self) -> Result<&mut W> {
        self.writer
            .as_mut()
            .ok_or_else(|| Error::invalid_input("the FLAC writer has finished"))
    }

    /// Finalise the stream and give back the destination.
    pub(crate) fn finish_inner(mut self) -> Result<W> {
        self.finalize()?;
        self.writer
            .take()
            .ok_or_else(|| Error::invalid_input("the FLAC writer has finished"))
    }
}

impl<W> StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    pub(crate) fn flush_output(&mut self) -> Result<()> {
        // Flush already-encoded frame bytes; the partial block stays buffered until
        // finalize() so the stream remains a valid fixed-blocksize FLAC stream.
        if let Some(writer) = self.writer.as_mut() {
            writer.flush()?;
        }
        Ok(())
    }

    pub(crate) fn finalize(&mut self) -> Result<()> {
        if self.finalized {
            return Ok(()); // Idempotent
        }

        // Encode any buffered trailing (partial) block as the final frame.
        let remaining = self.accum.first().map(|c| c.len()).unwrap_or(0);
        if remaining > 0 {
            self.encode_block(0, remaining)?;
            for ch in self.accum.iter_mut() {
                ch.clear();
            }
        }

        // Back-patch STREAMINFO with the final sample count and block sizes. For a stream
        // shorter than one block, clamp the reported block size to the sample count, just
        // as the bulk encoder does.
        let total = self.frames_written as u64;
        let final_block = if self.frames_written == 0 {
            self.block_size
        } else {
            self.block_size.min(self.frames_written as u32)
        };
        let stream_info = StreamInfo {
            min_block_size: final_block as u16,
            max_block_size: final_block as u16,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: self.sample_rate,
            channels: self.channels as u8,
            bits_per_sample: self.bits_per_sample,
            total_samples: total,
            md5_signature: std::mem::replace(&mut *self.md5, Md5::new()).finish(),
        };
        let streaminfo_bytes = stream_info.to_bytes();

        let streaminfo_offset = self.streaminfo_offset;
        let writer = self.out()?;
        let end = writer.stream_position()?;
        writer.seek(SeekFrom::Start(streaminfo_offset))?;
        writer.write_all(&streaminfo_bytes)?;
        writer.seek(SeekFrom::Start(end))?;
        writer.flush()?;

        self.finalized = true;
        Ok(())
    }

    pub(crate) fn frame_count(&self) -> usize {
        self.frames_written
    }
}

impl<W> StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    pub(crate) fn write_frames<T>(&mut self, samples: &AudioSamples<'_, T>) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        if self.finalized {
            return Err(Error::corrupted_data_simple(
                "Cannot write to finalized stream",
                "Call write before finish",
            ));
        }

        // Validate channel count.
        let input_channels = samples.num_channels();
        if input_channels.get() != self.channels as u32 {
            return Err(Error::corrupted_data_simple(
                "Channel count mismatch",
                format!(
                    "Writer configured for {} channels, got {} channels",
                    self.channels, input_channels
                ),
            ));
        }

        // Validate bit depth: every chunk must map to the writer's configured depth.
        let chunk_bits = flac_bits_per_sample::<T>();
        if chunk_bits != self.bits_per_sample {
            return Err(Error::corrupted_data_simple(
                "Sample bit-depth mismatch",
                format!(
                    "Writer configured for {}-bit FLAC, but input maps to {}-bit",
                    self.bits_per_sample, chunk_bits
                ),
            ));
        }

        let frames_per_channel = samples.samples_per_channel().get();
        let view = channel_frame_view(samples);
        let bs = self.block_size as usize;
        // Convert only what completes a block, then encode it, so the buffers never outgrow it.
        let mut taken = 0usize;
        while taken < frames_per_channel {
            let held = self.accum.first().map_or(0, Vec::len);
            let take = (bs - held).min(frames_per_channel - taken);
            for (c, out) in self.accum.iter_mut().enumerate() {
                append_channel_i32(view, c, taken, take, out);
            }
            taken += take;
            if held + take == bs {
                self.encode_block(0, bs)?;
                for ch in self.accum.iter_mut() {
                    ch.clear();
                }
            }
        }

        self.frames_written += frames_per_channel;
        Ok(frames_per_channel)
    }
}

/// Best-effort finalization on drop.
///
/// Unlike the WAV writer, FLAC buffers a partial block in memory, so dropping without
/// finalizing would lose those samples *and* leave STREAMINFO's sample count at zero. We
/// therefore finalize on drop, swallowing errors (a destructor cannot report them) and
/// warning in debug builds. Prefer calling [`finish`](crate::AudioWriter::finish) so I/O errors
/// surface.
impl<W> Drop for StreamedFlacWriter<W>
where
    W: WriteSeek,
{
    fn drop(&mut self) {
        if !self.finalized {
            #[cfg(debug_assertions)]
            if self.frames_written > 0 {
                eprintln!(
                    "Warning: StreamedFlacWriter dropped without calling finish(); \
                     finalizing now. Call finish() to surface I/O errors."
                );
            }
            let _ = self.finalize();
        }
    }
}

crate::traits::impl_audio_writer!(StreamedFlacWriter, crate::WriteSeek, w => w.finish_inner());

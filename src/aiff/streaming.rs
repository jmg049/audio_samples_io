//! Streaming AIFF/AIFF-C file reader for memory-efficient audio processing.
//!
//! `StreamedAiffFile` parses the `COMM` chunk (and locates `SSND`) at construction
#![cfg_attr(
    feature = "wav",
    doc = r#" but reads sound data on demand, mirroring [`crate::wav::StreamedWavFile`]. See"#
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = r#" but reads sound data on demand, mirroring `StreamedWavFile` (with the `wav` feature). See"#
)]
//! [`crate::aiff::aiff_file`] for the format details (chunk layout, compression
//! codes, the AIFF 8-bit signed convention).

use std::{
    io::SeekFrom,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::{
    ReadSeek,
    aiff::aiff_file::{
        SoundEncoding, be_u16, be_u32, check_frame_size, decode_sample_be, resolve_encoding,
    },
    aiff::extended::decode_extended,
    error::{Error, Result, ErrorPosition, bytes_at},
    fastio::{extend_header, read_whole_frames},
    types::ValidatedSampleType,
};

/// A streaming AIFF/AIFF-C reader that reads sound data on-demand.
///
/// Unlike [`AiffFile`](crate::aiff::AiffFile), which loads or memory-maps the entire
/// file, `StreamedAiffFile` only parses the `COMM`/`SSND` headers at construction and
/// reads frames incrementally — suitable for files larger than available memory,
/// real-time playback, or any `Read` source, `Seek`able or not (see
/// [`new_forward_only`](Self::new_forward_only)).
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::aiff::StreamedAiffFile;
/// use audio_samples::{AudioSamples, nzu};
/// use std::fs::File;
/// use std::io::BufReader;
/// use std::num::NonZeroU32;
///
/// let file = BufReader::new(File::open("audio.aiff")?);
/// let mut streamed = StreamedAiffFile::new(file)?;
///
/// let channels = NonZeroU32::new(streamed.num_channels() as u32).ok_or("no channels")?;
/// let sample_rate = NonZeroU32::new(streamed.sample_rate()).ok_or("sample rate is 0")?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
/// while streamed.remaining_frames() > 0 {
///     let frames_read = streamed.read_frames_into(&mut buffer, nzu!(1024))?;
///     // Process buffer...
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct StreamedAiffFile<R> {
    /// What `AudioReader::info` reports.
    audio_info: crate::AudioInfo,
    reader: R,
    file_path: PathBuf,
    channels: u16,
    sample_rate: NonZeroU32,
    sample_type: ValidatedSampleType,
    encoding: SoundEncoding,
    total_frames: usize,
    current_frame: usize,
    /// Absolute byte offset where the `SSND` sample data begins. Only
    /// meaningful when `R: Seek`; [`new_forward_only`](Self::new_forward_only)
    /// never seeks and leaves it `0`.
    sound_data_offset: u64,
    byte_buffer: Vec<u8>,
    /// Sound data read from `reader` but not yet returned: what the header scan of
    /// [`new_forward_only`](Self::new_forward_only) read past the header, or the bytes of a read
    /// that failed or ended inside a frame. Used before anything more is read.
    leftover: Vec<u8>,
}

/// Header fields shared by both [`StreamedAiffFile::new`] (`Read + Seek`) and
/// [`StreamedAiffFile::new_forward_only`] (`Read` only).
struct AiffHeaderParse {
    form_type: [u8; 4],
    compression: [u8; 4],
    channels: u16,
    num_frames: usize,
    bits_per_sample: u16,
    sample_rate: NonZeroU32,
    sample_type: ValidatedSampleType,
    encoding: SoundEncoding,
    /// Absolute byte offset (from stream start) where SSND's sample data begins.
    sound_data_offset: u64,
    /// Declared sample-data size from SSND's chunk size minus its
    /// offset/blockSize fields and internal data offset, if computable.
    declared_sound_size: Option<usize>,
    /// Sound-data bytes already buffered past `sound_data_offset` while
    /// scanning for SSND — see the field doc on [`StreamedAiffFile::leftover`].
    overshoot: Vec<u8>,
}

/// Parse the FORM/COMM header and locate (but do not read) SSND's sample data.
/// Shared by both the `Read + Seek` and `Read`-only construction paths.
#[deny(clippy::indexing_slicing)]
fn parse_aiff_header<R: std::io::Read>(reader: &mut R) -> Result<AiffHeaderParse> {
    let mut header_buf = Vec::new();
    if !extend_header(reader, &mut header_buf, 12)? {
        return Err(Error::corrupted_data(
            "File too small to be a valid AIFF file",
            format!("Read {} bytes", header_buf.len()),
            ErrorPosition::new(0).with_description("start of file"),
        ));
    }
    let form_id: [u8; 4] = bytes_at(&header_buf, 0, "FORM id")?;
    if &form_id != b"FORM" {
        return Err(Error::corrupted_data(
            "Data does not start with FORM header",
            format!("Found: {form_id:?}"),
            ErrorPosition::new(0).with_description("FORM header at file start"),
        ));
    }
    let form_type: [u8; 4] = bytes_at(&header_buf, 8, "FORM type")?;
    let is_aifc = &form_type == b"AIFC";
    if &form_type != b"AIFF" && !is_aifc {
        return Err(Error::corrupted_data(
            "FORM type is not AIFF or AIFC",
            format!("Found: {form_type:?}"),
            ErrorPosition::new(8).with_description("FORM type"),
        ));
    }

    let mut available_chunks = Vec::new();
    let mut comm: Option<(u16, usize, u16, f64, [u8; 4])> = None;
    let mut sound_data_offset: Option<u64> = None;
    let mut declared_sound_size: Option<usize> = None;

    let mut offset = 12usize;
    loop {
        if !extend_header(reader, &mut header_buf, offset.saturating_add(8))? {
            break; // no more chunks
        }

        let id: [u8; 4] = bytes_at(&header_buf, offset, "chunk id")?;
        let declared = be_u32(&header_buf, offset + 4, "chunk size")? as usize;
        let body_start = offset + 8;
        available_chunks.push(id);

        if &id == b"COMM" {
            let comm_end = body_start.saturating_add(declared.max(18));
            if !extend_header(reader, &mut header_buf, comm_end)? {
                return Err(Error::corrupted_data(
                    "Unexpected EOF reading COMM chunk",
                    format!("Need {} bytes, have {}", comm_end, header_buf.len()),
                    ErrorPosition::new(body_start),
                ));
            }

            if declared < 18 {
                return Err(Error::corrupted_data(
                    "COMM chunk too small",
                    format!("Expected at least 18 bytes, found {declared}"),
                    ErrorPosition::new(body_start).with_description("COMM chunk body"),
                ));
            }
            let channels = be_u16(&header_buf, body_start, "COMM channel count")?;
            let num_frames = be_u32(&header_buf, body_start + 2, "COMM frame count")? as usize;
            let bits = be_u16(&header_buf, body_start + 6, "COMM sample size")?;
            let rate_bytes: [u8; 10] = bytes_at(&header_buf, body_start + 8, "COMM sample rate")?;
            let rate = decode_extended(&rate_bytes);
            let compression: [u8; 4] = if is_aifc && declared >= 22 {
                bytes_at(&header_buf, body_start + 18, "COMM compression type")?
            } else {
                *b"NONE"
            };
            comm = Some((channels, num_frames, bits, rate, compression));
        } else if &id == b"SSND" {
            let ssnd_header_end = body_start + 8;
            if !extend_header(reader, &mut header_buf, ssnd_header_end)? {
                return Err(Error::corrupted_data(
                    "Unexpected EOF reading SSND chunk",
                    format!("Need {ssnd_header_end} bytes, have {}", header_buf.len()),
                    ErrorPosition::new(body_start),
                ));
            }
            if declared < 8 {
                return Err(Error::corrupted_data(
                    "SSND chunk too small",
                    format!("Expected at least 8 bytes, found {declared}"),
                    ErrorPosition::new(body_start).with_description("SSND chunk body"),
                ));
            }
            // SSND body: offset (u32) + blockSize (u32) + sound data.
            let data_offset = be_u32(&header_buf, body_start, "SSND offset")? as usize;
            let sound_start = ssnd_header_end.saturating_add(data_offset);
            sound_data_offset = Some(sound_start as u64);
            // A source that cannot seek reaches the samples by reading up to them. If it ends
            // first there are none.
            extend_header(reader, &mut header_buf, sound_start)?;
            declared_sound_size = Some(declared.saturating_sub(8).saturating_sub(data_offset));
            // Don't read the sound data itself — that's the point of streaming.
            break;
        }

        let padded = declared.saturating_add(declared & 1); // IFF chunks are word-aligned
        offset = body_start.saturating_add(padded);
    }

    let (channels, num_frames, bits_per_sample, rate, compression) = comm.ok_or_else(|| {
        Error::corrupted_data(
            "COMM chunk not found in AIFF file",
            format!("Found chunks: {available_chunks:?}"),
            ErrorPosition::new(12).with_description("chunk data section"),
        )
    })?;
    let sound_data_offset = sound_data_offset.ok_or_else(|| {
        Error::corrupted_data(
            "SSND chunk not found in AIFF file",
            format!("Found chunks: {available_chunks:?}"),
            ErrorPosition::new(12).with_description("chunk data section"),
        )
    })?;

    if channels == 0 {
        return Err(Error::corrupted_data_simple(
            "Invalid channel count",
            "COMM declares zero channels",
        ));
    }
    let sample_rate = NonZeroU32::new(rate.round() as u32).ok_or_else(|| {
        Error::corrupted_data_simple("Invalid sample rate", format!("COMM declares {rate} Hz"))
    })?;

    let (encoding, sample_type) = resolve_encoding(&compression, bits_per_sample)?;
    check_frame_size(channels, sample_type, sample_rate)?;

    let overshoot = header_buf
        .get(sound_data_offset as usize..)
        .map(<[u8]>::to_vec)
        .unwrap_or_default();

    Ok(AiffHeaderParse {
        form_type,
        compression,
        channels,
        num_frames,
        bits_per_sample,
        sample_rate,
        sample_type,
        encoding,
        sound_data_offset,
        declared_sound_size,
        overshoot,
    })
}

impl<R> StreamedAiffFile<R>
where
    R: ReadSeek,
{
    /// Create a new streaming AIFF reader from any `Read + Seek` source.
    ///
    /// Parses `COMM` and locates `SSND`, but does not read any sound data. See
    /// [`new_forward_only`](Self::new_forward_only) for sources that can't seek.
    ///
    /// # Errors
    ///
    /// Returns an error if the source is not a valid AIFF/AIFF-C stream, the
    /// `COMM`/`SSND` chunks are missing, or the compression code is unsupported.
    pub fn new(reader: R) -> Result<Self> {
        Self::new_with_path(reader, PathBuf::from("<stream>"))
    }

    /// Create a new streaming AIFF reader with an associated path.
    ///
    /// The path is used for error messages and metadata; the reader is the actual
    /// data source.
    pub fn new_with_path(mut reader: R, file_path: PathBuf) -> Result<Self> {
        let parsed = parse_aiff_header(&mut reader)?;

        // Clamp the frame count to the bytes actually present, tolerating a
        // declared SSND size that overruns the stream (e.g. an unfinalised or
        // truncated file), mirroring `StreamedWavFile`.
        let bytes_per_sample = parsed.sample_type.bytes_per_sample().get();
        let frame_bytes = parsed.channels as usize * bytes_per_sample;
        let stream_len = reader.seek(SeekFrom::End(0))?;
        let avail = stream_len.saturating_sub(parsed.sound_data_offset) as usize;
        let declared_size = parsed.declared_sound_size.unwrap_or(avail);
        let sound_size = declared_size.min(avail);
        let frames_in_sound = sound_size / frame_bytes.max(1);
        let total_frames = parsed.num_frames.min(frames_in_sound);

        // Seek to start of sound data — the header scan above may have
        // buffered (and discarded, via `parsed.overshoot`) bytes past it.
        reader.seek(SeekFrom::Start(parsed.sound_data_offset))?;

        let audio_info = crate::aiff::audio_info(
            parsed.channels,
            parsed.sample_rate,
            parsed.sample_type,
            parsed.bits_per_sample,
            total_frames,
            parsed.form_type,
            parsed.compression,
        )?;
        Ok(StreamedAiffFile {
            audio_info,
            reader,
            file_path,
            channels: parsed.channels,
            sample_rate: parsed.sample_rate,
            sample_type: parsed.sample_type,
            encoding: parsed.encoding,
            total_frames,
            current_frame: 0,
            sound_data_offset: parsed.sound_data_offset,
            byte_buffer: Vec::new(),
            leftover: Vec::new(),
        })
    }

    /// Seek to a specific frame position (0-indexed).
    ///
    /// # Errors
    ///
    /// Returns an error if the frame is beyond the end of the stream or seek fails.
    pub fn seek_to_frame(&mut self, frame: usize) -> Result<()> {
        if frame > self.total_frames {
            return Err(Error::seek_error(format!(
                "Frame {} is beyond end of file (total frames: {})",
                frame, self.total_frames
            )));
        }

        let byte_offset = frame as u64 * self.bytes_per_frame() as u64;
        self.reader
            .seek(SeekFrom::Start(self.sound_data_offset + byte_offset))?;
        self.leftover.clear();
        self.current_frame = frame;
        Ok(())
    }

    /// Reset to the beginning of the sound data.
    pub fn reset(&mut self) -> Result<()> {
        self.seek_to_frame(0)
    }
}

impl<R: std::io::Read> StreamedAiffFile<R> {
    /// Create a streaming AIFF reader from any `Read` source that need not
    /// support `Seek` (a network transport, for instance).
    ///
    /// Unlike [`new`](Self::new), this can't seek to the end of the stream to
    /// clamp an oversized or truncated declared `SSND` size — the declared
    /// size is trusted as-is, relying on the underlying `Read` reaching real
    /// EOF to end the stream if it's wrong.
    /// [`seek_to_frame`](StreamedAiffFile::seek_to_frame)/[`reset`](StreamedAiffFile::reset)
    /// (and so [`AudioReader`](crate::AudioReader)) are unavailable: they require `R: Seek`.
    pub fn new_forward_only(reader: R) -> Result<Self> {
        Self::new_forward_only_with_path(reader, PathBuf::from("<stream>"))
    }

    /// [`new_forward_only`](Self::new_forward_only) with an associated path
    /// for error messages and metadata.
    pub fn new_forward_only_with_path(mut reader: R, file_path: PathBuf) -> Result<Self> {
        let parsed = parse_aiff_header(&mut reader)?;

        let bytes_per_sample = parsed.sample_type.bytes_per_sample().get();
        let frame_bytes = (parsed.channels as usize * bytes_per_sample).max(1);
        let total_frames = match parsed.declared_sound_size {
            Some(declared) => parsed.num_frames.min(declared / frame_bytes),
            None => parsed.num_frames,
        };

        let audio_info = crate::aiff::audio_info(
            parsed.channels,
            parsed.sample_rate,
            parsed.sample_type,
            parsed.bits_per_sample,
            total_frames,
            parsed.form_type,
            parsed.compression,
        )?;
        Ok(StreamedAiffFile {
            audio_info,
            reader,
            file_path,
            channels: parsed.channels,
            sample_rate: parsed.sample_rate,
            sample_type: parsed.sample_type,
            encoding: parsed.encoding,
            total_frames,
            current_frame: 0,
            sound_data_offset: 0,
            byte_buffer: Vec::new(),
            leftover: parsed.overshoot,
        })
    }

    /// Get the current frame position.
    #[inline]
    pub const fn current_frame(&self) -> usize {
        self.current_frame
    }

    /// Get the number of remaining frames from the current position.
    #[inline]
    pub const fn remaining_frames(&self) -> usize {
        self.total_frames.saturating_sub(self.current_frame)
    }

    /// Get the total number of frames in the file.
    #[inline]
    pub const fn total_frames(&self) -> usize {
        self.total_frames
    }

    /// Get the sample rate.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate.get()
    }

    /// Get the bytes per frame (block align).
    #[inline]
    pub fn bytes_per_frame(&self) -> usize {
        self.channels as usize * self.sample_type.bytes_per_sample().get()
    }

    /// Get the number of channels.
    #[inline]
    pub const fn num_channels(&self) -> u16 {
        self.channels
    }

    /// The native sample type of the sound data.
    pub const fn sample_type(&self) -> ValidatedSampleType {
        self.sample_type
    }

    /// Fill `buf` with whole frames; see [`read_whole_frames`].
    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize> {
        let frame_bytes = self.bytes_per_frame();
        Ok(read_whole_frames(
            &mut self.reader,
            &mut self.leftover,
            buf,
            frame_bytes,
        )?)
    }

    /// Read frames into a pre-allocated `AudioSamples` buffer.
    ///
    /// Returns the actual number of frames read (may be less at end of stream). The
    /// buffer must have the file's channel count and sample rate, and keeps its layout
    /// (see [`AudioReader::read_into`](crate::AudioReader::read_into)).
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer's channel count or sample rate differs from the
    /// file's (nothing is read), or if reading fails.
    pub fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> Result<usize>
    where
        T: StandardSample + 'static,
    {
        crate::traits::check_read_buffer(buffer, self.channels as usize, self.sample_rate.get())?;
        let frames_available = self.remaining_frames();
        let frames_to_read = frame_count.get().min(frames_available);

        if frames_to_read == 0 {
            return Ok(0);
        }

        let channels = self.channels as usize;
        let bps = self.sample_type.bytes_per_sample().get();
        let frame_bytes = channels * bps;
        let bytes_to_read = frames_to_read * frame_bytes;

        if self.byte_buffer.len() < bytes_to_read {
            self.byte_buffer.resize(bytes_to_read, 0);
        }

        let mut byte_buffer = std::mem::take(&mut self.byte_buffer);
        let bytes_read = self.read_bytes(&mut byte_buffer[..bytes_to_read]);
        self.byte_buffer = byte_buffer;
        let bytes_read = bytes_read?;
        let frames_read = bytes_read / frame_bytes;

        if frames_read == 0 {
            return Ok(0);
        }

        // Decode into planar (channel-major) order. SSND is interleaved, so this both converts
        // and deinterleaves in one pass. The buffer's own memory is used where it can be.
        let (encoding, sample_type) = (self.encoding, self.sample_type);
        let bytes = &self.byte_buffer[..frames_read * frame_bytes];
        let decode = |out: &mut [T]| {
            for (ch, channel) in out.chunks_exact_mut(frames_read).enumerate() {
                for (frame, sample) in channel.iter_mut().enumerate() {
                    let at = (frame * channels + ch) * bps;
                    *sample = decode_sample_be(&bytes[at..at + bps], encoding, sample_type);
                }
            }
        };
        let frames = NonZeroUsize::new(frames_read)
            .ok_or_else(|| Error::corrupted_data_simple("Read failed", "no frames"))?;
        match crate::traits::planar_slice_for(buffer, frames) {
            Some(out) => decode(out),
            None => {
                let mut planar = vec![T::default(); channels * frames_read];
                decode(&mut planar);
                crate::traits::fill_planar(buffer, planar, channels)?;
            },
        }

        self.current_frame += frames_read;
        Ok(frames_read)
    }
}

impl<R: std::io::Read> StreamedAiffFile<R> {
    /// The path the file was opened from, as given to the constructor.
    pub fn file_path(&self) -> &Path {
        &self.file_path
    }
}

crate::traits::impl_audio_reader!(StreamedAiffFile, audio_info);

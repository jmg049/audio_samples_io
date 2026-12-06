//! Streaming WAV file reader for memory-efficient audio processing.
//!
//! This module provides `StreamedWavFile`, a streaming reader that parses WAV headers
//! on construction but reads audio data on-demand, enabling processing of large files
//! without loading them entirely into memory.

use std::{
    io::SeekFrom,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    time::Duration,
};

use audio_samples::{AudioSamples, CastFrom, CastInto, ConvertFrom, ConvertTo, I24, nzu, traits::StandardSample};
use non_empty_slice::NonEmptyVec;

use crate::{
    ReadSeek,
    error::{AudioIOError, AudioIOResult, ErrorPosition},
    fastio::{extend_header, read_full, read_whole_frames},
    traits::{AudioFileMetadata, AudioInfoMarker, AudioStreamRead, AudioStreamReader},
    types::{BaseAudioInfo, FileType, ValidatedSampleType},
    wav::{
        Companding, FormatCode,
        adpcm::AdpcmDecoder,
        chunks::{
            BW64_CHUNK, ChunkDesc, ChunkID, DATA_CHUNK, DS64_CHUNK, FMT_CHUNK, RF64_CHUNK, RIFF_CHUNK, WAVE_CHUNK,
        },
        ds64::Ds64,
        fmt::FmtChunk,
        wav_file::WavFileInfo,
    },
};

/// A streaming WAV file reader that reads audio data on-demand.
///
/// Unlike `WavFile` which loads or memory-maps the entire file, `StreamedWavFile`
/// only parses headers at construction and reads audio frames incrementally.
/// A-law, mu-law, IMA ADPCM and Microsoft ADPCM data decode to 16-bit PCM, as in a
/// whole-file read. ADPCM is read and decoded one block at a time; a seek lands in the
/// middle of a block by decoding that block from its start.
/// This is ideal for:
/// - Processing files larger than available memory
/// - Real-time streaming applications
/// - Network sources implementing `Read + Seek`
///
/// # Example
///
/// ```no_run
/// use audio_samples_io::wav::StreamedWavFile;
/// use audio_samples_io::traits::AudioFileMetadata;
/// use audio_samples::{AudioSamples, nzu};
/// use std::fs::File;
/// use std::io::BufReader;
/// use std::num::NonZeroU32;
///
/// let file = BufReader::new(File::open("audio.wav")?);
/// let mut streamed = StreamedWavFile::new(file)?;
///
/// // Read 1024 frames at a time
/// let channels = NonZeroU32::new(streamed.num_channels() as u32).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("channels must be non-zero".to_string()))?;
/// let sample_rate = NonZeroU32::new(streamed.sample_rate()).ok_or_else(|| audio_samples_io::error::AudioIOError::UnsupportedFormat("sample_rate must be non-zero".to_string()))?;
/// let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate);
/// while streamed.remaining_frames() > 0 {
///     let frames_read = streamed.read_frames_into(&mut buffer, nzu!(1024))?;
///     // Process buffer...
/// }
/// # Ok::<(), audio_samples_io::error::AudioIOError>(())
/// ```
#[derive(Debug)]
pub struct StreamedWavFile<R> {
    /// The underlying reader
    reader: R,
    /// File path (if opened from path, otherwise synthetic)
    file_path: PathBuf,
    /// Discovered chunks (for metadata)
    chunks: Vec<ChunkDesc>,
    /// Cached format code
    format_code: FormatCode,
    /// Sample rate in Hz
    pub sample_rate: NonZeroU32,
    /// Number of channels
    pub channels: u16,
    /// Bits per sample
    pub bits_per_sample: u16,
    /// Bytes per sample
    pub bytes_per_sample: u16,
    /// Byte rate
    pub byte_rate: u32,
    /// Block align (bytes per frame)
    pub block_align: u16,
    /// Validated sample type
    pub sample_type: ValidatedSampleType,
    /// A-law or mu-law: one byte per sample on disk, decoded to 16-bit PCM.
    companding: Option<Companding>,
    /// ADPCM: blocks on disk, decoded to 16-bit PCM.
    adpcm: Option<Box<AdpcmStream>>,
    /// Total number of samples (all channels)
    pub total_samples: usize,
    /// Total number of frames
    pub total_frames: usize,
    /// Byte offset where audio data starts (absolute file position). Only
    /// meaningful when `R: Seek` — [`new`](Self::new) sets it accurately;
    /// [`new_forward_only`](Self::new_forward_only) has no way to know it
    /// (it never seeks) and leaves it `0`.
    data_offset: u64,
    /// Current frame position (0-indexed)
    current_frame: usize,
    /// Reusable byte buffer for reading
    byte_buffer: Vec<u8>,
    /// Interleaved samples of a multi-channel `read_frames_into`, kept between calls as a
    /// `Vec<T>` of the last sample type read, so that repeated reads do not allocate.
    scratch: Option<Box<dyn std::any::Any + Send + Sync>>,
    /// Audio bytes read from `reader` but not yet returned: what the header scan read past the
    /// header, or the bytes of a read that failed or ended inside a frame. Used before anything
    /// more is read.
    leftover: Vec<u8>,
}

/// How far a streamed ADPCM read has got: the decoder, and the frames decoded but not yet returned.
#[derive(Debug)]
struct AdpcmStream {
    decoder: AdpcmDecoder,
    /// Decoded interleaved samples. Those before `start` have been returned.
    decoded: Vec<i16>,
    start: usize,
    /// Frames to drop from the front of the next block decoded, because a seek landed inside it.
    skip: usize,
    /// The next block to read from the source.
    next_block: usize,
    /// The whole blocks in the `data` chunk. A block cut short at the end is not counted.
    total_blocks: usize,
}

impl AdpcmStream {
    fn new(decoder: AdpcmDecoder, total_blocks: usize) -> Box<Self> {
        Box::new(Self {
            decoder,
            decoded: Vec::new(),
            start: 0,
            skip: 0,
            next_block: 0,
            total_blocks,
        })
    }
}

/// The most frames [`StreamedWavFile::read_interleaved_into`] decodes from ADPCM blocks at a time.
/// It bounds the memory the decoded samples take, whatever the size of the read.
const ADPCM_FILL_FRAMES: usize = 8192;

/// Header fields shared by both [`StreamedWavFile::new`] (`Read + Seek`) and
/// [`StreamedWavFile::new_forward_only`] (`Read` only) — everything that
/// doesn't depend on whether the reader can seek.
struct WavHeaderParse {
    chunks: Vec<ChunkDesc>,
    format_code: FormatCode,
    sample_rate: NonZeroU32,
    channels: u16,
    bits_per_sample: u16,
    bytes_per_sample: u16,
    byte_rate: u32,
    block_align: u16,
    sample_type: ValidatedSampleType,
    companding: Option<Companding>,
    adpcm: Option<AdpcmDecoder>,
    /// Absolute byte offset (from stream start) where the `data` chunk's
    /// payload begins.
    data_offset: u64,
    /// The `data` chunk's declared size, straight from its header
    /// (`u32::MAX` means an unfinalised/streaming placeholder).
    declared_data_size: u64,
    /// Audio-payload bytes already buffered past the `data` chunk's 8-byte
    /// header while scanning for it — the header-scan loop below reads in
    /// 4096-byte increments and doesn't stop exactly at the chunk boundary.
    /// Both construction paths keep them as `leftover`, so they are not read again.
    overshoot: Vec<u8>,
}

/// Parse the RIFF/WAVE header and locate (but do not read) the `data` chunk.
/// Shared by both the `Read + Seek` and `Read`-only construction paths.
fn parse_wav_header<R: std::io::Read>(reader: &mut R) -> AudioIOResult<WavHeaderParse> {
    // Read enough bytes for RIFF header + reasonable chunk scanning
    // We'll read in chunks to handle headers of various sizes
    let mut header_buf = Vec::new();
    if !extend_header(reader, &mut header_buf, 12)? {
        return Err(AudioIOError::corrupted_data(
            "File too small to be a valid WAV file",
            format!("Read {} bytes", header_buf.len()),
            ErrorPosition::new(0).with_description("start of file"),
        ));
    }

    // Parse RIFF header
    let riff_bytes: [u8; 4] = header_buf.get(0..4).and_then(|s| s.try_into().ok()).ok_or_else(|| {
        AudioIOError::corrupted_data(
            "Cannot read RIFF header",
            format!("Read {} bytes", header_buf.len()),
            ErrorPosition::new(0).with_description("RIFF header at file start"),
        )
    })?;
    let riff = ChunkID::new(&riff_bytes);
    let is_rf64 = riff == RF64_CHUNK || riff == BW64_CHUNK;

    if riff != RIFF_CHUNK && !is_rf64 {
        return Err(AudioIOError::corrupted_data(
            "Data does not start with RIFF header",
            format!("Found: {riff:?}"),
            ErrorPosition::new(0).with_description("RIFF/RF64/BW64 header at file start"),
        ));
    }

    let riff_size_bytes: [u8; 4] = header_buf.get(4..8).and_then(|s| s.try_into().ok()).ok_or_else(|| {
        AudioIOError::corrupted_data(
            "Cannot read RIFF chunk size",
            format!("Read {} bytes", header_buf.len()),
            ErrorPosition::new(4).with_description("RIFF chunk size"),
        )
    })?;
    let riff_size = u32::from_le_bytes(riff_size_bytes);

    let wave_bytes: [u8; 4] = header_buf.get(8..12).and_then(|s| s.try_into().ok()).ok_or_else(|| {
        AudioIOError::corrupted_data(
            "Cannot read WAVE identifier",
            format!("Read {} bytes", header_buf.len()),
            ErrorPosition::new(8).with_description("WAVE identifier"),
        )
    })?;
    let wave = ChunkID::new(&wave_bytes);

    if wave != WAVE_CHUNK {
        return Err(AudioIOError::corrupted_data(
            "Data does not contain WAVE identifier",
            format!("Found: {wave:?}"),
            ErrorPosition::new(8).with_description("WAVE identifier"),
        ));
    }

    // Scan for chunks
    let mut chunks: Vec<ChunkDesc> = Vec::new();
    chunks.push(ChunkDesc {
        id: riff,
        offset: 0,
        logical_size: riff_size as usize,
        // Saturating: a streaming/unfinalised WAV stores 0xFFFFFFFF here,
        // which overflows a 32-bit usize (wasm) on `+ 8`.
        total_size: (riff_size as usize).saturating_add(8),
    });
    chunks.push(ChunkDesc {
        id: wave,
        offset: 8,
        logical_size: 4,
        total_size: 4,
    });

    let mut fmt_chunk_data: Option<Vec<u8>> = None;
    let mut data_chunk_desc: Option<ChunkDesc> = None;
    // RF64/BW64: true 64-bit sizes from the mandatory ds64 chunk.
    let mut ds64: Option<Ds64> = None;
    let mut offset = 12usize;

    // Parse chunks from buffer, reading more data if needed
    loop {
        // Ensure we have enough data for chunk header
        if !extend_header(reader, &mut header_buf, offset.saturating_add(8))? {
            break; // No more chunks
        }

        let id = ChunkID::new(header_buf[offset..offset + 4].try_into().map_err(|_| {
            AudioIOError::corrupted_data("Cannot read chunk ID", "Insufficient data", ErrorPosition::new(offset))
        })?);

        let declared_size_32 = u32::from_le_bytes(header_buf[offset + 4..offset + 8].try_into().map_err(|_| {
            AudioIOError::corrupted_data(
                "Cannot read chunk size",
                "Insufficient data",
                ErrorPosition::new(offset + 4),
            )
        })?);

        // In an RF64/BW64 file, a chunk declaring 0xFFFFFFFF stores its true
        // 64-bit size in the ds64 chunk (the data chunk always; others via table).
        let size = match &ds64 {
            Some(ds) => usize::try_from(ds.resolve(id, declared_size_32)).unwrap_or(usize::MAX),
            None => declared_size_32 as usize,
        };

        // Saturating: a 0xFFFFFFFF placeholder size overflows 32-bit usize.
        let padded = size.saturating_add(size & 1);
        let header_and_data_size = padded.saturating_add(8);

        chunks.push(ChunkDesc {
            id,
            offset,
            logical_size: size,
            total_size: header_and_data_size,
        });

        // Handle ds64 chunk (RF64/BW64) - need its content before any chunk
        // that declares the 0xFFFFFFFF size placeholder can be resolved
        if is_rf64 && id == DS64_CHUNK {
            let body_start = offset + 8;
            let body_end = body_start.saturating_add(size);

            if !extend_header(reader, &mut header_buf, body_end)? {
                return Err(AudioIOError::corrupted_data(
                    "Unexpected EOF reading ds64 chunk",
                    format!("Need {} bytes, have {}", body_end, header_buf.len()),
                    ErrorPosition::new(body_start),
                ));
            }

            ds64 = Some(Ds64::from_bytes(&header_buf[body_start..body_end])?);
        }

        // Handle fmt chunk - need to read its content
        if id == FMT_CHUNK {
            let fmt_start = offset + 8;
            let fmt_end = fmt_start.saturating_add(size);

            // Ensure we have the fmt data in buffer
            if !extend_header(reader, &mut header_buf, fmt_end)? {
                return Err(AudioIOError::corrupted_data(
                    "Unexpected EOF reading fmt chunk",
                    format!("Need {} bytes, have {}", fmt_end, header_buf.len()),
                    ErrorPosition::new(fmt_start),
                ));
            }

            fmt_chunk_data = Some(header_buf[fmt_start..fmt_end].to_vec());
        }

        // Handle data chunk - just record its location
        if id == DATA_CHUNK {
            data_chunk_desc = Some(ChunkDesc {
                id,
                offset,
                logical_size: size,
                total_size: header_and_data_size,
            });
            // Don't read data chunk content - that's the point of streaming!
            break;
        }

        offset = offset.saturating_add(header_and_data_size);
    }

    // Validate we found required chunks
    let fmt_bytes = fmt_chunk_data.ok_or_else(|| {
        AudioIOError::corrupted_data(
            "FMT chunk not found in WAV file",
            format!("Found chunks: {:?}", chunks.iter().map(|c| c.id).collect::<Vec<_>>()),
            ErrorPosition::new(12),
        )
    })?;

    let data_desc = data_chunk_desc.ok_or_else(|| {
        AudioIOError::corrupted_data(
            "DATA chunk not found in WAV file",
            format!("Found chunks: {:?}", chunks.iter().map(|c| c.id).collect::<Vec<_>>()),
            ErrorPosition::new(12),
        )
    })?;

    // Parse fmt chunk
    let fmt_chunk = FmtChunk::from_bytes_validated(&fmt_bytes).map_err(AudioIOError::WavError)?;
    let adpcm = if fmt_chunk.subformat_code().unwrap_or(fmt_chunk.format_code()).is_adpcm() {
        Some(AdpcmDecoder::new(&fmt_chunk)?)
    } else {
        None
    };
    let sample_type = fmt_chunk.actual_sample_type()?;
    let companding = fmt_chunk.companding();

    let (format_code, channels, sample_rate, byte_rate, block_align, bits_per_sample) = fmt_chunk.fmt_chunk();
    let sample_rate = NonZeroU32::new(sample_rate).ok_or_else(|| {
        AudioIOError::corrupted_data_simple("Invalid sample rate in FMT chunk", "Sample rate cannot be zero")
    })?;
    let bytes_per_sample = bits_per_sample / 8;

    let data_offset = (data_desc.offset as u64).saturating_add(8);
    let declared_data_size = data_desc.logical_size as u64;
    let data_body_start = data_desc.offset + 8;
    let overshoot = header_buf
        .get(data_body_start..)
        .map(<[u8]>::to_vec)
        .unwrap_or_default();

    Ok(WavHeaderParse {
        chunks,
        format_code,
        sample_rate,
        channels,
        bits_per_sample,
        bytes_per_sample,
        byte_rate,
        block_align,
        sample_type,
        companding,
        adpcm,
        data_offset,
        declared_data_size,
        overshoot,
    })
}

impl WavHeaderParse {
    /// Bytes one sample takes in the `data` chunk.
    fn disk_sample_bytes(&self) -> usize {
        if self.companding.is_some() {
            1
        } else {
            self.sample_type.bytes_per_sample().get()
        }
    }

    /// The total samples and frames in `data_size` bytes of samples (`None`: until the source
    /// ends), and the ADPCM stream state if the data is ADPCM.
    fn totals(&mut self, data_size: Option<u64>) -> (usize, usize, Option<Box<AdpcmStream>>) {
        let channels = self.channels as usize;
        let data_size = data_size.map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        match self.adpcm.take() {
            Some(decoder) => {
                let (blocks, frames) = match data_size {
                    Some(n) => (n / decoder.block_align(), decoder.decoded_frames(n)),
                    None => (usize::MAX, usize::MAX / channels),
                };
                (
                    frames.saturating_mul(channels),
                    frames,
                    Some(AdpcmStream::new(decoder, blocks)),
                )
            },
            None => {
                let samples = data_size.map_or(usize::MAX, |n| n / self.disk_sample_bytes());
                (samples, samples / channels, None)
            },
        }
    }
}

impl<R> StreamedWavFile<R>
where
    R: ReadSeek,
{
    /// Create a new streaming WAV reader from any `Read + Seek` source.
    ///
    /// Parses the WAV header to extract format information and locates the
    /// data chunk, but does not read any audio samples. See
    /// [`new_forward_only`](Self::new_forward_only) for sources that can't seek.
    ///
    /// # Arguments
    ///
    /// * `reader` - Any type implementing `Read + Seek` (e.g., `BufReader<File>`)
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The source is not a valid WAV file
    /// - Required chunks (fmt, data) are missing
    /// - The format is unsupported
    pub fn new(reader: R) -> AudioIOResult<Self> {
        Self::new_with_path(reader, PathBuf::from("<stream>"))
    }

    /// Create a new streaming WAV reader with an associated path.
    ///
    /// The path is used for error messages and metadata; the reader
    /// is the actual data source.
    pub fn new_with_path(mut reader: R, file_path: PathBuf) -> AudioIOResult<Self> {
        // The length comes first, while nothing is buffered, so that no read is repeated.
        let start = reader.stream_position()?;
        let stream_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(start))?;
        Self::new_with_len(reader, file_path, stream_len)
    }

    /// Create a streaming WAV reader over a source whose length is known, positioned at the start
    /// of the WAV data, so that the reader is never moved: the header comes from the first read, and
    /// the samples read past it with it are kept rather than read again.
    ///
    /// `stream_len` is the length of the source from its start; a buffered reader may already hold
    /// its first bytes.
    pub fn new_with_len(mut reader: R, file_path: PathBuf, stream_len: u64) -> AudioIOResult<Self> {
        let mut parsed = parse_wav_header(&mut reader)?;

        // A streaming/unfinalised WAV stores 0xFFFFFFFF as the data-chunk size
        // placeholder; the real size is whatever bytes remain in the stream.
        // Also clamp a declared size that overruns the available stream.
        let avail = stream_len.saturating_sub(parsed.data_offset);
        let data_size = if parsed.declared_data_size == u32::MAX as u64 || parsed.declared_data_size > avail {
            avail
        } else {
            parsed.declared_data_size
        };
        let (total_samples, total_frames, adpcm) = parsed.totals(Some(data_size));

        Ok(StreamedWavFile {
            reader,
            file_path,
            chunks: parsed.chunks,
            format_code: parsed.format_code,
            sample_rate: parsed.sample_rate,
            channels: parsed.channels,
            bits_per_sample: parsed.bits_per_sample,
            bytes_per_sample: parsed.bytes_per_sample,
            byte_rate: parsed.byte_rate,
            block_align: parsed.block_align,
            sample_type: parsed.sample_type,
            companding: parsed.companding,
            adpcm,
            total_samples,
            total_frames,
            data_offset: parsed.data_offset,
            current_frame: 0,
            byte_buffer: Vec::new(),
            scratch: None,
            // The header scan read past the start of the samples; those bytes are used first.
            leftover: parsed.overshoot,
        })
    }

    /// Seek to a specific frame position.
    ///
    /// # Arguments
    ///
    /// * `frame` - The frame index to seek to (0-indexed)
    ///
    /// # Errors
    ///
    /// Returns an error if the frame is beyond the end of the file or seek fails.
    pub fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()> {
        if frame > self.total_frames {
            return Err(AudioIOError::SeekError(format!(
                "Frame {} is beyond end of file (total frames: {})",
                frame, self.total_frames
            )));
        }

        // ADPCM: seek to the start of the block holding the frame, and drop the frames before it
        // once the block is decoded.
        let (byte_offset, adpcm_position) = match &self.adpcm {
            Some(adpcm) => {
                let frames_per_block = adpcm.decoder.frames_per_block();
                let block = frame / frames_per_block;
                let byte_offset = (block as u64).checked_mul(adpcm.decoder.block_align() as u64);
                (byte_offset, Some((block, frame % frames_per_block)))
            },
            None => ((frame as u64).checked_mul(u64::from(self.block_align)), None),
        };
        let position = byte_offset
            .and_then(|offset| self.data_offset.checked_add(offset))
            .ok_or_else(|| AudioIOError::SeekError(format!("Frame {frame} lies beyond any possible file size")))?;
        self.reader.seek(SeekFrom::Start(position))?;
        self.leftover.clear();
        if let (Some(adpcm), Some((block, skip))) = (self.adpcm.as_deref_mut(), adpcm_position) {
            adpcm.decoded.clear();
            adpcm.start = 0;
            adpcm.next_block = block;
            adpcm.skip = skip;
        }
        self.current_frame = frame;
        Ok(())
    }

    /// Reset to the beginning of the audio data.
    pub fn reset(&mut self) -> AudioIOResult<()> {
        self.seek_to_frame(0)
    }

    /// Create a frame iterator over this streamed file.
    ///
    /// Returns frames one at a time, reusing an internal buffer.
    ///
    /// # Panics
    ///
    /// Does not panic since the sample rate is guaranteed to be non-zero during parsing.
    pub fn frames<T>(&mut self) -> StreamedFrameIter<'_, R, T>
    where
        T: StandardSample + ConvertTo<T> + ConvertFrom<T> + 'static,
        f64: CastInto<T> + CastFrom<T> + ConvertTo<T> + ConvertFrom<T>,
    {
        let sample_rate = self.sample_rate;
        let frame_buffer = if self.channels == 1 {
            AudioSamples::zeros_mono(audio_samples::nzu!(1), sample_rate)
        } else {
            // safe: channels is guaranteed > 0
            AudioSamples::zeros_multi(
                unsafe { NonZeroU32::new_unchecked(self.channels as u32) },
                audio_samples::nzu!(1),
                sample_rate,
            )
        };
        StreamedFrameIter {
            source: self,
            frame_buffer,
        }
    }

    /// Create a windowed iterator over this streamed file.
    ///
    /// # Arguments
    ///
    /// * `window_size` - Number of frames per window
    /// * `hop_size` - Number of frames to advance between windows
    ///
    /// # Panics
    ///
    /// Does not panic since the sample rate is guaranteed to be non-zero during parsing.
    pub fn windows<T>(&mut self, window_size: NonZeroUsize, hop_size: NonZeroUsize) -> StreamedWindowIter<'_, R, T>
    where
        T: StandardSample + ConvertTo<T> + ConvertFrom<T> + 'static,
        f64: CastInto<T> + CastFrom<T> + ConvertTo<T> + ConvertFrom<T>,
    {
        let sample_rate = self.sample_rate;
        let window_buffer = if self.channels == 1 {
            AudioSamples::zeros_mono(window_size, sample_rate)
        } else {
            AudioSamples::zeros_multi(
                unsafe { NonZeroU32::new_unchecked(self.channels as u32) },
                window_size,
                sample_rate,
            )
        };
        StreamedWindowIter {
            source: self,
            window_buffer,
            window_size,
            hop_size,
            first_window: true,
        }
    }

    /// Create a sample iterator over this streamed file.
    ///
    /// Yields individual samples in interleaved channel order (L, R, L, R, … for stereo),
    /// converting from the file's native sample type to `T` on the fly. Reads from the
    /// source in chunks to amortise I/O cost.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use audio_samples_io::wav::StreamedWavFile;
    /// use std::{fs::File, io::BufReader};
    ///
    /// let mut reader = StreamedWavFile::new(BufReader::new(File::open("audio.wav")?))?;
    /// let peak: f32 = reader.samples::<f32>()
    ///     .flatten()
    ///     .map(f32::abs)
    ///     .fold(0.0_f32, f32::max);
    /// # Ok::<(), audio_samples_io::error::AudioIOError>(())
    /// ```
    pub fn samples<T>(&mut self) -> StreamedSampleIter<'_, R, T>
    where
        T: StandardSample + Copy + 'static,
    {
        // ADPCM samples are read through `read_interleaved_into`, which needs no byte buffer here.
        let byte_buf = if self.adpcm.is_some() {
            Vec::new()
        } else {
            vec![0u8; 512 * self.bytes_per_frame()]
        };
        StreamedSampleIter {
            source: self,
            byte_buf,
            sample_buf: Vec::new(),
            pos: 0,
        }
    }
}

impl<R: std::io::Read> StreamedWavFile<R> {
    /// Create a streaming WAV reader from any `Read` source that need not
    /// support `Seek` (a network transport, for instance).
    ///
    /// Unlike [`new`](Self::new), this can't seek to the end of the stream to
    /// clamp an oversized or placeholder (`0xFFFFFFFF`) declared `data`-chunk
    /// size — the declared size is trusted as-is, or treated as unbounded
    /// (`usize::MAX` total frames) for the placeholder value, relying on the
    /// underlying `Read` reaching real EOF to end the stream.
    /// [`seek_to_frame`](StreamedWavFile::seek_to_frame)/[`reset`](StreamedWavFile::reset)
    /// (and so the [`AudioStreamReader`]/[`AudioStreamRead`] trait impls) are
    /// unavailable — they require `R: Seek`.
    pub fn new_forward_only(reader: R) -> AudioIOResult<Self> {
        Self::new_forward_only_with_path(reader, PathBuf::from("<stream>"))
    }

    /// [`new_forward_only`](Self::new_forward_only) with an associated path
    /// for error messages and metadata.
    pub fn new_forward_only_with_path(mut reader: R, file_path: PathBuf) -> AudioIOResult<Self> {
        let mut parsed = parse_wav_header(&mut reader)?;

        let data_size = (parsed.declared_data_size != u32::MAX as u64).then_some(parsed.declared_data_size);
        let (total_samples, total_frames, adpcm) = parsed.totals(data_size);

        Ok(StreamedWavFile {
            reader,
            file_path,
            chunks: parsed.chunks,
            format_code: parsed.format_code,
            sample_rate: parsed.sample_rate,
            channels: parsed.channels,
            bits_per_sample: parsed.bits_per_sample,
            bytes_per_sample: parsed.bytes_per_sample,
            byte_rate: parsed.byte_rate,
            block_align: parsed.block_align,
            sample_type: parsed.sample_type,
            companding: parsed.companding,
            adpcm,
            total_samples,
            total_frames,
            data_offset: 0,
            current_frame: 0,
            byte_buffer: Vec::new(),
            scratch: None,
            leftover: parsed.overshoot,
        })
    }

    /// Get the current frame position.
    #[inline]
    pub const fn current_frame(&self) -> usize {
        self.current_frame
    }

    /// Get the number of remaining frames from current position.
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

    /// Get the bytes per frame (block_align). For ADPCM data this is the size of one block of
    /// frames.
    #[inline]
    pub const fn bytes_per_frame(&self) -> usize {
        self.block_align as usize
    }

    /// Get the number of channels.
    #[inline]
    pub const fn num_channels(&self) -> u16 {
        self.channels
    }

    /// Bytes one sample takes in the `data` chunk.
    fn disk_sample_bytes(&self) -> usize {
        if self.companding.is_some() {
            1
        } else {
            self.sample_type.bytes_per_sample().get()
        }
    }

    /// Decode ADPCM blocks until `frames` frames are waiting or the data ends. Returns the frames
    /// waiting, which can be more than `frames`.
    ///
    /// On an error, the frames decoded before it are still waiting, and the bytes of a block read
    /// in part are kept for the next read, so nothing is lost.
    fn fill_adpcm(&mut self, frames: usize) -> AudioIOResult<usize> {
        let channels = self.channels as usize;
        let Some(adpcm) = self.adpcm.as_deref_mut() else {
            return Ok(0);
        };
        loop {
            let waiting = (adpcm.decoded.len() - adpcm.start) / channels;
            if waiting >= frames || adpcm.next_block >= adpcm.total_blocks {
                return Ok(waiting);
            }
            let block_align = adpcm.decoder.block_align();
            let blocks = (frames - waiting + adpcm.skip)
                .div_ceil(adpcm.decoder.frames_per_block())
                .min(adpcm.total_blocks - adpcm.next_block);
            let bytes = blocks * block_align;
            if self.byte_buffer.len() < bytes {
                self.byte_buffer.resize(bytes, 0);
            }
            let read = read_whole_frames(
                &mut self.reader,
                &mut self.leftover,
                &mut self.byte_buffer[..bytes],
                block_align,
            )?;
            if read == 0 {
                return Ok(waiting);
            }
            // The samples already returned make way for the new ones.
            adpcm.decoded.drain(..adpcm.start);
            adpcm.start = 0;
            for block in self.byte_buffer[..read].chunks_exact(block_align) {
                adpcm.decoder.decode_block(block, &mut adpcm.decoded);
            }
            adpcm.next_block += read / block_align;
            let dropped = adpcm.skip.min(adpcm.decoded.len() / channels);
            adpcm.start = dropped * channels;
            adpcm.skip -= dropped;
        }
    }

    /// Write the `frames` frames just read into `out` as `T`, interleaved: from the byte buffer,
    /// or the ADPCM frames waiting, which are then used up. The position is not moved.
    fn decode_read<T>(&mut self, frames: usize, out: &mut [T])
    where
        T: StandardSample + 'static,
    {
        match self.adpcm.as_deref_mut() {
            Some(adpcm) => {
                let end = adpcm.start + frames * self.channels as usize;
                for (o, &s) in out.iter_mut().zip(&adpcm.decoded[adpcm.start..end]) {
                    *o = T::convert_from(s);
                }
                adpcm.start = end;
            },
            None => {
                let bytes = &self.byte_buffer[..frames * self.block_align as usize];
                decode_samples(self.sample_type, self.companding, bytes, out);
            },
        }
    }

    /// Fill `buf` with whole frames; see [`read_whole_frames`].
    fn read_bytes(&mut self, buf: &mut [u8]) -> AudioIOResult<usize> {
        let frame_bytes = self.bytes_per_frame();
        Ok(read_whole_frames(
            &mut self.reader,
            &mut self.leftover,
            buf,
            frame_bytes,
        )?)
    }

    /// The work buffer for interleaved samples of type `T`, `len` long, kept between reads.
    fn take_scratch<T: StandardSample + 'static>(&mut self, len: usize) -> Vec<T> {
        let mut scratch = self
            .scratch
            .take()
            .and_then(|b| b.downcast::<Vec<T>>().ok())
            .map_or_else(Vec::new, |b| *b);
        scratch.clear();
        scratch.resize(len, T::default());
        scratch
    }

    /// Read frames into a pre-allocated `AudioSamples` buffer.
    ///
    /// This is the primary zero-allocation read method. After initial buffer
    /// allocation, repeated calls reuse the same memory. The buffer must have the
    /// file's channel count and sample rate, and keeps its layout (see
    /// [`AudioStreamRead::read_frames_into`]).
    ///
    /// # Arguments
    ///
    /// * `buffer` - Pre-allocated `AudioSamples` to fill with frame data
    /// * `frame_count` - Maximum number of frames to read
    ///
    /// # Returns
    ///
    /// The actual number of frames read (may be less at end of file).
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer's channel count or sample rate differs from the
    /// file's (nothing is read), or if reading fails or the data is corrupted.
    pub fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        crate::traits::check_read_buffer(buffer, self.channels as usize, self.sample_rate.get())?;
        let frames_available = self.remaining_frames();
        let frames_to_read = frame_count.get().min(frames_available);

        if frames_to_read == 0 {
            return Ok(0);
        }

        let frames_read = if self.adpcm.is_some() {
            self.fill_adpcm(frames_to_read)?.min(frames_to_read)
        } else {
            let bytes_to_read = frames_to_read * self.bytes_per_frame();

            // Resize byte buffer if needed (only grows, never shrinks during iteration)
            if self.byte_buffer.len() < bytes_to_read {
                self.byte_buffer.resize(bytes_to_read, 0);
            }

            // Read bytes from source (leftover overshoot first, if any)
            let mut byte_buffer = std::mem::take(&mut self.byte_buffer);
            let bytes_read = self.read_bytes(&mut byte_buffer[..bytes_to_read]);
            self.byte_buffer = byte_buffer;
            bytes_read? / self.bytes_per_frame()
        };

        if frames_read == 0 {
            return Ok(0);
        }

        let channels = self.channels as usize;
        // Decode straight into the buffer's memory, set to `frames_read` frames.
        let frames = NonZeroUsize::new(frames_read)
            .ok_or_else(|| AudioIOError::corrupted_data_simple("Read failed", "no frames"))?;
        match crate::traits::planar_slice_for(buffer, frames) {
            Some(out) if channels == 1 => self.decode_read(frames_read, out),
            Some(out) => {
                let mut scratch = self.take_scratch::<T>(frames_read * channels);
                self.decode_read(frames_read, &mut scratch);
                let num_channels = NonZeroU32::new(channels as u32)
                    .ok_or_else(|| AudioIOError::corrupted_data_simple("Deinterleave failed", "zero channels"))?;
                let (Some(from), Some(to)) = (
                    non_empty_slice::NonEmptySlice::from_slice(&scratch),
                    non_empty_slice::NonEmptySlice::from_mut_slice(out),
                ) else {
                    return Err(AudioIOError::corrupted_data_simple("Deinterleave failed", "no samples"));
                };
                audio_samples::simd_conversions::deinterleave_multi(from, to, num_channels)
                    .map_err(|e| AudioIOError::corrupted_data_simple("Deinterleave failed", e.to_string()))?;
                self.scratch = Some(Box::new(scratch));
            },
            // Samples that cannot be written in place are replaced.
            None => {
                let mut scratch = self.take_scratch::<T>(frames_read * channels);
                self.decode_read(frames_read, &mut scratch);
                // safety: frames_read > 0 and channels > 0, so there is at least one sample.
                let converted = unsafe { NonEmptyVec::new_unchecked(scratch) };
                crate::traits::fill_interleaved(buffer, converted, channels)?;
            },
        }

        self.current_frame += frames_read;
        Ok(frames_read)
    }

    /// Read frames into `out`, interleaved (`channels * frames` values), without an
    /// intermediate buffer when `T` is the file's own sample type. Returns the frames read,
    /// which is less than asked at the end of the data.
    ///
    /// # Errors
    ///
    /// Returns an error if reading fails. The frames read before the failure are in `out`, and
    /// the position is after them.
    pub fn read_interleaved_into<T>(&mut self, out: &mut [T]) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        use std::any::TypeId;

        let channels = self.channels as usize;
        let frames_to_read = (out.len() / channels).min(self.remaining_frames());
        if frames_to_read == 0 {
            return Ok(0);
        }
        let target = &mut out[..frames_to_read * channels];

        if self.adpcm.is_some() {
            // Decoded a bounded number of frames at a time; an error keeps the frames before it.
            let mut done = 0;
            while done < frames_to_read {
                let want = (frames_to_read - done).min(ADPCM_FILL_FRAMES);
                let frames = self.fill_adpcm(want)?.min(want);
                if frames == 0 {
                    break;
                }
                self.decode_read(frames, &mut target[done * channels..(done + frames) * channels]);
                self.current_frame += frames;
                done += frames;
            }
            return Ok(done);
        }

        let native = cfg!(target_endian = "little")
            && self.companding.is_none()
            && match self.sample_type {
                ValidatedSampleType::U8 => TypeId::of::<T>() == TypeId::of::<u8>(),
                ValidatedSampleType::I16 => TypeId::of::<T>() == TypeId::of::<i16>(),
                ValidatedSampleType::I24 => false,
                ValidatedSampleType::I32 => TypeId::of::<T>() == TypeId::of::<i32>(),
                ValidatedSampleType::F32 => TypeId::of::<T>() == TypeId::of::<f32>(),
                ValidatedSampleType::F64 => TypeId::of::<T>() == TypeId::of::<f64>(),
            };

        let frame_bytes = channels * self.disk_sample_bytes();
        let mut source = FrameSource {
            leftover: &self.leftover,
            reader: &mut self.reader,
            frame_bytes,
            count: 0,
            partial: Vec::new(),
            error: None,
        };
        if native {
            // SAFETY: `T` is a plain numeric type here, and the file's little-endian bytes are
            // its representation on this platform.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(target.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(target))
            };
            read_full(&mut source, bytes)?;
        } else if let Some(companding) = self.companding {
            read_companded(&mut source, companding, target)?;
        } else {
            read_converted(&mut source, self.sample_type, target)?;
        }
        let FrameSource {
            frame_bytes,
            count,
            partial,
            error,
            ..
        } = source;
        let used = count.min(self.leftover.len());
        self.leftover.drain(..used);
        // The source ended or failed inside a frame: its bytes come first in the next read.
        self.leftover.extend(partial);

        let frames_read = count / frame_bytes;
        self.current_frame += frames_read;
        match error {
            Some(e) => Err(e.into()),
            None => Ok(frames_read),
        }
    }

    /// Convert raw bytes to samples of type T, writing into `out` (cleared first).
    fn convert_bytes_to_samples<T>(&self, bytes: &[u8], out: &mut Vec<T>)
    where
        T: StandardSample + 'static,
    {
        out.clear();
        if let Some(companding) = self.companding {
            out.extend(bytes.iter().map(|&b| T::convert_from(companding.decode(b))));
            return;
        }
        match self.sample_type {
            ValidatedSampleType::U8 => out.extend(bytes.iter().map(|&b| T::convert_from(b))),
            ValidatedSampleType::I16 => out.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| T::convert_from(i16::from_le_bytes(*c))),
            ),
            ValidatedSampleType::I24 => out.extend(
                bytes
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| T::convert_from(I24::from_le_bytes(*c))),
            ),
            ValidatedSampleType::I32 => out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| T::convert_from(i32::from_le_bytes(*c))),
            ),
            ValidatedSampleType::F32 => out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| T::convert_from(f32::from_le_bytes(*c))),
            ),
            ValidatedSampleType::F64 => out.extend(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| T::convert_from(f64::from_le_bytes(*c))),
            ),
        }
    }
}

// Implement AudioFileMetadata for StreamedWavFile
impl<R> AudioFileMetadata for StreamedWavFile<R>
where
    R: ReadSeek,
{
    fn open_metadata<P: AsRef<Path>>(_path: P) -> AudioIOResult<Self>
    where
        Self: Sized,
    {
        // This doesn't make sense for StreamedWavFile since we need a reader
        Err(AudioIOError::corrupted_data_simple(
            "StreamedWavFile requires a reader",
            "Use StreamedWavFile::new() instead",
        ))
    }

    fn base_info(&self) -> AudioIOResult<BaseAudioInfo> {
        let duration = Duration::from_secs_f64(self.total_frames as f64 / self.sample_rate.get() as f64);
        Ok(BaseAudioInfo::new(
            self.sample_rate,
            self.channels,
            self.bits_per_sample,
            self.bytes_per_sample,
            self.byte_rate,
            self.block_align,
            self.total_samples,
            duration,
            FileType::WAV,
            self.sample_type.into(),
        ))
    }

    fn specific_info(&self) -> impl AudioInfoMarker {
        WavFileInfo {
            available_chunks: self.chunks.iter().map(|c| c.id).collect(),
            encoding: self.format_code,
            fact_num_samples: None,
            info_metadata: None,
        }
    }

    fn file_type(&self) -> FileType {
        FileType::WAV
    }

    fn file_path(&self) -> &Path {
        &self.file_path
    }

    fn total_samples(&self) -> usize {
        self.total_samples
    }

    fn duration(&self) -> AudioIOResult<Duration> {
        Ok(Duration::from_secs_f64(
            self.total_frames as f64 / self.sample_rate.get() as f64,
        ))
    }

    fn sample_type(&self) -> ValidatedSampleType {
        self.sample_type
    }

    fn num_channels(&self) -> u16 {
        self.channels
    }
}

// Implement AudioStreamReader for StreamedWavFile (object-safe streaming trait)
impl<R> AudioStreamReader for StreamedWavFile<R>
where
    R: ReadSeek,
{
    #[inline]
    fn current_frame(&self) -> usize {
        self.current_frame
    }

    #[inline]
    fn remaining_frames(&self) -> usize {
        self.total_frames.saturating_sub(self.current_frame)
    }

    #[inline]
    fn total_frames(&self) -> usize {
        self.total_frames
    }

    #[inline]
    fn sample_rate(&self) -> u32 {
        self.sample_rate.get()
    }

    #[inline]
    fn bytes_per_frame(&self) -> usize {
        self.block_align as usize
    }

    #[inline]
    fn num_channels(&self) -> u16 {
        self.channels
    }

    fn seek_to_frame(&mut self, frame: usize) -> AudioIOResult<()> {
        StreamedWavFile::seek_to_frame(self, frame)
    }

    fn reset(&mut self) -> AudioIOResult<()> {
        StreamedWavFile::reset(self)
    }
}

// Implement AudioStreamRead for StreamedWavFile (generic streaming read trait)
impl<R> AudioStreamRead for StreamedWavFile<R>
where
    R: ReadSeek,
{
    fn read_frames_into<T>(
        &mut self,
        buffer: &mut AudioSamples<'_, T>,
        frame_count: NonZeroUsize,
    ) -> AudioIOResult<usize>
    where
        T: StandardSample + 'static,
    {
        StreamedWavFile::read_frames_into(self, buffer, frame_count)
    }
}

/// The audio bytes of a stream for [`StreamedWavFile::read_interleaved_into`]: those kept, then the
/// reader's. A failure ends the data and is kept in `error`, so what came before it is converted.
struct FrameSource<'a, R> {
    leftover: &'a [u8],
    reader: &'a mut R,
    frame_bytes: usize,
    /// Bytes returned.
    count: usize,
    /// The bytes returned of a frame that is not complete.
    partial: Vec<u8>,
    error: Option<std::io::Error>,
}

impl<R: std::io::Read> std::io::Read for FrameSource<'_, R> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.error.is_some() {
            return Ok(0);
        }
        let n = if self.leftover.is_empty() {
            match self.reader.read(buf) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => return Err(e),
                Err(e) => {
                    self.error = Some(e);
                    return Ok(0);
                },
            }
        } else {
            self.leftover.read(buf)?
        };
        self.count += n;
        let partial = self.count % self.frame_bytes;
        if n >= partial {
            self.partial.clear();
            self.partial.extend_from_slice(&buf[n - partial..n]);
        } else {
            self.partial.extend_from_slice(&buf[..n]);
        }
        Ok(n)
    }
}

/// Convert the samples of a WAV payload at `offset` into `out`, on several threads when large.
/// Returns the samples written.
#[cfg(all(any(unix, windows), target_endian = "little"))]
pub(crate) fn read_converted_parallel<T>(
    file: &std::fs::File,
    offset: u64,
    sample_type: ValidatedSampleType,
    out: &mut [T],
    channels: usize,
) -> std::io::Result<usize>
where
    T: StandardSample + 'static,
{
    let size = sample_type.bytes_per_sample().get();
    let permit = crate::fastio::ThreadsPermit::try_acquire();
    let threads = crate::fastio::threads_for_read(&permit, file, offset, out.len() * size);
    if threads <= 1 {
        let mut reader = crate::fastio::FileAt { file, offset };
        // Off the disk on ext4 and xfs, reads of a few megabytes keep the kernel's requests large,
        // which is faster than 64 KiB reads. On btrfs they are slower, so it keeps small blocks.
        if std::mem::size_of::<T>() >= size
            && crate::fastio::file_system(file).is_ext4_or_xfs()
            && crate::fastio::range_is_cold(file, offset, out.len() * size)
        {
            return read_in_place(&mut reader, sample_type, out, COLD_BLOCK_BYTES / size);
        }
        return read_converted(&mut reader, sample_type, out);
    }
    let total = out.len();
    // Whole frames per thread; a thread's part of a frame is never split across threads.
    let chunk = total.div_ceil(threads).next_multiple_of(channels.max(1));
    let base = out.as_mut_ptr() as usize;
    let written = std::sync::atomic::AtomicUsize::new(0);
    let ok = crate::fastio::run_on_threads(total.div_ceil(chunk), |index| {
        let start = index * chunk;
        let end = (start + chunk).min(total);
        // SAFETY: indices give disjoint ranges inside `out`, which outlives the threads.
        let part = unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(start), end - start) };
        let mut reader = crate::fastio::FileAt {
            file,
            offset: offset + (start * size) as u64,
        };
        match read_converted(&mut reader, sample_type, part) {
            Ok(n) => {
                written.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                n == end - start
            },
            Err(_) => false,
        }
    });
    if ok {
        Ok(total)
    } else {
        Ok(written.into_inner().min(total.saturating_sub(1)))
    }
}

/// Decode the little-endian samples in `bytes`, or A-law or mu-law codes when `companding` is set,
/// into `out`.
fn decode_samples<T>(sample_type: ValidatedSampleType, companding: Option<Companding>, bytes: &[u8], out: &mut [T])
where
    T: StandardSample + 'static,
{
    match companding {
        Some(companding) => {
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = T::convert_from(companding.decode(b));
            }
        },
        None => convert_bytes_into(sample_type, bytes, out),
    }
}

/// Fill `out` from A-law or mu-law bytes in `reader`, one byte per sample. Returns the samples written.
fn read_companded<R, T>(reader: &mut R, companding: Companding, out: &mut [T]) -> std::io::Result<usize>
where
    R: std::io::Read,
    T: StandardSample + 'static,
{
    let mut buf = [0u8; 8192];
    let mut written = 0;
    while written < out.len() {
        let want = buf.len().min(out.len() - written);
        let n = read_full(reader, &mut buf[..want])?;
        for (o, &b) in out[written..written + n].iter_mut().zip(&buf[..n]) {
            *o = T::convert_from(companding.decode(b));
        }
        written += n;
        if n < want {
            break;
        }
    }
    Ok(written)
}

/// Samples per block for [`read_in_place`] from the page cache, where a block stays in the cache
/// while it is converted.
const BLOCK_SAMPLES: usize = 16 * 1024;

/// Bytes per block for [`read_in_place`] from the disk on ext4 and xfs.
const COLD_BLOCK_BYTES: usize = 4 * 1024 * 1024;

/// Fill `out` from samples that take no more room in memory than in the file: each block is read into
/// the end of its own place and converted forward, through no buffer. Returns the samples written.
#[inline(never)]
fn read_in_place<R, T>(
    reader: &mut R,
    sample_type: ValidatedSampleType,
    out: &mut [T],
    block_samples: usize,
) -> std::io::Result<usize>
where
    R: std::io::Read,
    T: StandardSample + 'static,
{
    let size = sample_type.bytes_per_sample().get();
    let mut written = 0;
    while written < out.len() {
        let count = block_samples.max(1).min(out.len() - written);
        let place = &mut out[written..written + count];
        let room = std::mem::size_of_val(place);
        let bytes = place.as_mut_ptr().cast::<u8>();
        let want = count * size;
        // SAFETY: the last `want` of the block's `room` bytes belong to `place`.
        let tail = unsafe { std::slice::from_raw_parts_mut(bytes.add(room - want), want) };
        let got = read_full(reader, tail)?;
        let samples = got / size;
        // SAFETY: the bytes just read lie in `place`, and an output is at least as large as its
        // source and they end together or the source ends later, which is the overlap allowed.
        unsafe {
            convert_raw(
                sample_type,
                bytes.add(room - want).cast_const(),
                samples,
                place.as_mut_ptr(),
            )
        };
        written += samples;
        if got < want {
            break;
        }
    }
    Ok(written)
}

/// Fill `out` from little-endian samples of `sample_type` in `reader`, converting block by block
/// through a buffer on the stack. Returns the samples written.
pub(crate) fn read_converted<R, T>(
    reader: &mut R,
    sample_type: ValidatedSampleType,
    out: &mut [T],
) -> std::io::Result<usize>
where
    R: std::io::Read,
    T: StandardSample + 'static,
{
    const SMALL: usize = 8192;
    const LARGE: usize = 65536;

    fn go<R, T, const N: usize>(
        reader: &mut R,
        sample_type: ValidatedSampleType,
        out: &mut [T],
    ) -> std::io::Result<usize>
    where
        R: std::io::Read,
        T: StandardSample + 'static,
    {
        let size = sample_type.bytes_per_sample().get();
        let block = N / size * size;
        let mut buf = [0u8; N];
        let mut written = 0;
        while written < out.len() {
            let want = block.min((out.len() - written) * size);
            let n = read_full(reader, &mut buf[..want])?;
            let samples = n / size;
            convert_bytes_into(
                sample_type,
                &buf[..samples * size],
                &mut out[written..written + samples],
            );
            written += samples;
            if n < want {
                break;
            }
        }
        Ok(written)
    }

    let size = sample_type.bytes_per_sample().get();
    if std::mem::size_of::<T>() >= size {
        return read_in_place(reader, sample_type, out, BLOCK_SAMPLES);
    }

    if out.len() * size > SMALL {
        go::<R, T, LARGE>(reader, sample_type, out)
    } else {
        go::<R, T, SMALL>(reader, sample_type, out)
    }
}

/// Integer samples to floats, eight at a time, with the same values as `ConvertFrom`: a division
/// by the magnitude of the integer type's limit on that sign. Samples the vectors do not reach are
/// left for the caller, and the number converted is returned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,ssse3")]
unsafe fn int_to_float_avx2<T: 'static>(
    sample_type: ValidatedSampleType,
    bytes: *const u8,
    count: usize,
    out: *mut T,
) -> usize {
    use std::any::TypeId;
    use std::arch::x86_64::*;

    let id = TypeId::of::<T>();
    let to_f32 = id == TypeId::of::<f32>();
    let to_f64 = id == TypeId::of::<f64>();
    if !to_f32 && !to_f64 {
        return 0;
    }
    let (size, negative, positive) = match sample_type {
        ValidatedSampleType::I16 => (2usize, 32_768.0f64, 32_767.0f64),
        ValidatedSampleType::I24 => (3, 8_388_608.0, 8_388_607.0),
        ValidatedSampleType::I32 => (4, 2_147_483_648.0, 2_147_483_647.0),
        _ => return 0,
    };
    // Bytes one load of eight samples reads: the 24-bit load reads 4 past the samples it uses.
    let reach = if size == 3 { 28 } else { 8 * size };
    let byte_len = count * size;
    // In the top three bytes of each lane, so an arithmetic shift extends the sign.
    let spread = _mm256_setr_epi8(
        -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11,
    );
    let (neg32, pos32) = (_mm256_set1_ps(negative as f32), _mm256_set1_ps(positive as f32));
    let (neg64, pos64) = (_mm256_set1_pd(negative), _mm256_set1_pd(positive));
    let mut i = 0usize;
    while i + 8 <= count && i * size + reach <= byte_len {
        // SAFETY: the loop condition bounds the loads by `bytes` and the stores by `out`.
        unsafe {
            let p = bytes.add(i * size);
            let values = match size {
                2 => _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast())),
                3 => _mm256_srai_epi32::<8>(_mm256_shuffle_epi8(
                    _mm256_set_m128i(_mm_loadu_si128(p.add(12).cast()), _mm_loadu_si128(p.cast())),
                    spread,
                )),
                _ => _mm256_loadu_si256(p.cast()),
            };
            if to_f32 {
                let denominators = _mm256_blendv_ps(pos32, neg32, _mm256_castsi256_ps(values));
                let result = _mm256_div_ps(_mm256_cvtepi32_ps(values), denominators);
                _mm256_storeu_ps(out.add(i).cast(), result);
            } else {
                for (lane, part) in [_mm256_castsi256_si128(values), _mm256_extracti128_si256::<1>(values)]
                    .into_iter()
                    .enumerate()
                {
                    let signs = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(part));
                    let denominators = _mm256_blendv_pd(pos64, neg64, signs);
                    let result = _mm256_div_pd(_mm256_cvtepi32_pd(part), denominators);
                    _mm256_storeu_pd(out.add(i + lane * 4).cast(), result);
                }
            }
        }
        i += 8;
    }
    i
}

/// Spread packed three-byte samples to I24 values, four at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3,sse2")]
unsafe fn unpack_i24_ssse3(bytes: *const u8, samples: usize, out: *mut I24) -> usize {
    use std::arch::x86_64::*;
    // I24 holds its value in the low three bytes and a zero above them.
    let spread = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let mut i = 0;
    // A 16-byte load covers four samples plus four more bytes, so stop while those exist.
    while i + 4 <= samples && (i + 4) * 3 + 4 <= samples * 3 {
        // SAFETY: the loop condition bounds both the 16-byte load and the 16-byte store.
        unsafe {
            let v = _mm_loadu_si128(bytes.add(i * 3).cast());
            _mm_storeu_si128(out.add(i).cast(), _mm_shuffle_epi8(v, spread));
        }
        i += 4;
    }
    i
}

/// Convert little-endian samples of `sample_type` into `out`.
pub(crate) fn convert_bytes_into<T>(sample_type: ValidatedSampleType, bytes: &[u8], out: &mut [T])
where
    T: StandardSample + 'static,
{
    let count = out.len().min(bytes.len() / sample_type.bytes_per_sample().get());
    // SAFETY: both slices hold `count` samples, and being a shared and a unique borrow they are disjoint.
    unsafe { convert_raw(sample_type, bytes.as_ptr(), count, out.as_mut_ptr()) };
}

/// Convert `count` little-endian samples at `bytes` to `out`, in order.
///
/// # Safety
///
/// `bytes` holds `count` samples of `sample_type`; `out` has room for `count` values of `T`. The two
/// may overlap if no output reaches a source byte not yet converted, as when an output is at least as
/// large as its source and the last of each end together.
unsafe fn convert_raw<T>(sample_type: ValidatedSampleType, bytes: *const u8, count: usize, out: *mut T)
where
    T: StandardSample + 'static,
{
    let size = sample_type.bytes_per_sample().get();
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(sample_type, ValidatedSampleType::I24)
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<I24>()
            && std::mem::size_of::<I24>() == 4
            && is_x86_feature_detected!("ssse3")
        {
            // SAFETY: T is I24, checked above; the feature was detected; the caller's guarantee covers the rest.
            done = unsafe { unpack_i24_ssse3(bytes, count, out.cast::<I24>()) };
        } else if is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was just detected; the caller's guarantee covers the rest.
            done = unsafe { int_to_float_avx2(sample_type, bytes, count, out) };
        }
    }
    macro_rules! go {
        ($size:literal, |$c:ident| $value:expr) => {
            for i in done..count {
                // SAFETY: i < count, within the caller's bounds. The source bytes are copied out
                // before the output is written.
                unsafe {
                    let $c: [u8; $size] = bytes.add(i * size).cast::<[u8; $size]>().read_unaligned();
                    out.add(i).write(T::convert_from($value));
                }
            }
        };
    }
    match sample_type {
        ValidatedSampleType::U8 => go!(1, |c| c[0]),
        ValidatedSampleType::I16 => go!(2, |c| i16::from_le_bytes(c)),
        ValidatedSampleType::I24 => go!(3, |c| I24::from_le_bytes(c)),
        ValidatedSampleType::I32 => go!(4, |c| i32::from_le_bytes(c)),
        ValidatedSampleType::F32 => go!(4, |c| f32::from_le_bytes(c)),
        ValidatedSampleType::F64 => go!(8, |c| f64::from_le_bytes(c)),
    }
}

/// Iterator over individual frames from a streamed WAV file.
///
/// Each call to `next()` reads one frame from the source and returns
/// a reference to the internal buffer containing that frame's samples.
pub struct StreamedFrameIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
    source: &'a mut StreamedWavFile<R>,
    frame_buffer: AudioSamples<'static, T>,
}

impl<'a, R, T> Iterator for StreamedFrameIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
    type Item = AudioIOResult<AudioSamples<'static, T>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.source.remaining_frames() == 0 {
            return None;
        }

        match self.source.read_frames_into(&mut self.frame_buffer, nzu!(1)) {
            Ok(0) => None,
            Ok(_) => Some(Ok(self.frame_buffer.clone())),
            Err(e) => Some(Err(e)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.source.remaining_frames();
        (remaining, Some(remaining))
    }
}

impl<'a, R, T> ExactSizeIterator for StreamedFrameIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
}

/// Iterator over windows of frames from a streamed WAV file.
///
/// Supports overlapping windows via configurable hop size.
pub struct StreamedWindowIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
    source: &'a mut StreamedWavFile<R>,
    window_buffer: AudioSamples<'static, T>,
    window_size: NonZeroUsize,
    hop_size: NonZeroUsize,
    first_window: bool,
}

impl<'a, R, T> Iterator for StreamedWindowIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + 'static,
{
    type Item = AudioIOResult<AudioSamples<'static, T>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.source.remaining_frames() == 0 {
            return None;
        }

        // For overlapping windows after the first, we need to seek back
        if !self.first_window && self.hop_size < self.window_size {
            let overlap = self.window_size.get() - self.hop_size.get();
            let new_frame = self.source.current_frame.saturating_sub(overlap);
            if let Err(e) = self.source.seek_to_frame(new_frame) {
                return Some(Err(e));
            }
        }
        self.first_window = false;

        match self.source.read_frames_into(&mut self.window_buffer, self.window_size) {
            Ok(0) => None,
            Ok(_) => Some(Ok(self.window_buffer.clone())),
            Err(e) => {
                // The position is already this window's start.
                self.first_window = true;
                Some(Err(e))
            },
        }
    }
}

/// Iterator over individual samples from a streamed WAV file.
///
/// Samples are yielded in interleaved channel order. Internally reads from the
/// source in chunks to amortise I/O overhead. Use [`StreamedWavFile::samples`]
/// to construct this iterator.
pub struct StreamedSampleIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + Copy + 'static,
{
    source: &'a mut StreamedWavFile<R>,
    byte_buf: Vec<u8>,
    sample_buf: Vec<T>,
    pos: usize,
}

impl<'a, R, T> Iterator for StreamedSampleIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + Copy + 'static,
{
    type Item = AudioIOResult<T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos < self.sample_buf.len() {
            let s = self.sample_buf[self.pos];
            self.pos += 1;
            return Some(Ok(s));
        }

        if self.source.remaining_frames() == 0 {
            return None;
        }

        if self.source.adpcm.is_some() {
            self.sample_buf
                .resize(512 * self.source.channels as usize, T::default());
            let frames = match self.source.read_interleaved_into(&mut self.sample_buf) {
                Err(e) => return Some(Err(e)),
                Ok(0) => return None,
                Ok(n) => n,
            };
            self.sample_buf.truncate(frames * self.source.channels as usize);
            self.pos = 1;
            return Some(Ok(self.sample_buf[0]));
        }

        let bpf = self.source.bytes_per_frame();
        let frames_to_read = (self.byte_buf.len() / bpf).min(self.source.remaining_frames());
        let bytes_to_read = frames_to_read * bpf;

        let bytes_read = match self.source.read_bytes(&mut self.byte_buf[..bytes_to_read]) {
            Err(e) => return Some(Err(e)),
            Ok(0) => return None,
            Ok(n) => n,
        };
        let frames_read = bytes_read / bpf;

        self.source
            .convert_bytes_to_samples::<T>(&self.byte_buf[..bytes_read], &mut self.sample_buf);
        self.source.current_frame += frames_read;
        self.pos = 1;
        Some(Ok(self.sample_buf[0]))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let buffered = self.sample_buf.len() - self.pos;
        let from_file = self.source.remaining_frames() * self.source.channels as usize;
        (buffered + from_file, Some(buffered + from_file))
    }
}

impl<'a, R, T> ExactSizeIterator for StreamedSampleIter<'a, R, T>
where
    R: ReadSeek,
    T: StandardSample + Copy + 'static,
{
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::BufReader;

    use audio_samples::{nzu, sample_rate};

    use super::*;

    /// Every block size converts the same samples, including blocks larger than the input and
    /// a last block that is cut short.
    #[test]
    fn read_in_place_block_sizes_agree() {
        let samples: Vec<i16> = (0..100_003).map(|i| ((i * 7919) % 65_536 - 32_768) as i16).collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut expected = vec![0.0f32; samples.len()];
        read_converted(&mut bytes.as_slice(), ValidatedSampleType::I16, &mut expected).unwrap();
        for block in [1, 3, 16 * 1024, COLD_BLOCK_BYTES / 2, 1 << 30] {
            let mut out = vec![0.0f32; samples.len()];
            let n = read_in_place(&mut bytes.as_slice(), ValidatedSampleType::I16, &mut out, block).unwrap();
            assert_eq!(n, samples.len());
            assert!(out == expected, "block {block}");
        }
    }

    #[test]
    fn test_streamed_wav_file_open() {
        let file = BufReader::new(File::open("resources/test.wav").expect("Test file not found"));
        let streamed = StreamedWavFile::new(file);
        assert!(streamed.is_ok(), "Failed to open streamed WAV file");

        let streamed = streamed.expect("Failed to open streamed WAV file");
        assert!(streamed.total_frames() > 0);
        assert_eq!(streamed.current_frame(), 0);
    }

    #[test]
    fn test_streamed_wav_metadata() {
        let file = BufReader::new(File::open("resources/test.wav").expect("Test file not found"));
        let streamed = StreamedWavFile::new(file).expect("Failed to open");

        let base_info = streamed.base_info().expect("Failed to get base info");
        assert_eq!(base_info.sample_rate, sample_rate!(44100));
        assert_eq!(base_info.channels, 2);
    }

    #[test]
    fn test_streamed_read_frames() {
        let file = BufReader::new(File::open("resources/test.wav").expect("Test file not found"));
        let mut streamed = StreamedWavFile::new(file).expect("Failed to open");

        let channels = streamed.num_channels() as usize;
        let sample_rate = NonZeroU32::new(streamed.sample_rate()).expect("sample rate is non-zero");

        let mut buffer = if channels == 1 {
            AudioSamples::<f32>::zeros_mono(nzu!(1024), sample_rate)
        } else {
            // safety: channels is guaranteed > 0
            let channels = unsafe { NonZeroU32::new_unchecked(channels as u32) };
            AudioSamples::<f32>::zeros_multi(channels, nzu!(1024), sample_rate)
        };
        let frames_read = streamed.read_frames_into(&mut buffer, nzu!(1024)).expect("Read failed");

        assert!(frames_read > 0);
        assert_eq!(streamed.current_frame(), frames_read);
    }

    #[test]
    fn test_streamed_seek() {
        let file = BufReader::new(File::open("resources/test.wav").expect("Test file not found"));
        let mut streamed = StreamedWavFile::new(file).expect("Failed to open");

        let mid_frame = streamed.total_frames() / 2;
        streamed.seek_to_frame(mid_frame).expect("Seek failed");
        assert_eq!(streamed.current_frame(), mid_frame);

        streamed.reset().expect("Reset failed");
        assert_eq!(streamed.current_frame(), 0);
    }

    #[test]
    fn test_streamed_frame_iterator() {
        let file = BufReader::new(File::open("resources/test.wav").expect("Test file not found"));
        let mut streamed = StreamedWavFile::new(file).expect("Failed to open");

        let total = streamed.total_frames();
        let mut count = 0;

        for frame_result in streamed.frames::<f32>() {
            let _frame = frame_result.expect("Frame read failed");
            count += 1;
            if count >= 100 {
                break; // Don't iterate entire file in test
            }
        }

        assert_eq!(count, 100.min(total));
    }

    /// Reads of a whole buffer decode into the buffer's own memory, for every layout, and give
    /// the same samples as a whole-file read, including a short last read.
    #[test]
    fn read_frames_into_reuses_the_buffer() {
        let expected = crate::read::<_, f32>("resources/test.wav").expect("whole read");
        let expected = expected.to_interleaved_vec().into_vec();
        let file = File::open("resources/test.wav").expect("open");
        let channels = StreamedWavFile::new(BufReader::new(file)).expect("new").num_channels() as usize;
        assert_eq!(channels, 2);

        for chunk in [1usize, 100, 4096] {
            let mut s =
                StreamedWavFile::new(BufReader::new(File::open("resources/test.wav").expect("open"))).expect("new");
            let rate = NonZeroU32::new(s.sample_rate()).expect("rate");
            let n = NonZeroUsize::new(chunk).expect("chunk");
            let mut buf = AudioSamples::<f32>::zeros_multi(audio_samples::channels!(2), n, rate);
            let mut out = Vec::new();
            let mut same_memory = 0;
            loop {
                let before = buf.as_slice().map(<[f32]>::as_ptr);
                let frames = s.read_frames_into(&mut buf, n).expect("read");
                if frames == 0 {
                    break;
                }
                if frames == chunk {
                    assert_eq!(buf.as_slice().map(<[f32]>::as_ptr), before, "chunk {chunk}");
                    same_memory += 1;
                }
                out.extend(buf.to_interleaved_vec().into_vec());
            }
            assert!(same_memory > 0);
            assert!(out == expected, "chunk {chunk}");
        }

        // Mono files, into a mono buffer and into a one-channel `zeros_multi` buffer.
        let mono: Vec<i16> = (0..1000).map(|i| (i * 31 % 2000 - 1000) as i16).collect();
        let audio = AudioSamples::new_mono(ndarray::Array1::from_vec(mono.clone()), sample_rate!(8000)).expect("mono");
        let mut bytes = Vec::new();
        crate::write_with(&mut bytes, &audio, FileType::WAV).expect("write");
        for multi in [false, true] {
            let mut s = StreamedWavFile::new(std::io::Cursor::new(bytes.clone())).expect("new");
            let mut buf = if multi {
                AudioSamples::<i16>::zeros_multi(audio_samples::channels!(1), nzu!(300), sample_rate!(8000))
            } else {
                AudioSamples::<i16>::zeros_mono(nzu!(300), sample_rate!(8000))
            };
            let mut out = Vec::new();
            loop {
                let before = buf.as_slice().map(<[i16]>::as_ptr);
                let frames = s.read_frames_into(&mut buf, nzu!(300)).expect("read");
                if frames == 0 {
                    break;
                }
                if frames == 300 {
                    assert_eq!(buf.as_slice().map(<[i16]>::as_ptr), before);
                }
                assert_eq!(buf.is_mono(), !multi);
                out.extend(buf.to_interleaved_vec().into_vec());
            }
            assert_eq!(out, mono);
        }
    }

    /// Wraps any `Read` but deliberately does *not* implement `Seek` — proves
    /// at the type level that `new_forward_only`/`read_frames_into` genuinely
    /// don't require it.
    struct ReadOnly<R>(R);

    impl<R: std::io::Read> std::io::Read for ReadOnly<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }

    #[test]
    fn test_streamed_wav_works_over_read_only_source() {
        // 176 KB — comfortably larger than the 4096-byte initial header read,
        // so the header scan genuinely overshoots into the audio payload and
        // `new_forward_only` must carry that overshoot as `leftover` rather
        // than seeking back (which it can't).
        let bytes = std::fs::read("resources/test.wav").expect("read test.wav");
        let expected_total = {
            let f = BufReader::new(File::open("resources/test.wav").expect("open"));
            StreamedWavFile::new(f).expect("new").total_frames()
        };

        let mut s = StreamedWavFile::new_forward_only(ReadOnly(std::io::Cursor::new(bytes))).expect("new_forward_only");
        assert_eq!(s.total_frames(), expected_total);

        let sr = NonZeroU32::new(s.sample_rate()).unwrap();
        let mut buf = if s.num_channels() == 1 {
            AudioSamples::<f32>::zeros_mono(nzu!(1024), sr)
        } else {
            let ch = NonZeroU32::new(s.num_channels() as u32).unwrap();
            AudioSamples::<f32>::zeros_multi(ch, nzu!(1024), sr)
        };

        let mut frames_read = 0;
        loop {
            let n = s.read_frames_into(&mut buf, nzu!(1024)).expect("read");
            if n == 0 {
                break;
            }
            frames_read += n;
        }
        assert_eq!(
            frames_read, expected_total,
            "Read-only decode must reach the same total as a Read+Seek source"
        );
    }
}

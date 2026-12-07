//! FLAC frame encoding and decoding.
//!
//! A FLAC frame consists of:
//! - Frame header (sync code, parameters, CRC-8)
//! - One subframe per channel
//! - Padding to byte boundary
//! - Frame footer (CRC-16)

use crate::flac::ChannelAssignment;
use crate::flac::bitstream::{BitReader, BitWriter};
use crate::flac::constants::{
    BITS_PER_SAMPLE_TABLE, BLOCK_SIZE_TABLE, FRAME_SYNC_CODE, SAMPLE_RATE_TABLE, bits_per_sample_to_code,
    block_size_to_code, sample_rate_to_code,
};
use crate::flac::crc::{Crc8, Crc16};
use crate::flac::encoder::{EncoderConfig, FrameEncoder, StereoSearch};
use crate::flac::error::FlacError;
use crate::flac::subframe::{Subframe, decode_subframe, decode_subframe_into};

/// Decoded frame header.
#[derive(Debug, Clone, Copy)]
pub struct FrameHeader {
    /// Blocking strategy (false = fixed-blocksize, true = variable-blocksize)
    pub variable_blocksize: bool,
    /// Block size in samples
    pub block_size: u32,
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// Channel assignment
    pub channel_assignment: ChannelAssignment,
    /// Bits per sample (from STREAMINFO if 0)
    pub bits_per_sample: u8,
    /// Frame or sample number (depending on blocking strategy)
    pub frame_or_sample_number: u64,
}

/// A decoded FLAC frame.
#[derive(Debug)]
pub struct Frame {
    /// Frame header
    pub header: FrameHeader,
    /// Subframes (one per channel)
    pub subframes: Vec<Subframe>,
}

impl Frame {
    /// Consume the frame and return decoded samples per channel.
    ///
    /// For stereo decorrelation modes (left-side, right-side, mid-side),
    /// this undoes the decorrelation and returns independent channel data.
    ///
    /// Returns a Vec of channels, where each inner Vec contains the samples
    /// for that channel as i32 (FLAC's internal representation).
    pub fn into_channel_samples(self) -> Vec<Vec<i32>> {
        let block_size = self.subframes.first().map(|s| s.samples.len()).unwrap_or(0);

        match self.header.channel_assignment {
            ChannelAssignment::LeftSide => {
                // Left-side: subframe 0 = left, subframe 1 = left - right (side)
                // Restore: right = left - side
                let mut iter = self.subframes.into_iter();
                let left = iter.next().map(|s| s.samples).unwrap_or_default();
                let side = iter.next().map(|s| s.samples).unwrap_or_default();

                let right: Vec<i32> = left.iter().zip(side.iter()).map(|(&l, &s)| l.wrapping_sub(s)).collect();
                vec![left, right]
            },
            ChannelAssignment::RightSide => {
                // Right-side: subframe 0 = left - right (side), subframe 1 = right
                // Restore: left = side + right
                let mut iter = self.subframes.into_iter();
                let side = iter.next().map(|s| s.samples).unwrap_or_default();
                let right = iter.next().map(|s| s.samples).unwrap_or_default();

                let left: Vec<i32> = side
                    .iter()
                    .zip(right.iter())
                    .map(|(&s, &r)| s.wrapping_add(r))
                    .collect();
                vec![left, right]
            },
            ChannelAssignment::MidSide => {
                // Mid-side: subframe 0 = mid = (left + right) >> 1, subframe 1 = side = left - right
                // Restore: left = mid + (side + 1) >> 1, right = mid - (side >> 1)
                // More precisely: left = mid + (side >> 1) + (side & 1), right = left - side
                let mut iter = self.subframes.into_iter();
                let mid = iter.next().map(|s| s.samples).unwrap_or_default();
                let side = iter.next().map(|s| s.samples).unwrap_or_default();

                let mut left = Vec::with_capacity(block_size);
                let mut right = Vec::with_capacity(block_size);

                for (&m, &s) in mid.iter().zip(side.iter()) {
                    let l = m.wrapping_add(s >> 1).wrapping_add(s & 1);
                    let r = l.wrapping_sub(s);
                    left.push(l);
                    right.push(r);
                }

                vec![left, right]
            },
            ChannelAssignment::Independent(_) => {
                // Independent channels: return as-is
                self.subframes.into_iter().map(|sf| sf.samples).collect()
            },
        }
    }

    /// Get the number of samples per channel in this frame.
    pub fn block_size(&self) -> usize {
        self.subframes.first().map(|s| s.samples.len()).unwrap_or(0)
    }

    /// Get the number of channels in this frame.
    pub const fn num_channels(&self) -> usize {
        self.subframes.len()
    }
}

/// Decode a FLAC frame from the bitstream.
///
/// # Arguments
/// * `data` - Byte slice containing the frame
/// * `streaminfo_sample_rate` - Sample rate from STREAMINFO (fallback)
/// * `streaminfo_bits_per_sample` - Bits per sample from STREAMINFO (fallback)
/// * `streaminfo_channels` - Channel count from STREAMINFO (fallback)
///
/// # Returns
/// Tuple of (decoded frame, bytes consumed)
pub fn decode_frame(
    data: &[u8],
    streaminfo_sample_rate: u32,
    streaminfo_bits_per_sample: u8,
    _streaminfo_channels: u8,
) -> Result<(Frame, usize), FlacError> {
    if data.len() < 6 {
        return Err(FlacError::UnexpectedEof);
    }

    let mut reader = BitReader::new(data);

    // Sync code (14 bits) + reserved (1 bit) + blocking strategy (1 bit)
    let sync = reader.read_bits(14)? as u16;
    if sync != FRAME_SYNC_CODE {
        return Err(FlacError::invalid_frame_sync(sync));
    }

    let reserved = reader.read_bit()?;
    if reserved {
        return Err(FlacError::InvalidFrameSync { found: 0xFFFF });
    }

    let variable_blocksize = reader.read_bit()?;

    // Block size code (4 bits) + sample rate code (4 bits)
    let block_size_code = reader.read_bits(4)? as u8;
    let sample_rate_code = reader.read_bits(4)? as u8;

    // Channel assignment (4 bits) + sample size code (3 bits) + reserved (1 bit)
    let channel_code = reader.read_bits(4)? as u8;
    let sample_size_code = reader.read_bits(3)? as u8;
    let reserved2 = reader.read_bit()?;
    if reserved2 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    }

    // Parse channel assignment
    let channel_assignment =
        ChannelAssignment::from_code(channel_code).ok_or(FlacError::InvalidChannelAssignment(channel_code))?;

    // Parse sample size
    let bits_per_sample = if sample_size_code == 0 {
        streaminfo_bits_per_sample
    } else if sample_size_code == 0b011 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    } else {
        BITS_PER_SAMPLE_TABLE[sample_size_code as usize]
    };
    // The side channel of a stereo pair takes one bit more, so the subframe decoders can rely on
    // 1 to 33 bits.
    if !(1..=32).contains(&bits_per_sample) {
        return Err(FlacError::InvalidBitsPerSample { bits: bits_per_sample });
    }

    // Read frame/sample number (UTF-8 coded)
    let frame_or_sample_number = reader.read_utf8_coded()?;

    // Parse block size (may need extra bytes)
    let block_size = match block_size_code {
        0b0000 => return Err(FlacError::ReservedBlockSizeCode),
        0b0110 => reader.read_bits(8)? + 1,
        0b0111 => reader.read_bits(16)? + 1,
        _ => BLOCK_SIZE_TABLE[block_size_code as usize],
    };

    // Parse sample rate (may need extra bytes)
    let sample_rate = match sample_rate_code {
        0b0000 => streaminfo_sample_rate,
        0b1100 => reader.read_bits(8)? * 1000,
        0b1101 => reader.read_bits(16)?,
        0b1110 => reader.read_bits(16)? * 10,
        0b1111 => return Err(FlacError::ReservedSampleRateCode),
        _ => SAMPLE_RATE_TABLE[sample_rate_code as usize],
    };

    // Verify CRC-8 over all header bytes preceding this byte
    let crc8_header_len = reader.byte_position();
    let crc8_expected = reader.read_bits(8)? as u8;
    let crc8_computed = Crc8::compute(&data[..crc8_header_len]);
    if crc8_computed != crc8_expected {
        return Err(FlacError::FrameHeaderCrcMismatch {
            expected: crc8_expected,
            computed: crc8_computed,
        });
    }

    let header = FrameHeader {
        variable_blocksize,
        block_size,
        sample_rate,
        channel_assignment,
        bits_per_sample,
        frame_or_sample_number,
    };

    // Decode subframes
    let num_channels = channel_assignment.channels() as usize;
    let mut subframes = Vec::with_capacity(num_channels);

    for ch in 0..num_channels {
        // Adjust bits per sample for stereo decorrelation
        let subframe_bps = match (channel_assignment, ch) {
            (ChannelAssignment::MidSide, 1) | (ChannelAssignment::RightSide, 0) | (ChannelAssignment::LeftSide, 1) => {
                bits_per_sample + 1
            },
            _ => bits_per_sample,
        };

        let subframe = decode_subframe(&mut reader, block_size as usize, subframe_bps)?;
        subframes.push(subframe);
    }

    // Align to byte boundary (single frame-level padding before CRC-16)
    reader.align_to_byte();

    // Verify CRC-16 over all frame bytes preceding the footer
    let crc16_frame_len = reader.byte_position();
    let crc16_expected = reader.read_bits(16)? as u16;
    let bytes_consumed = reader.byte_position();
    let crc16_computed = Crc16::compute(&data[..crc16_frame_len]);
    if crc16_computed != crc16_expected {
        return Err(FlacError::FrameCrcMismatch {
            expected: crc16_expected,
            computed: crc16_computed,
        });
    }

    Ok((Frame { header, subframes }, bytes_consumed))
}

/// Decode a FLAC frame, writing samples directly into pre-allocated channel buffers.
///
/// Builds no `Frame` / `Subframe` structs and allocates no per-subframe
/// `Vec<i32>`. For independent channels, samples are decoded straight
/// into `out_channels[ch]`. For stereo decorrelation modes (left-side, right-side,
/// mid-side), two scratch buffers are used and the decorrelation is applied while
/// appending to `out_channels`.
///
/// Returns the number of bytes consumed from `data`.
pub(crate) fn decode_frame_into_channels(
    data: &[u8],
    streaminfo_sample_rate: u32,
    streaminfo_bits_per_sample: u8,
    _streaminfo_channels: u8,
    out_channels: &mut [Vec<i32>],
    scratch: &mut (Vec<i32>, Vec<i32>),
) -> Result<usize, FlacError> {
    if data.len() < 6 {
        return Err(FlacError::UnexpectedEof);
    }

    let mut reader = BitReader::new(data);

    let sync = reader.read_bits(14)? as u16;
    if sync != FRAME_SYNC_CODE {
        return Err(FlacError::invalid_frame_sync(sync));
    }
    let reserved = reader.read_bit()?;
    if reserved {
        return Err(FlacError::InvalidFrameSync { found: 0xFFFF });
    }
    let _variable_blocksize = reader.read_bit()?;

    let block_size_code = reader.read_bits(4)? as u8;
    let sample_rate_code = reader.read_bits(4)? as u8;
    let channel_code = reader.read_bits(4)? as u8;
    let sample_size_code = reader.read_bits(3)? as u8;
    let reserved2 = reader.read_bit()?;
    if reserved2 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    }

    let channel_assignment =
        ChannelAssignment::from_code(channel_code).ok_or(FlacError::InvalidChannelAssignment(channel_code))?;

    let bits_per_sample = if sample_size_code == 0 {
        streaminfo_bits_per_sample
    } else if sample_size_code == 0b011 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    } else {
        BITS_PER_SAMPLE_TABLE[sample_size_code as usize]
    };
    // The side channel of a stereo pair takes one bit more, so the subframe decoders can rely on
    // 1 to 33 bits.
    if !(1..=32).contains(&bits_per_sample) {
        return Err(FlacError::InvalidBitsPerSample { bits: bits_per_sample });
    }

    let _frame_or_sample_number = reader.read_utf8_coded()?;

    let block_size = match block_size_code {
        0b0000 => return Err(FlacError::ReservedBlockSizeCode),
        0b0110 => reader.read_bits(8)? + 1,
        0b0111 => reader.read_bits(16)? + 1,
        _ => BLOCK_SIZE_TABLE[block_size_code as usize],
    } as usize;

    let _sample_rate = match sample_rate_code {
        0b0000 => streaminfo_sample_rate,
        0b1100 => reader.read_bits(8)? * 1000,
        0b1101 => reader.read_bits(16)?,
        0b1110 => reader.read_bits(16)? * 10,
        0b1111 => return Err(FlacError::ReservedSampleRateCode),
        _ => SAMPLE_RATE_TABLE[sample_rate_code as usize],
    };

    let crc8_header_len = reader.byte_position();
    let crc8_expected = reader.read_bits(8)? as u8;
    let crc8_computed = Crc8::compute(&data[..crc8_header_len]);
    if crc8_computed != crc8_expected {
        return Err(FlacError::FrameHeaderCrcMismatch {
            expected: crc8_expected,
            computed: crc8_computed,
        });
    }

    let num_channels = channel_assignment.channels() as usize;
    // Every frame carries the stream's channels; the outputs are one per stream channel.
    if num_channels != out_channels.len() {
        return Err(FlacError::InvalidChannelCount {
            channels: channel_assignment.channels(),
        });
    }

    match channel_assignment {
        ChannelAssignment::Independent(_) => {
            // Decode directly into the output buffers — zero scratch needed.
            for ch in out_channels.iter_mut().take(num_channels) {
                decode_subframe_into(&mut reader, block_size, bits_per_sample, ch)?;
            }
        },
        ChannelAssignment::LeftSide => {
            // subframe 0 = left (normal bps), subframe 1 = side (bps+1)
            // right = left - side; transform side → right in-place, then bulk copy.
            scratch.0.clear();
            scratch.1.clear();
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch.0)?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch.1)?;
            for (s, &l) in scratch.1.iter_mut().zip(scratch.0.iter()) {
                *s = l.wrapping_sub(*s);
            }
            let (a, b) = out_channels.split_at_mut(1);
            a[0].extend_from_slice(&scratch.0);
            b[0].extend_from_slice(&scratch.1);
        },
        ChannelAssignment::RightSide => {
            // subframe 0 = side (bps+1), subframe 1 = right (normal bps)
            // left = side + right; transform side → left in-place, then bulk copy.
            scratch.0.clear();
            scratch.1.clear();
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch.0)?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch.1)?;
            for (s, &r) in scratch.0.iter_mut().zip(scratch.1.iter()) {
                *s = s.wrapping_add(r);
            }
            let (a, b) = out_channels.split_at_mut(1);
            a[0].extend_from_slice(&scratch.0);
            b[0].extend_from_slice(&scratch.1);
        },
        ChannelAssignment::MidSide => {
            // subframe 0 = mid (normal bps), subframe 1 = side (bps+1)
            // Decorrelate in-place on scratch (L1-hot), then bulk-copy (SIMD memcpy).
            scratch.0.clear();
            scratch.1.clear();
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch.0)?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch.1)?;
            for (m, s) in scratch.0.iter_mut().zip(scratch.1.iter_mut()) {
                let mid = (*m << 1) | (*s & 1);
                let side = *s;
                *m = mid.wrapping_add(side) >> 1;
                *s = mid.wrapping_sub(side) >> 1;
            }
            let (a, b) = out_channels.split_at_mut(1);
            a[0].extend_from_slice(&scratch.0);
            b[0].extend_from_slice(&scratch.1);
        },
    }

    reader.align_to_byte();
    let crc16_frame_len = reader.byte_position();
    let crc16_expected = reader.read_bits(16)? as u16;
    let bytes_consumed = reader.byte_position();
    let crc16_computed = Crc16::compute(&data[..crc16_frame_len]);
    if crc16_computed != crc16_expected {
        return Err(FlacError::FrameCrcMismatch {
            expected: crc16_expected,
            computed: crc16_computed,
        });
    }

    Ok(bytes_consumed)
}

/// Decode one FLAC frame into per-channel scratch buffers (overwrite mode).
///
/// Unlike `decode_frame_into_channels`, this function:
/// - Clears `scratch[ch]` before writing (no accumulation across frames)
/// - Uses `scratch[0]`/`scratch[1]` directly for stereo decorrelation
///
/// On return, `scratch[ch]` holds exactly `block_size` decoded i32 samples.
/// The caller converts scratch → typed output while it is L1/L2-hot.
pub(crate) fn decode_frame_into_scratch(
    data: &[u8],
    streaminfo_sample_rate: u32,
    streaminfo_bits_per_sample: u8,
    scratch: &mut [Vec<i32>],
) -> Result<usize, FlacError> {
    if data.len() < 6 {
        return Err(FlacError::UnexpectedEof);
    }

    let mut reader = BitReader::new(data);

    let sync = reader.read_bits(14)? as u16;
    if sync != FRAME_SYNC_CODE {
        return Err(FlacError::invalid_frame_sync(sync));
    }
    let reserved = reader.read_bit()?;
    if reserved {
        return Err(FlacError::InvalidFrameSync { found: 0xFFFF });
    }
    let _variable_blocksize = reader.read_bit()?;

    let block_size_code = reader.read_bits(4)? as u8;
    let sample_rate_code = reader.read_bits(4)? as u8;
    let channel_code = reader.read_bits(4)? as u8;
    let sample_size_code = reader.read_bits(3)? as u8;
    let reserved2 = reader.read_bit()?;
    if reserved2 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    }

    let channel_assignment =
        ChannelAssignment::from_code(channel_code).ok_or(FlacError::InvalidChannelAssignment(channel_code))?;

    let bits_per_sample = if sample_size_code == 0 {
        streaminfo_bits_per_sample
    } else if sample_size_code == 0b011 {
        return Err(FlacError::ReservedBitsPerSampleCode);
    } else {
        BITS_PER_SAMPLE_TABLE[sample_size_code as usize]
    };
    // The side channel of a stereo pair takes one bit more, so the subframe decoders can rely on
    // 1 to 33 bits.
    if !(1..=32).contains(&bits_per_sample) {
        return Err(FlacError::InvalidBitsPerSample { bits: bits_per_sample });
    }

    let _frame_or_sample_number = reader.read_utf8_coded()?;

    let block_size = match block_size_code {
        0b0000 => return Err(FlacError::ReservedBlockSizeCode),
        0b0110 => reader.read_bits(8)? + 1,
        0b0111 => reader.read_bits(16)? + 1,
        _ => BLOCK_SIZE_TABLE[block_size_code as usize],
    } as usize;

    let _sample_rate = match sample_rate_code {
        0b0000 => streaminfo_sample_rate,
        0b1100 => reader.read_bits(8)? * 1000,
        0b1101 => reader.read_bits(16)?,
        0b1110 => reader.read_bits(16)? * 10,
        0b1111 => return Err(FlacError::ReservedSampleRateCode),
        _ => SAMPLE_RATE_TABLE[sample_rate_code as usize],
    };

    let crc8_header_len = reader.byte_position();
    let crc8_expected = reader.read_bits(8)? as u8;
    let crc8_computed = Crc8::compute(&data[..crc8_header_len]);
    if crc8_computed != crc8_expected {
        return Err(FlacError::FrameHeaderCrcMismatch {
            expected: crc8_expected,
            computed: crc8_computed,
        });
    }

    let num_channels = channel_assignment.channels() as usize;
    // Every frame carries the stream's channels; scratch holds one buffer per stream channel.
    if num_channels != scratch.len() {
        return Err(FlacError::InvalidChannelCount {
            channels: channel_assignment.channels(),
        });
    }

    // Clear scratch for this frame (overwrite mode).
    for ch in scratch[..num_channels].iter_mut() {
        ch.clear();
    }

    match channel_assignment {
        ChannelAssignment::Independent(_) => {
            for ch in scratch.iter_mut().take(num_channels) {
                decode_subframe_into(&mut reader, block_size, bits_per_sample, ch)?;
            }
        },
        ChannelAssignment::LeftSide => {
            // scratch[0] = left, scratch[1] = side → decorrelate in-place to right
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch[0])?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch[1])?;
            let (left, rest) = scratch.split_at_mut(1);
            for (s, &l) in rest[0].iter_mut().zip(left[0].iter()) {
                *s = l.wrapping_sub(*s);
            }
        },
        ChannelAssignment::RightSide => {
            // scratch[0] = side → left, scratch[1] = right
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch[0])?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch[1])?;
            let (side, rest) = scratch.split_at_mut(1);
            for (s, &r) in side[0].iter_mut().zip(rest[0].iter()) {
                *s = s.wrapping_add(r);
            }
        },
        ChannelAssignment::MidSide => {
            decode_subframe_into(&mut reader, block_size, bits_per_sample, &mut scratch[0])?;
            decode_subframe_into(&mut reader, block_size, bits_per_sample + 1, &mut scratch[1])?;
            let (mid_slice, side_slice) = scratch.split_at_mut(1);
            for (m, s) in mid_slice[0].iter_mut().zip(side_slice[0].iter_mut()) {
                let mid = (*m << 1) | (*s & 1);
                let side = *s;
                *m = mid.wrapping_add(side) >> 1;
                *s = mid.wrapping_sub(side) >> 1;
            }
        },
    }

    reader.align_to_byte();
    let crc16_frame_len = reader.byte_position();
    let crc16_expected = reader.read_bits(16)? as u16;
    let bytes_consumed = reader.byte_position();
    let crc16_computed = Crc16::compute(&data[..crc16_frame_len]);
    if crc16_computed != crc16_expected {
        return Err(FlacError::FrameCrcMismatch {
            expected: crc16_expected,
            computed: crc16_computed,
        });
    }

    Ok(bytes_consumed)
}

/// Parse a frame header without decoding the frame, for seeking.
///
/// Returns the number of the frame's first sample and its block size, or `None`
/// when `data` does not start with a valid header (wrong sync, reserved codes, a
/// failed CRC-8, or a channel count or sample size other than the stream's).
/// `fixed_block_size` is the stream's block size, which turns a frame number into
/// a sample number in fixed-blocksize streams.
pub(crate) fn parse_frame_position(
    data: &[u8],
    fixed_block_size: u32,
    channels: usize,
    streaminfo_bits_per_sample: u8,
) -> Option<(u64, u32)> {
    let mut reader = BitReader::new(data);

    if reader.read_bits(14).ok()? as u16 != FRAME_SYNC_CODE || reader.read_bit().ok()? {
        return None;
    }
    let variable_blocksize = reader.read_bit().ok()?;
    let block_size_code = reader.read_bits(4).ok()? as u8;
    let sample_rate_code = reader.read_bits(4).ok()? as u8;
    let channel_code = reader.read_bits(4).ok()? as u8;
    let sample_size_code = reader.read_bits(3).ok()? as u8;
    if reader.read_bit().ok()? || sample_size_code == 0b011 {
        return None;
    }
    if ChannelAssignment::from_code(channel_code)?.channels() as usize != channels {
        return None;
    }
    if sample_size_code != 0 && BITS_PER_SAMPLE_TABLE[sample_size_code as usize] != streaminfo_bits_per_sample {
        return None;
    }
    let number = reader.read_utf8_coded().ok()?;
    let block_size = match block_size_code {
        0b0000 => return None,
        0b0110 => reader.read_bits(8).ok()? + 1,
        0b0111 => reader.read_bits(16).ok()? + 1,
        _ => BLOCK_SIZE_TABLE[block_size_code as usize],
    };
    match sample_rate_code {
        0b1100 => {
            reader.read_bits(8).ok()?;
        },
        0b1101 | 0b1110 => {
            reader.read_bits(16).ok()?;
        },
        0b1111 => return None,
        _ => {},
    }
    let header_len = reader.byte_position();
    let crc = reader.read_bits(8).ok()? as u8;
    if Crc8::compute(&data[..header_len]) != crc {
        return None;
    }
    let first_sample = if variable_blocksize {
        number
    } else {
        number * u64::from(fixed_block_size)
    };
    Some((first_sample, block_size))
}

/// Checks the arguments of the public encoding functions once, so the encoder can rely on them:
/// 1 to 8 channels of the same 1 to 65535 samples, 4 to 24 bits per sample with every sample in
/// range, an LPC order of at most 32 and, when LPC is tried, a coefficient precision of 1 to 15
/// bits. 32-bit samples
/// are refused: their residuals and stereo sums can need 33 bits, which this encoder does not
/// handle.
pub(crate) fn check_encode_args(
    channels: &[&[i32]],
    bits_per_sample: u8,
    max_lpc_order: usize,
    qlp_precision: u8,
) -> Result<(), FlacError> {
    let Some(first) = channels.first() else {
        return Err(FlacError::InvalidChannelCount { channels: 0 });
    };
    if channels.len() > 8 {
        return Err(FlacError::InvalidChannelCount {
            channels: u8::try_from(channels.len()).unwrap_or(u8::MAX),
        });
    }
    let block = first.len();
    if block == 0 || block > 65_535 || channels.iter().any(|c| c.len() != block) {
        return Err(FlacError::InvalidBlockSize {
            size: u32::try_from(block).unwrap_or(u32::MAX),
        });
    }
    if !(4..=24).contains(&bits_per_sample) {
        return Err(FlacError::InvalidBitsPerSample { bits: bits_per_sample });
    }
    if max_lpc_order > crate::flac::constants::MAX_LPC_ORDER {
        return Err(FlacError::InvalidLpcOrder {
            order: u8::try_from(max_lpc_order).unwrap_or(u8::MAX),
        });
    }
    if max_lpc_order > 0 && !(1..=15).contains(&qlp_precision) {
        return Err(FlacError::InvalidQlpPrecision {
            precision: qlp_precision,
        });
    }
    let (lo, hi) = (-(1i32 << (bits_per_sample - 1)), (1i32 << (bits_per_sample - 1)) - 1);
    for channel in channels {
        if let Some(&value) = channel.iter().find(|&&s| s < lo || s > hi) {
            return Err(FlacError::SampleOverflow {
                value: i64::from(value),
                bits: bits_per_sample,
            });
        }
    }
    Ok(())
}

/// Encode samples into a FLAC frame.
///
/// # Arguments
/// * `samples` - Interleaved samples
/// * `channels` - Number of channels
/// * `block_size` - Number of samples per channel
/// * `sample_rate` - Sample rate in Hz
/// * `bits_per_sample` - Bits per sample
/// * `frame_number` - Frame number (for fixed-blocksize)
/// * `max_lpc_order` - Maximum LPC order (0 = fixed only)
/// * `qlp_precision` - QLP coefficient precision
/// * `min_partition_order` - Minimum Rice partition order
/// * `max_partition_order` - Maximum Rice partition order
/// * `try_mid_side` - Whether to try mid-side stereo
/// * `exhaustive_rice` - Use exhaustive Rice parameter search
#[allow(clippy::too_many_arguments)]
pub fn encode_frame(
    samples: &[i32],
    channels: u8,
    block_size: u32,
    sample_rate: u32,
    bits_per_sample: u8,
    frame_number: u64,
    max_lpc_order: usize,
    qlp_precision: u8,
    min_partition_order: u8,
    max_partition_order: u8,
    try_mid_side: bool,
    exhaustive_rice: bool,
) -> Result<Vec<u8>, FlacError> {
    let num_channels = channels as usize;
    let samples_per_channel = block_size as usize;
    if num_channels == 0 || num_channels > 8 {
        return Err(FlacError::InvalidChannelCount { channels });
    }
    if samples.len() != num_channels * samples_per_channel {
        return Err(FlacError::InvalidBlockSize { size: block_size });
    }

    // Deinterleave samples
    let mut ch_vecs: Vec<Vec<i32>> = vec![Vec::with_capacity(samples_per_channel); num_channels];
    for (i, &sample) in samples.iter().enumerate() {
        ch_vecs[i % num_channels].push(sample);
    }

    let ch_slices: Vec<&[i32]> = ch_vecs.iter().map(|v| v.as_slice()).collect();
    encode_frame_from_channels(
        &ch_slices,
        bits_per_sample,
        sample_rate,
        frame_number,
        max_lpc_order,
        qlp_precision,
        min_partition_order,
        max_partition_order,
        try_mid_side,
        exhaustive_rice,
    )
}

/// Encode frame header.
pub(crate) fn encode_frame_header(
    writer: &mut BitWriter,
    block_size: u32,
    sample_rate: u32,
    channel_assignment: ChannelAssignment,
    bits_per_sample: u8,
    frame_number: u64,
) -> Result<(), FlacError> {
    // Sync code (14 bits)
    writer.write_bits(FRAME_SYNC_CODE as u32, 14);

    // Reserved (1 bit) = 0
    writer.write_bit(false);

    // Blocking strategy (1 bit): fixed-blocksize
    writer.write_bit(false);

    // Block size code
    let (bs_code, bs_extra) = block_size_to_code(block_size);
    writer.write_bits(bs_code as u32, 4);

    // Sample rate code
    let (sr_code, sr_extra) = sample_rate_to_code(sample_rate);
    writer.write_bits(sr_code as u32, 4);

    // Channel assignment
    writer.write_bits(channel_assignment.code() as u32, 4);

    // Sample size
    let bps_code = bits_per_sample_to_code(bits_per_sample).unwrap_or(0);
    writer.write_bits(bps_code as u32, 3);

    // Reserved (1 bit) = 0
    writer.write_bit(false);

    // Frame number (UTF-8 coded)
    writer.write_utf8_coded(frame_number);

    // Extra block size bytes
    match bs_extra {
        1 => writer.write_bits(block_size - 1, 8),
        2 => writer.write_bits(block_size - 1, 16),
        _ => {},
    }

    // Extra sample rate bytes
    match sr_extra {
        1 => writer.write_bits(sample_rate / 1000, 8),
        2 => writer.write_bits(sample_rate, 16),
        3 => writer.write_bits(sample_rate / 10, 16),
        _ => {},
    }

    Ok(())
}

/// Encode samples into a FLAC frame from already-deinterleaved channel slices.
///
/// Builds its buffers for this one frame. To encode many frames, use a `StreamedFlacWriter` or
/// [`write_flac`](crate::flac::write_flac), which keep them between frames.
#[allow(clippy::too_many_arguments)]
pub fn encode_frame_from_channels(
    channel_samples: &[&[i32]],
    bits_per_sample: u8,
    sample_rate: u32,
    frame_number: u64,
    max_lpc_order: usize,
    qlp_precision: u8,
    min_partition_order: u8,
    max_partition_order: u8,
    try_mid_side: bool,
    exhaustive_rice: bool,
) -> Result<Vec<u8>, FlacError> {
    check_encode_args(channel_samples, bits_per_sample, max_lpc_order, qlp_precision)?;
    if frame_number >= 1 << 36 {
        return Err(FlacError::FrameNumberOverflow);
    }
    let Some(first) = channel_samples.first() else {
        return Err(FlacError::InvalidChannelCount { channels: 0 });
    };
    let config = EncoderConfig {
        max_lpc_order,
        qlp_precision,
        min_partition_order,
        max_partition_order,
        stereo: if try_mid_side {
            StereoSearch::Estimate
        } else {
            StereoSearch::Independent
        },
        wide_rice: exhaustive_rice,
        window_parts: 1,
        window_trials: 0,
    };
    let mut encoder = FrameEncoder::new(config, channel_samples.len(), first.len());
    encoder
        .encode(channel_samples, bits_per_sample, sample_rate, frame_number)
        .map(<[u8]>::to_vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channel_assignment_code_roundtrip() {
        let assignments = [
            ChannelAssignment::Independent(1),
            ChannelAssignment::Independent(2),
            ChannelAssignment::Independent(8),
            ChannelAssignment::LeftSide,
            ChannelAssignment::RightSide,
            ChannelAssignment::MidSide,
        ];

        for assignment in assignments {
            let code = assignment.code();
            let parsed = ChannelAssignment::from_code(code);
            assert!(parsed.is_some(), "Failed to parse code for {:?}", assignment);
            assert_eq!(parsed.unwrap().channels(), assignment.channels());
        }
    }

    #[test]
    fn test_stereo_decorrelation_roundtrip() {
        // Create test stereo data
        let left: Vec<i32> = (0..100).map(|i| i * 100).collect();
        let right: Vec<i32> = (0..100).map(|i| i * 50 + 25).collect();

        // Interleave
        let mut interleaved = Vec::with_capacity(200);
        for i in 0..100 {
            interleaved.push(left[i]);
            interleaved.push(right[i]);
        }

        // Create a frame with independent channels
        let frame = Frame {
            header: FrameHeader {
                variable_blocksize: false,
                block_size: 100,
                sample_rate: 44100,
                channel_assignment: ChannelAssignment::Independent(2),
                bits_per_sample: 16,
                frame_or_sample_number: 0,
            },
            subframes: vec![
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: left.clone(),
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: right.clone(),
                },
            ],
        };

        let decoded = frame.into_channel_samples();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0], left);
        assert_eq!(decoded[1], right);
    }

    #[test]
    fn test_mid_side_decorrelation() {
        let left = vec![100i32, 200, 300];
        let right = vec![50i32, 150, 250];

        // Compute mid and side
        let mid: Vec<i32> = left.iter().zip(&right).map(|(&l, &r)| (l + r) >> 1).collect();
        let side: Vec<i32> = left.iter().zip(&right).map(|(&l, &r)| l - r).collect();

        let frame = Frame {
            header: FrameHeader {
                variable_blocksize: false,
                block_size: 3,
                sample_rate: 44100,
                channel_assignment: ChannelAssignment::MidSide,
                bits_per_sample: 16,
                frame_or_sample_number: 0,
            },
            subframes: vec![
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: mid,
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: side,
                },
            ],
        };

        let decoded = frame.into_channel_samples();

        // Should recover the input left/right channels
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0], left);
        assert_eq!(decoded[1], right);
    }

    // =========================================================================
    // encode_frame / decode_frame roundtrip tests
    // =========================================================================

    /// Encode a mono frame then decode it; verify sample count and block_size.
    #[test]
    fn test_encode_decode_frame_mono_constant() {
        // Use silence (all zeros) — will encode as CONSTANT subframe, which is lossless.
        let block_size = 512u32;
        let samples: Vec<i32> = vec![0i32; block_size as usize];

        let frame_bytes = encode_frame(
            &samples, 1, // mono
            block_size, 44100, 16, 0,  // frame number
            0,  // max_lpc_order = 0 → fixed only
            12, // qlp_precision
            0, 3,     // rice partition order range
            false, // no mid-side
            false, // no exhaustive rice
        )
        .expect("encode_frame should succeed");

        assert!(!frame_bytes.is_empty(), "encoded frame must not be empty");

        let (frame, bytes_consumed) = decode_frame(&frame_bytes, 44100, 16, 1).expect("decode_frame should succeed");

        assert_eq!(bytes_consumed, frame_bytes.len(), "all bytes consumed");
        assert_eq!(frame.block_size(), block_size as usize, "block size");
        assert_eq!(frame.num_channels(), 1, "channels");

        let channels = frame.into_channel_samples();
        assert_eq!(channels.len(), 1);
        assert_eq!(channels[0].len(), block_size as usize);
        assert!(channels[0].iter().all(|&s| s == 0), "silence should decode to zeros");
    }

    /// Encode constant non-zero audio mono.
    #[test]
    fn test_encode_decode_frame_mono_dc() {
        let block_size = 1024u32;
        let dc_value = 1000i32;
        let samples: Vec<i32> = vec![dc_value; block_size as usize];

        let frame_bytes =
            encode_frame(&samples, 1, block_size, 44100, 16, 0, 0, 12, 0, 3, false, false).expect("encode");

        let (frame, _) = decode_frame(&frame_bytes, 44100, 16, 1).expect("decode");
        let channels = frame.into_channel_samples();
        assert_eq!(channels[0].len(), block_size as usize);
        // DC audio should be lossless via CONSTANT subframe
        assert!(
            channels[0].iter().all(|&s| s == dc_value),
            "DC signal should decode exactly"
        );
    }

    /// Encode a mono frame of block_size 4096.
    #[test]
    fn test_encode_decode_frame_large_block() {
        let block_size = 4096u32;
        let samples: Vec<i32> = vec![0i32; block_size as usize];

        let frame_bytes =
            encode_frame(&samples, 1, block_size, 48000, 16, 5, 0, 12, 0, 4, false, false).expect("encode large block");

        let (frame, consumed) = decode_frame(&frame_bytes, 48000, 16, 1).expect("decode large block");
        assert_eq!(consumed, frame_bytes.len());
        assert_eq!(frame.block_size(), block_size as usize);
    }

    /// Frame number is encoded correctly (UTF-8 coded in header).
    #[test]
    fn test_encode_decode_frame_number() {
        let block_size = 1024u32;
        let samples: Vec<i32> = vec![0i32; block_size as usize];

        for frame_number in [0u64, 1, 127, 128, 0x3FFF, 0x1FFFFF] {
            let frame_bytes = encode_frame(
                &samples,
                1,
                block_size,
                44100,
                16,
                frame_number,
                0,
                12,
                0,
                3,
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("encode frame {frame_number}: {e}"));

            let (frame, _) =
                decode_frame(&frame_bytes, 44100, 16, 1).unwrap_or_else(|e| panic!("decode frame {frame_number}: {e}"));
            assert_eq!(
                frame.header.frame_or_sample_number, frame_number,
                "frame number should match"
            );
        }
    }

    /// Different sample rates survive the encode→decode header.
    #[test]
    fn test_encode_decode_various_sample_rates() {
        let block_size = 512u32;
        let samples: Vec<i32> = vec![0i32; block_size as usize];

        for sr in [44100u32, 48000, 96000] {
            let frame_bytes = encode_frame(&samples, 1, block_size, sr, 16, 0, 0, 12, 0, 3, false, false)
                .unwrap_or_else(|e| panic!("encode sr={sr}: {e}"));

            let (frame, _) = decode_frame(&frame_bytes, sr, 16, 1).unwrap_or_else(|e| panic!("decode sr={sr}: {e}"));

            // Sample rate is encoded in the frame header; verify it survives
            assert_eq!(frame.header.sample_rate, sr, "sample rate should be preserved");
        }
    }

    /// Left-side stereo decorrelation: encode stereo with left-side mode,
    /// decode and verify the two channels come back as independent.
    #[test]
    fn test_left_side_decorrelation_roundtrip() {
        // Simple ascending samples for predictable encoding
        let left: Vec<i32> = (0..100).map(|i| i * 10).collect();
        let right: Vec<i32> = (0..100).map(|i| i * 10 + 5).collect();

        // Manually compute left-side encoded form
        let side: Vec<i32> = left.iter().zip(&right).map(|(&l, &r)| l - r).collect();

        let frame = Frame {
            header: FrameHeader {
                variable_blocksize: false,
                block_size: 100,
                sample_rate: 44100,
                channel_assignment: ChannelAssignment::LeftSide,
                bits_per_sample: 16,
                frame_or_sample_number: 0,
            },
            subframes: vec![
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: left.clone(),
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: side,
                },
            ],
        };

        let decoded = frame.into_channel_samples();
        assert_eq!(decoded[0], left, "left channel should match");
        assert_eq!(decoded[1], right, "right channel should be restored");
    }

    /// Right-side stereo decorrelation roundtrip.
    #[test]
    fn test_right_side_decorrelation_roundtrip() {
        let left: Vec<i32> = (0..50).map(|i| i * 20).collect();
        let right: Vec<i32> = (0..50).map(|i| i * 20 + 10).collect();
        let side: Vec<i32> = left.iter().zip(&right).map(|(&l, &r)| l - r).collect();

        let frame = Frame {
            header: FrameHeader {
                variable_blocksize: false,
                block_size: 50,
                sample_rate: 44100,
                channel_assignment: ChannelAssignment::RightSide,
                bits_per_sample: 16,
                frame_or_sample_number: 0,
            },
            subframes: vec![
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: side,
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Verbatim,
                    wasted_bits: 0,
                    samples: right.clone(),
                },
            ],
        };

        let decoded = frame.into_channel_samples();
        assert_eq!(decoded[0], left, "left channel");
        assert_eq!(decoded[1], right, "right channel");
    }

    /// Frame block_size() and num_channels() accessors.
    #[test]
    fn test_frame_accessors() {
        let frame = Frame {
            header: FrameHeader {
                variable_blocksize: false,
                block_size: 256,
                sample_rate: 44100,
                channel_assignment: ChannelAssignment::Independent(3),
                bits_per_sample: 16,
                frame_or_sample_number: 42,
            },
            subframes: vec![
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Constant,
                    wasted_bits: 0,
                    samples: vec![0i32; 256],
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Constant,
                    wasted_bits: 0,
                    samples: vec![0i32; 256],
                },
                Subframe {
                    subframe_type: crate::flac::subframe::SubframeType::Constant,
                    wasted_bits: 0,
                    samples: vec![0i32; 256],
                },
            ],
        };
        assert_eq!(frame.block_size(), 256);
        assert_eq!(frame.num_channels(), 3);
    }
}

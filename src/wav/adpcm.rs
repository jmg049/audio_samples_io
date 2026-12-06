//! ADPCM decode to 16-bit linear PCM.
//!
//! Supports the two ADPCM variants commonly found in `.wav` files:
//! * **Microsoft ADPCM** (`WAVE_FORMAT_ADPCM`, `0x0002`) — classic Windows/game-era audio.
//! * **IMA / DVI ADPCM** (`WAVE_FORMAT_DVI_ADPCM`, `0x0011`).
//!
//! Both are block-based: the `data` chunk is a sequence of fixed-size blocks (`nBlockAlign`
//! bytes), each carrying a small predictor state header followed by 4-bit nibbles. Decoding
//! expands every nibble to a signed 16-bit linear sample.
//!
//! Only whole blocks are decoded; a ragged trailing partial block is dropped, matching the
//! way the rest of the reader tolerates truncated/streaming files.

use crate::{
    error::{AudioIOError, AudioIOResult},
    wav::fmt::FmtChunk,
};

/// Microsoft ADPCM delta adaptation table (indexed by nibble).
const MS_ADAPT: [i32; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

/// The largest Microsoft ADPCM delta. Beyond it the next delta, up to 768 times larger, would not
/// fit in an `i32`. A delta this large only comes from damaged data.
const MS_MAX_DELTA: i32 = i32::MAX / 768;

/// IMA ADPCM step-index adjustment table (indexed by nibble).
const IMA_INDEX: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// IMA ADPCM quantiser step-size table (89 entries).
const IMA_STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107,
    118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894,
    6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

#[inline]
fn clamp_i16(v: i32) -> i16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

/// Read `wSamplesPerBlock` from the fmt extension (bytes 18..20). Returns `None` if absent.
fn samples_per_block(fmt: &FmtChunk<'_>) -> Option<usize> {
    let b = fmt.as_bytes();
    if b.len() >= 20 {
        Some(u16::from_le_bytes([b[18], b[19]]) as usize)
    } else {
        None
    }
}

/// Number of interleaved 16-bit samples that [`decode`] will produce for `data_len` data bytes.
///
/// Counts whole blocks only (a ragged trailing block is dropped), so this matches the length of
/// the vector returned by [`decode`] exactly.
pub fn decoded_sample_count(fmt: &FmtChunk<'_>, data_len: usize) -> usize {
    AdpcmDecoder::new(fmt).map_or(0, |d| d.decoded_frames(data_len).saturating_mul(d.channels))
}

/// Decode an ADPCM `data` chunk to interleaved 16-bit linear PCM.
///
/// Dispatches on the fmt chunk's format code; returns an error for non-ADPCM formats or
/// malformed headers (missing `wSamplesPerBlock`, zero block size, etc.).
pub fn decode(fmt: &FmtChunk<'_>, data: &[u8]) -> AudioIOResult<Vec<i16>> {
    let mut decoder = AdpcmDecoder::new(fmt)?;
    let mut out = Vec::with_capacity(decoded_sample_count(fmt, data.len()));
    for block in data.chunks_exact(decoder.block_align()) {
        decoder.decode_block(block, &mut out);
    }
    Ok(out)
}

/// The two ADPCM variants.
#[derive(Debug, Clone, Copy)]
enum Variant {
    /// Microsoft ADPCM.
    Ms,
    /// IMA ADPCM.
    Ima,
}

/// Decodes the blocks of one ADPCM stream, one block at a time.
///
/// Every whole block decodes to the same number of frames, [`frames_per_block`](Self::frames_per_block).
#[derive(Debug, Clone)]
pub(crate) struct AdpcmDecoder {
    variant: Variant,
    /// Microsoft ADPCM coefficient pairs; empty for IMA.
    coefs: Vec<(i32, i32)>,
    channels: usize,
    block_align: usize,
    frames_per_block: usize,
    /// Per-channel decoder state, reused from block to block.
    predictor: Vec<i32>,
    step: Vec<i32>,
    samp1: Vec<i32>,
    samp2: Vec<i32>,
}

impl AdpcmDecoder {
    /// A decoder for the ADPCM format that `fmt` describes.
    ///
    /// # Errors
    ///
    /// The format is not ADPCM, or its fmt chunk lacks a field the decoder needs, or its blocks are
    /// too short to hold their own headers.
    pub(crate) fn new(fmt: &FmtChunk<'_>) -> AudioIOResult<Self> {
        use crate::wav::FormatCode;
        let channels = fmt.channels() as usize;
        let block_align = fmt.block_align() as usize;
        let (variant, coefs, name) = match fmt.format_code() {
            FormatCode::MsAdpcm => (Variant::Ms, ms_coefficients(fmt)?, "MS"),
            FormatCode::ImaAdpcm => (Variant::Ima, Vec::new(), "IMA"),
            other => {
                return Err(AudioIOError::unsupported_format(format!(
                    "not an ADPCM format: {other}"
                )));
            },
        };
        let spb = samples_per_block(fmt).ok_or_else(|| {
            AudioIOError::unsupported_format(format!("{name} ADPCM fmt chunk missing wSamplesPerBlock"))
        })?;
        if channels == 0 || block_align == 0 {
            return Err(AudioIOError::unsupported_format(format!(
                "invalid {name} ADPCM parameters"
            )));
        }
        let header_len = match variant {
            // Per channel: 1 predictor index, 2 delta, 2 samp1, 2 samp2.
            Variant::Ms => 7 * channels,
            // Per channel: 2-byte initial sample, 1-byte step index, 1 reserved.
            Variant::Ima => 4 * channels,
        };
        if block_align < header_len {
            return Err(AudioIOError::unsupported_format(format!(
                "{name} ADPCM blocks of {block_align} bytes are shorter than their {header_len}-byte header"
            )));
        }
        // The frames a whole block holds: those it declares, or fewer when its bytes run out first.
        let frames_per_block = match variant {
            // Two frames from the header, then one nibble per sample.
            Variant::Ms => 2 + spb.saturating_sub(2).min((block_align - header_len) * 2 / channels),
            // One frame from the header, then 4-byte words of 8 samples, one channel per word.
            Variant::Ima => spb.min(1 + 8 * ((block_align - header_len) / 4 / channels)),
        };
        if frames_per_block == 0 {
            return Err(AudioIOError::unsupported_format(format!(
                "{name} ADPCM fmt chunk declares no samples per block"
            )));
        }
        Ok(Self {
            variant,
            coefs,
            channels,
            block_align,
            frames_per_block,
            predictor: vec![0; channels],
            step: vec![0; channels],
            samp1: vec![0; channels],
            samp2: vec![0; channels],
        })
    }

    /// Bytes in one block.
    pub(crate) const fn block_align(&self) -> usize {
        self.block_align
    }

    /// Frames one whole block decodes to.
    pub(crate) const fn frames_per_block(&self) -> usize {
        self.frames_per_block
    }

    /// Frames that `data_len` bytes of blocks decode to. A block cut short holds none.
    pub(crate) const fn decoded_frames(&self, data_len: usize) -> usize {
        (data_len / self.block_align).saturating_mul(self.frames_per_block)
    }

    /// Decode one whole block of [`block_align`](Self::block_align) bytes, appending
    /// [`frames_per_block`](Self::frames_per_block) interleaved frames to `out`.
    pub(crate) fn decode_block(&mut self, block: &[u8], out: &mut Vec<i16>) {
        debug_assert_eq!(block.len(), self.block_align);
        let start = out.len();
        out.resize(start + self.frames_per_block * self.channels, 0);
        let out = &mut out[start..];
        match self.variant {
            Variant::Ms => self.decode_ms_block(block, out),
            Variant::Ima => self.decode_ima_block(block, out),
        }
    }

    fn decode_ms_block(&mut self, block: &[u8], out: &mut [i16]) {
        let channels = self.channels;
        let Self {
            coefs,
            predictor,
            step: delta,
            samp1,
            samp2,
            ..
        } = self;

        let mut pos = 0;
        for p in predictor.iter_mut() {
            // Clamp a bogus predictor index into the available coefficient set.
            *p = (block[pos] as usize).min(coefs.len() - 1) as i32;
            pos += 1;
        }
        for d in delta.iter_mut() {
            *d = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
            pos += 2;
        }
        for s in samp1.iter_mut() {
            *s = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
            pos += 2;
        }
        for s in samp2.iter_mut() {
            *s = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
            pos += 2;
        }

        // The block header's two stored samples are the first two output samples (oldest first).
        for ch in 0..channels {
            out[ch] = clamp_i16(samp2[ch]);
            out[channels + ch] = clamp_i16(samp1[ch]);
        }

        // Remaining samples come from the nibble stream: high nibble first within each byte,
        // channels round-robin (stereo: high = left, low = right).
        let mut count = 2 * channels;
        'block: for &byte in &block[pos..] {
            for nib in [byte >> 4, byte & 0x0F] {
                if count >= out.len() {
                    break 'block;
                }
                let ch = count % channels;
                let (c1, c2) = coefs[predictor[ch] as usize];
                let signed = if nib >= 8 { nib as i32 - 16 } else { nib as i32 };
                // In 64 bits: two products of 16-bit values can overflow 32.
                let predict = (i64::from(samp1[ch]) * i64::from(c1) + i64::from(samp2[ch]) * i64::from(c2)) / 256;
                let new = clamp_i16(predict as i32 + signed * delta[ch]) as i32;
                out[count] = new as i16;

                delta[ch] = ((MS_ADAPT[nib as usize] * delta[ch]) / 256).clamp(16, MS_MAX_DELTA);
                samp2[ch] = samp1[ch];
                samp1[ch] = new;
                count += 1;
            }
        }
    }

    fn decode_ima_block(&mut self, block: &[u8], out: &mut [i16]) {
        let channels = self.channels;
        let frames = self.frames_per_block;
        let Self {
            predictor, step: index, ..
        } = self;

        for ch in 0..channels {
            let pos = 4 * ch;
            predictor[ch] = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
            index[ch] = (block[pos + 2] as i32).clamp(0, 88);
            // The stored predictor is the first sample.
            out[ch] = clamp_i16(predictor[ch]);
        }

        // Data is laid out in 4-byte (8-nibble) words, one channel per word, round-robin;
        // nibbles are low-then-high. Samples past the block's frame count are decoded but dropped.
        let words = &block[4 * channels..];
        for (w, word) in words.chunks_exact(4).enumerate() {
            let ch = w % channels;
            // The frame of this word's first sample: after the header's, 8 for each earlier word
            // of the channel.
            let mut frame = 1 + 8 * (w / channels);
            for &byte in word {
                for nib in [byte & 0x0F, byte >> 4] {
                    let step = IMA_STEP[index[ch] as usize];
                    let mut diff = step >> 3;
                    if nib & 4 != 0 {
                        diff += step;
                    }
                    if nib & 2 != 0 {
                        diff += step >> 1;
                    }
                    if nib & 1 != 0 {
                        diff += step >> 2;
                    }
                    if nib & 8 != 0 {
                        predictor[ch] -= diff;
                    } else {
                        predictor[ch] += diff;
                    }
                    predictor[ch] = predictor[ch].clamp(i16::MIN as i32, i16::MAX as i32);
                    index[ch] = (index[ch] + IMA_INDEX[nib as usize]).clamp(0, 88);
                    if frame < frames {
                        out[frame * channels + ch] = predictor[ch] as i16;
                    }
                    frame += 1;
                }
            }
        }
    }
}

/// The coefficient pairs of a Microsoft ADPCM fmt chunk.
fn ms_coefficients(fmt: &FmtChunk<'_>) -> AudioIOResult<Vec<(i32, i32)>> {
    let ext = fmt.as_bytes();
    // Extension layout: [18..20] wSamplesPerBlock, [20..22] wNumCoef, [22..] aCoef pairs.
    if ext.len() < 22 {
        return Err(AudioIOError::unsupported_format(
            "MS ADPCM fmt chunk missing coefficient table",
        ));
    }
    let num_coef = u16::from_le_bytes([ext[20], ext[21]]) as usize;
    if ext.len() < 22 + num_coef * 4 {
        return Err(AudioIOError::unsupported_format("MS ADPCM coefficient table truncated"));
    }
    if num_coef == 0 {
        return Err(AudioIOError::unsupported_format("invalid MS ADPCM parameters"));
    }
    Ok((0..num_coef)
        .map(|i| {
            let o = 22 + i * 4;
            (
                i16::from_le_bytes([ext[o], ext[o + 1]]) as i32,
                i16::from_le_bytes([ext[o + 2], ext[o + 3]]) as i32,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal IMA ADPCM fmt chunk (20 bytes: base + cbSize + wSamplesPerBlock).
    fn ima_fmt(channels: u16, block_align: u16, samples_per_block: u16) -> Vec<u8> {
        let mut v = vec![0u8; 20];
        v[0..2].copy_from_slice(&0x0011u16.to_le_bytes());
        v[2..4].copy_from_slice(&channels.to_le_bytes());
        v[4..8].copy_from_slice(&8000u32.to_le_bytes());
        v[12..14].copy_from_slice(&block_align.to_le_bytes());
        v[14..16].copy_from_slice(&4u16.to_le_bytes()); // bits per sample
        v[16..18].copy_from_slice(&2u16.to_le_bytes()); // cbSize
        v[18..20].copy_from_slice(&samples_per_block.to_le_bytes());
        v
    }

    /// Build a minimal MS ADPCM fmt chunk with a single coefficient pair.
    fn ms_fmt(channels: u16, block_align: u16, samples_per_block: u16, coef: (i16, i16)) -> Vec<u8> {
        let mut v = vec![0u8; 26];
        v[0..2].copy_from_slice(&0x0002u16.to_le_bytes());
        v[2..4].copy_from_slice(&channels.to_le_bytes());
        v[4..8].copy_from_slice(&8000u32.to_le_bytes());
        v[12..14].copy_from_slice(&block_align.to_le_bytes());
        v[14..16].copy_from_slice(&4u16.to_le_bytes());
        v[16..18].copy_from_slice(&32u16.to_le_bytes()); // cbSize
        v[18..20].copy_from_slice(&samples_per_block.to_le_bytes());
        v[20..22].copy_from_slice(&1u16.to_le_bytes()); // wNumCoef
        v[22..24].copy_from_slice(&coef.0.to_le_bytes());
        v[24..26].copy_from_slice(&coef.1.to_le_bytes());
        v
    }

    #[test]
    fn ima_mono_block_decodes_hand_traced_values() {
        let fmt_bytes = ima_fmt(1, 8, 9);
        let fmt = FmtChunk::from_bytes(&fmt_bytes).expect("valid test fmt chunk");
        // header: predictor=100, index=0, reserved=0; then one 4-byte word with nibbles [4,0,0,...].
        let block = [0x64u8, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00];
        let decoded = decode(&fmt, &block).expect("decode test block");
        assert_eq!(decoded, vec![100, 107, 108, 109, 109, 109, 109, 109, 109]);
        assert_eq!(decoded.len(), decoded_sample_count(&fmt, block.len()));
    }

    #[test]
    fn ms_mono_block_decodes_hand_traced_values() {
        // coef (256, 0) makes the predictor simply track the previous sample.
        let fmt_bytes = ms_fmt(1, 8, 4, (256, 0));
        let fmt = FmtChunk::from_bytes(&fmt_bytes).expect("valid test fmt chunk");
        // header: predictor idx=0, delta=16, samp1=0, samp2=0; then nibble byte 0x10 -> [1, 0].
        let block = [0x00u8, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10];
        let decoded = decode(&fmt, &block).expect("decode test block");
        assert_eq!(decoded, vec![0, 0, 16, 16]);
        assert_eq!(decoded.len(), decoded_sample_count(&fmt, block.len()));
    }

    // The block-at-a-time decoder written as one pass over the data, to check the decoder against.
    fn reference_ms(fmt: &FmtChunk<'_>, data: &[u8]) -> AudioIOResult<Vec<i16>> {
        let channels = fmt.channels() as usize;
        let block_align = fmt.block_align() as usize;
        let spb = samples_per_block(fmt)
            .ok_or_else(|| AudioIOError::unsupported_format("MS ADPCM fmt chunk missing wSamplesPerBlock"))?;
        let ext = fmt.as_bytes();

        // Extension layout: [18..20] wSamplesPerBlock, [20..22] wNumCoef, [22..] aCoef pairs.
        if ext.len() < 22 {
            return Err(AudioIOError::unsupported_format(
                "MS ADPCM fmt chunk missing coefficient table",
            ));
        }
        let num_coef = u16::from_le_bytes([ext[20], ext[21]]) as usize;
        if ext.len() < 22 + num_coef * 4 {
            return Err(AudioIOError::unsupported_format("MS ADPCM coefficient table truncated"));
        }
        let coefs: Vec<(i32, i32)> = (0..num_coef)
            .map(|i| {
                let o = 22 + i * 4;
                (
                    i16::from_le_bytes([ext[o], ext[o + 1]]) as i32,
                    i16::from_le_bytes([ext[o + 2], ext[o + 3]]) as i32,
                )
            })
            .collect();
        if coefs.is_empty() || block_align == 0 || channels == 0 {
            return Err(AudioIOError::unsupported_format("invalid MS ADPCM parameters"));
        }

        let header_len = 7 * channels; // per channel: 1 predictor index + 2 delta + 2 samp1 + 2 samp2
        let mut out = Vec::with_capacity(decoded_sample_count(fmt, data.len()));

        for block in data.chunks_exact(block_align) {
            if block.len() < header_len {
                break;
            }
            let mut predictor = vec![0usize; channels];
            let mut delta = vec![0i32; channels];
            let mut samp1 = vec![0i32; channels];
            let mut samp2 = vec![0i32; channels];

            let mut pos = 0;
            for p in predictor.iter_mut() {
                // Clamp a bogus predictor index into the available coefficient set.
                *p = (block[pos] as usize).min(coefs.len() - 1);
                pos += 1;
            }
            for d in delta.iter_mut() {
                *d = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
                pos += 2;
            }
            for s in samp1.iter_mut() {
                *s = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
                pos += 2;
            }
            for s in samp2.iter_mut() {
                *s = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
                pos += 2;
            }

            // The block header's two stored samples are the first two output samples (oldest first).
            out.extend(samp2.iter().map(|&s| clamp_i16(s)));
            out.extend(samp1.iter().map(|&s| clamp_i16(s)));

            // Remaining samples come from the nibble stream: high nibble first within each byte,
            // channels round-robin (stereo: high = left, low = right).
            let nibbles_total = spb.saturating_sub(2) * channels;
            let mut count = 0usize;
            'block: for &byte in &block[pos..] {
                for nib in [byte >> 4, byte & 0x0F] {
                    if count >= nibbles_total {
                        break 'block;
                    }
                    let ch = count % channels;
                    let (c1, c2) = coefs[predictor[ch]];
                    let signed = if nib >= 8 { nib as i32 - 16 } else { nib as i32 };
                    let predict =
                        ((i64::from(samp1[ch]) * i64::from(c1) + i64::from(samp2[ch]) * i64::from(c2)) / 256) as i32;
                    let new = clamp_i16(predict + signed * delta[ch]) as i32;
                    out.push(new as i16);

                    let mut new_delta = ((MS_ADAPT[nib as usize] * delta[ch]) / 256).min(MS_MAX_DELTA);
                    if new_delta < 16 {
                        new_delta = 16;
                    }
                    delta[ch] = new_delta;
                    samp2[ch] = samp1[ch];
                    samp1[ch] = new;
                    count += 1;
                }
            }
        }
        Ok(out)
    }

    fn reference_ima(fmt: &FmtChunk<'_>, data: &[u8]) -> AudioIOResult<Vec<i16>> {
        let channels = fmt.channels() as usize;
        let block_align = fmt.block_align() as usize;
        let spb = samples_per_block(fmt)
            .ok_or_else(|| AudioIOError::unsupported_format("IMA ADPCM fmt chunk missing wSamplesPerBlock"))?;
        if channels == 0 || block_align == 0 {
            return Err(AudioIOError::unsupported_format("invalid IMA ADPCM parameters"));
        }

        let header_len = 4 * channels; // per channel: 2-byte initial sample + 1-byte index + 1 reserved
        let mut out = Vec::with_capacity(decoded_sample_count(fmt, data.len()));

        for block in data.chunks_exact(block_align) {
            if block.len() < header_len {
                break;
            }
            let mut predictor = vec![0i32; channels];
            let mut index = vec![0i32; channels];

            let mut pos = 0;
            for ch in 0..channels {
                predictor[ch] = i16::from_le_bytes([block[pos], block[pos + 1]]) as i32;
                index[ch] = (block[pos + 2] as i32).clamp(0, 88);
                pos += 4;
            }

            // Decode each channel into its own buffer, then interleave. Data is laid out in 4-byte
            // (8-nibble) words, one channel per word, round-robin; nibbles are low-then-high.
            let mut chan: Vec<Vec<i16>> = (0..channels)
                .map(|ch| {
                    let mut v = Vec::with_capacity(spb);
                    v.push(clamp_i16(predictor[ch])); // the stored predictor is the first sample
                    v
                })
                .collect();

            let words = &block[header_len..];
            let mut word_off = 0;
            let mut ch = 0;
            while word_off + 4 <= words.len() {
                for &byte in &words[word_off..word_off + 4] {
                    for nib in [byte & 0x0F, byte >> 4] {
                        let step = IMA_STEP[index[ch] as usize];
                        let mut diff = step >> 3;
                        if nib & 4 != 0 {
                            diff += step;
                        }
                        if nib & 2 != 0 {
                            diff += step >> 1;
                        }
                        if nib & 1 != 0 {
                            diff += step >> 2;
                        }
                        if nib & 8 != 0 {
                            predictor[ch] -= diff;
                        } else {
                            predictor[ch] += diff;
                        }
                        predictor[ch] = predictor[ch].clamp(i16::MIN as i32, i16::MAX as i32);
                        index[ch] = (index[ch] + IMA_INDEX[nib as usize]).clamp(0, 88);
                        chan[ch].push(predictor[ch] as i16);
                    }
                }
                word_off += 4;
                ch = (ch + 1) % channels;
            }

            // Interleave, capped at the declared samples-per-block (and the shortest channel).
            let frames = chan.iter().map(|c| c.len()).min().unwrap_or(0).min(spb);
            for i in 0..frames {
                for c in chan.iter() {
                    out.push(c[i]);
                }
            }
        }
        Ok(out)
    }

    /// Bytes from a fixed pseudo-random sequence.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }

    #[test]
    fn decoder_matches_reference_on_random_blocks() {
        for channels in [1u16, 2, 3] {
            // Whole blocks with the declared frame count, and blocks whose bytes run out first.
            for (block_align, spb) in [(256u16, 505u16), (64, 105), (64, 200), (60, 7)] {
                let block_align = block_align * channels;
                let data = noise(block_align as usize * 5 + 17, u32::from(block_align) + u32::from(spb));

                let fmt_bytes = ima_fmt(channels, block_align, spb);
                let fmt = FmtChunk::from_bytes(&fmt_bytes).expect("fmt");
                let expected = reference_ima(&fmt, &data).expect("reference");
                let decoded = decode(&fmt, &data).expect("decode");
                assert_eq!(decoded, expected, "IMA {channels} channels, {block_align} {spb}");
                assert_eq!(decoded.len(), decoded_sample_count(&fmt, data.len()));

                // The usual coefficient pairs, with predictor indexes past the table clamped.
                let mut fmt_bytes = ms_fmt(channels, block_align, spb, (256, 0));
                let pairs: [(i16, i16); 7] = [
                    (256, 0),
                    (512, -256),
                    (0, 0),
                    (192, 64),
                    (240, 0),
                    (460, -208),
                    (392, -232),
                ];
                fmt_bytes.truncate(20);
                fmt_bytes.extend_from_slice(&7u16.to_le_bytes());
                for (a, b) in pairs {
                    fmt_bytes.extend_from_slice(&a.to_le_bytes());
                    fmt_bytes.extend_from_slice(&b.to_le_bytes());
                }
                let fmt = FmtChunk::from_bytes(&fmt_bytes).expect("fmt");
                let expected = reference_ms(&fmt, &data).expect("reference");
                let decoded = decode(&fmt, &data).expect("decode");
                // The one-pass decoder ends a block's samples part way through a frame when its
                // bytes run out first; the block decoder ends at the last whole frame.
                if expected.len().is_multiple_of(usize::from(channels)) && expected.len() == decoded.len() {
                    assert_eq!(decoded, expected, "MS {channels} channels, {block_align} {spb}");
                } else {
                    let whole = AdpcmDecoder::new(&fmt).expect("decoder").frames_per_block() * usize::from(channels);
                    for (d, e) in decoded.chunks(whole).zip(expected.chunks(whole)) {
                        assert_eq!(d, &e[..d.len().min(e.len())]);
                    }
                }
                assert_eq!(decoded.len(), decoded_sample_count(&fmt, data.len()));
            }
        }
    }

    #[test]
    fn non_adpcm_format_is_rejected() {
        let mut fmt_bytes = vec![0u8; 16];
        fmt_bytes[0..2].copy_from_slice(&0x0001u16.to_le_bytes()); // PCM
        let fmt = FmtChunk::from_bytes(&fmt_bytes).expect("valid test fmt chunk");
        assert!(decode(&fmt, &[0u8; 8]).is_err());
    }
}

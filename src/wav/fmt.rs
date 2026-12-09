#![deny(clippy::indexing_slicing)]

use core::fmt::{Display, Formatter, Result as FmtResult};

use audio_samples::SampleType;

use crate::{
    types::ValidatedSampleType,
    wav::{FormatCode, error::WavError},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FmtChunk<'a> {
    Base(&'a [u8; 16]),
    Extensible(&'a [u8; 40]),
    /// Any other valid fmt chunk length (≥ 18 bytes): a base chunk with a `cbSize`/extension
    /// field. Covers 18-byte PCM headers (cbSize = 0, written by many tools) and compressed
    /// formats such as ADPCM whose extension carries codec parameters.
    Extended(&'a [u8]),
}

impl<'a> FmtChunk<'a> {
    /// Primary constructor for FmtChunk
    ///
    /// # Arguments
    ///
    /// * `bytes` - A byte slice representing the FMT chunk data
    ///
    /// Must be either 16 bytes (base FMT) or 40 bytes (extensible FMT)
    ///
    /// # Returns
    ///
    /// Ok(FmtChunk) if the byte slice is valid, Err(WavError) otherwise
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, WavError> {
        match bytes.len() {
            16 => {
                let b: &[u8; 16] = bytes
                    .try_into()
                    .map_err(|_| WavError::InvalidFmtChunkSize(bytes.len()))?;
                Ok(FmtChunk::Base(b))
            },
            40 => {
                let b: &[u8; 40] = bytes
                    .try_into()
                    .map_err(|_| WavError::InvalidFmtChunkSize(bytes.len()))?;
                Ok(FmtChunk::Extensible(b))
            },
            // A base chunk plus a `cbSize` extension field: 18-byte PCM headers and compressed
            // codec headers (ADPCM, etc.). The first 16 bytes are the standard WAVEFORMATEX.
            len if len >= 18 => Ok(FmtChunk::Extended(bytes)),
            len => Err(WavError::InvalidFmtChunkSize(len)),
        }
    }

    /// Wraps bytes that [`FmtChunk::from_bytes`] has already accepted, so it cannot fail.
    /// Exactly 16 bytes give `Base`, exactly 40 give `Extensible`, any other length gives
    /// `Extended`.
    pub(crate) fn from_accepted_bytes(bytes: &'a [u8]) -> Self {
        if let Ok(base) = <&[u8; 16]>::try_from(bytes) {
            FmtChunk::Base(base)
        } else if let Ok(extensible) = <&[u8; 40]>::try_from(bytes) {
            FmtChunk::Extensible(extensible)
        } else {
            FmtChunk::Extended(bytes)
        }
    }

    /// Constructor that also runs consistency validation.
    pub fn from_bytes_validated(bytes: &'a [u8]) -> Result<Self, WavError> {
        let fmt_chunk = Self::from_bytes(bytes)?;
        fmt_chunk.validate_format_consistency()?;
        Ok(fmt_chunk)
    }

    /// Get the raw bytes of the FMT chunk
    ///
    /// # Returns
    ///
    /// Byte slice representing the FMT chunk data -- guaranteed to be either 16 or 40 bytes
    pub const fn as_bytes(&self) -> &[u8] {
        match self {
            FmtChunk::Base(slice) => *slice,
            FmtChunk::Extensible(slice) => *slice,
            FmtChunk::Extended(slice) => slice,
        }
    }

    /// The 16 bytes of WAVEFORMAT fields every fmt chunk starts with. A chunk built by hand
    /// from fewer bytes reads as all zeros, which validation rejects.
    const fn base_fields(&self) -> [u8; 16] {
        match self.as_bytes().first_chunk::<16>() {
            Some(fields) => *fields,
            None => [0; 16],
        }
    }

    /// Attempt to convert to base FMT chunk bytes
    ///
    /// # Returns
    ///
    /// Some(&[u8; 16]) if base FMT chunk, None if extensible FMT chunk
    pub const fn try_into_base(&'a self) -> Option<&'a [u8; 16]> {
        match self {
            FmtChunk::Base(bytes) => Some(bytes),
            FmtChunk::Extensible(_) | FmtChunk::Extended(_) => None,
        }
    }

    /// Attempt to convert to extensible FMT chunk bytes
    ///
    /// # Returns
    ///
    /// Some(&[u8; 40]) if extensible FMT chunk, None if base FMT chunk
    pub const fn try_into_extensible(&'a self) -> Option<&'a [u8; 40]> {
        match self {
            FmtChunk::Base(_) | FmtChunk::Extended(_) => None,
            FmtChunk::Extensible(bytes) => Some(bytes),
        }
    }

    /// Get the format code from the FMT chunk
    ///
    /// # Returns
    ///
    /// FormatCode representing the audio format
    pub const fn format_code(&self) -> FormatCode {
        let bytes = self.base_fields();
        FormatCode::const_from(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    /// Get the number of channels from the FMT chunk
    ///
    /// # Returns
    ///
    /// Number of audio channels
    pub const fn channels(&self) -> u16 {
        let bytes = self.base_fields();
        u16::from_le_bytes([bytes[2], bytes[3]])
    }

    /// Get the sample rate from the FMT chunk
    ///
    /// # Returns
    ///
    /// Sample rate in Hz
    pub const fn sample_rate(&self) -> u32 {
        let bytes = self.base_fields();
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]])
    }

    /// Get the byte rate from the FMT chunk
    ///
    /// # Returns
    ///
    /// Number of bytes per second of audio data
    pub const fn byte_rate(&self) -> u32 {
        let bytes = self.base_fields();
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])
    }

    /// Get the block align from the FMT chunk
    ///
    /// # Returns
    ///
    /// Number of bytes per sample frame (all channels)
    pub const fn block_align(&self) -> u16 {
        let bytes = self.base_fields();
        u16::from_le_bytes([bytes[12], bytes[13]])
    }

    /// Get the bits per sample from the FMT chunk
    ///
    /// # Returns
    ///
    /// Number of bits per sample
    pub const fn bits_per_sample(&self) -> u16 {
        let bytes = self.base_fields();
        u16::from_le_bytes([bytes[14], bytes[15]])
    }

    /// Get the bytes per sample from the FMT chunk
    ///
    /// # Returns
    ///
    /// Number of bytes per sample (bits_per_sample / 8)
    pub const fn bytes_per_sample(&self) -> u16 {
        self.bits_per_sample() / 8
    }

    /// Convenience method to get all FMT chunk fields as a tuple.
    ///
    /// # Returns
    ///
    /// (FormatCode, u16 channels, u32 sample_rate, u32 byte_rate, u16 block_align, u16 bits_per_sample)
    pub const fn fmt_chunk(&self) -> (FormatCode, u16, u32, u32, u16, u16) {
        (
            self.format_code(),
            self.channels(),
            self.sample_rate(),
            self.byte_rate(),
            self.block_align(),
            self.bits_per_sample(),
        )
    }

    /// If this is an extensible FMT chunk, returns a reference to the extended bytes
    ///
    /// # Returns
    ///
    /// Some(&[u8; 24]) if extensible, None if base FMT chunk
    pub fn extended_bytes(&'a self) -> Option<&'a [u8; 24]> {
        match self {
            FmtChunk::Base(_) | FmtChunk::Extended(_) => None,
            // The last 24 of the 40 bytes are the extension.
            FmtChunk::Extensible(bytes) => bytes.last_chunk::<24>(),
        }
    }

    /// If this is an extensible FMT chunk, returns the subformat (format code and sample type)
    ///
    /// # Returns
    ///
    /// Some((FormatCode, SampleType)) if extensible, None if base FMT
    ///
    /// # Errors
    ///
    /// Err(WavError::UnsupportedSampleType) if the chunk is extensible and no sample type has
    /// its bits per sample.
    pub const fn subformat(&'a self) -> Result<Option<(FormatCode, SampleType)>, WavError> {
        let Some(format_code) = self.subformat_code() else {
            return Ok(None);
        };
        match SampleType::from_bits(self.bits_per_sample()) {
            Some(sample_type) => Ok(Some((format_code, sample_type))),
            None => Err(WavError::UnsupportedSampleType),
        }
    }

    /// The format code in the SubFormat GUID of an extensible chunk, or None for a base FMT.
    pub(crate) const fn subformat_code(&self) -> Option<FormatCode> {
        match self {
            FmtChunk::Base(_) | FmtChunk::Extended(_) => None,
            // WAVEFORMATEXTENSIBLE layout (40 bytes total):
            //   [0..16]  base WAVEFORMATEX fields
            //   [16..18] cbSize (= 22)
            //   [18..20] wValidBitsPerSample
            //   [20..24] dwChannelMask
            //   [24..40] SubFormat GUID — bytes 24..26 hold the actual format code
            FmtChunk::Extensible(bytes) => Some(FormatCode::const_from(u16::from_le_bytes([bytes[24], bytes[25]]))),
        }
    }

    /// The integer sample type with `bits_per_sample` bits.
    fn pcm_sample_type(bits_per_sample: u16) -> Result<ValidatedSampleType, WavError> {
        SampleType::from_bits(bits_per_sample)
            .and_then(|t| ValidatedSampleType::try_from(t).ok())
            .ok_or(WavError::UnsupportedSampleType)
    }

    /// Get the actual sample type of the audio data, considering extensible format if present
    ///
    /// # Returns
    ///
    /// SampleType representing the audio sample type
    ///
    /// # Errors
    ///
    /// Err(WavError) if the sample type is unsupported or cannot be determined
    pub fn actual_sample_type(&'a self) -> Result<ValidatedSampleType, WavError> {
        let bits_per_sample = self.bits_per_sample();

        // Extensible carries an explicit subformat we should honor.
        if let Some(format_code) = self.subformat_code() {
            return match format_code {
                FormatCode::IeeeFloat => match bits_per_sample {
                    32 => Ok(ValidatedSampleType::F32),
                    64 => Ok(ValidatedSampleType::F64),
                    _ => Err(WavError::UnsupportedSampleType),
                },
                // Companded 8-bit codes and ADPCM blocks both decode to 16-bit linear PCM.
                FormatCode::ALaw | FormatCode::MuLaw | FormatCode::MsAdpcm | FormatCode::ImaAdpcm => {
                    Ok(ValidatedSampleType::I16)
                },
                _ => Self::pcm_sample_type(bits_per_sample),
            };
        }

        // Base FMT relies on the format code to disambiguate PCM vs float for 32/64-bit.
        match self.format_code() {
            FormatCode::IeeeFloat => match bits_per_sample {
                32 => Ok(ValidatedSampleType::F32),
                64 => Ok(ValidatedSampleType::F64),
                _ => Err(WavError::UnsupportedSampleType),
            },
            // mu-law/a-law (#78) and ADPCM (#45) decode to 16-bit linear PCM.
            FormatCode::ALaw | FormatCode::MuLaw | FormatCode::MsAdpcm | FormatCode::ImaAdpcm => {
                Ok(ValidatedSampleType::I16)
            },
            _ => Self::pcm_sample_type(bits_per_sample),
        }
    }

    /// Returns the companding scheme (mu-law / a-law) if this chunk describes companded audio.
    ///
    /// Companded samples are stored as 8-bit codes and must be expanded to 16-bit linear PCM
    /// on read; callers should branch on this before treating the data as raw PCM.
    pub fn companding(&'a self) -> Option<crate::wav::Companding> {
        let format_code = match self.subformat_code() {
            Some(sub_format) => sub_format,
            None => self.format_code(),
        };
        crate::wav::Companding::from_format(format_code)
    }

    /// Validate the consistency of FMT chunk fields
    ///
    /// Checks that:
    /// - byte_rate = sample_rate * block_align
    /// - block_align = channels * bytes_per_sample
    /// - bits_per_sample is byte-aligned
    /// - All fields are within reasonable ranges
    pub fn validate_format_consistency(&self) -> Result<(), WavError> {
        // Block-compressed formats (ADPCM) deliberately break the PCM relationships
        // (block_align ≠ channels × bytes_per_sample, sub-byte bit depths), so only sanity-check
        // the fields the block decoder relies on.
        if self.format_code().is_adpcm() {
            if self.channels() == 0 {
                return Err(WavError::invalid_format("Channels cannot be zero"));
            }
            if self.sample_rate() == 0 {
                return Err(WavError::invalid_format("Sample rate cannot be zero"));
            }
            if self.block_align() == 0 {
                return Err(WavError::invalid_format("Block align cannot be zero"));
            }
            return Ok(());
        }

        let channels = self.channels();
        let sample_rate = self.sample_rate();
        let byte_rate = self.byte_rate();
        let block_align = self.block_align();
        let bits_per_sample = self.bits_per_sample();

        // Check for zero values
        if channels == 0 {
            return Err(WavError::invalid_format("Channels cannot be zero"));
        }
        if sample_rate == 0 {
            return Err(WavError::invalid_format("Sample rate cannot be zero"));
        }
        if byte_rate == 0 {
            return Err(WavError::invalid_format("Byte rate cannot be zero"));
        }
        if block_align == 0 {
            return Err(WavError::invalid_format("Block align cannot be zero"));
        }
        if bits_per_sample == 0 {
            return Err(WavError::invalid_format("Bits per sample cannot be zero"));
        }

        // Check bits per sample is byte-aligned
        if !bits_per_sample.is_multiple_of(8) {
            return Err(WavError::invalid_format(format!(
                "Bits per sample {bits_per_sample} is not byte-aligned"
            )));
        }

        let bytes_per_sample = bits_per_sample / 8;

        // Validate block_align = channels * bytes_per_sample
        let expected_block_align = u32::from(channels) * u32::from(bytes_per_sample);
        if u32::from(block_align) != expected_block_align {
            return Err(WavError::invalid_format(format!(
                "Block align {block_align} does not match expected {expected_block_align} (channels {channels} * bytes_per_sample {bytes_per_sample})"
            )));
        }

        // Validate byte_rate = sample_rate * block_align
        let expected_byte_rate = u64::from(sample_rate) * u64::from(block_align);
        if u64::from(byte_rate) != expected_byte_rate {
            return Err(WavError::invalid_format(format!(
                "Byte rate {byte_rate} does not match expected {expected_byte_rate} (sample_rate {sample_rate} * block_align {block_align})"
            )));
        }

        // Check reasonable ranges
        if channels > 256 {
            return Err(WavError::invalid_format(format!(
                "Too many channels: {channels} (maximum 256)"
            )));
        }
        if sample_rate > 384000 {
            return Err(WavError::invalid_format(format!(
                "Sample rate too high: {sample_rate} Hz (maximum 384000)"
            )));
        }
        if bits_per_sample > 64 {
            return Err(WavError::invalid_format(format!(
                "Bits per sample too high: {bits_per_sample} (maximum 64)"
            )));
        }

        // Validate sample type
        let _ = self.actual_sample_type()?;

        Ok(())
    }
}

// Todo: Properly implement Display for FmtChunk
// - Alternative formatting options
// - use of the crate feature "colored" which enables the use of the ``colored`` crate for colored terminal output
impl Display for FmtChunk<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let (format, channels, sample_rate, byte_rate, block_align, bits_per_sample) = self.fmt_chunk();
        write!(
            f,
            "FmtChunk {{ format: {format:?}, channels: {channels}, sample_rate: {sample_rate}, byte_rate: {byte_rate}, block_align: {block_align}, bits_per_sample: {bits_per_sample} }}"
        )
    }
}


impl FmtChunk<'_> {
    /// The [`AudioInfo`](crate::AudioInfo) of a file with this `fmt ` chunk, `frames` frames long.
    pub(crate) fn audio_info(
        &self,
        sample_type: ValidatedSampleType,
        frames: Option<u64>,
        rf64: bool,
    ) -> crate::error::Result<crate::AudioInfo> {
        use crate::{AudioInfo, ChannelLayout, Codec, Format, FormatDetails, WavDetails};

        let code = self.subformat_code().unwrap_or(self.format_code());
        let codec = match code {
            FormatCode::IeeeFloat => Codec::Float,
            FormatCode::ALaw => Codec::ALaw,
            FormatCode::MuLaw => Codec::MuLaw,
            FormatCode::ImaAdpcm => Codec::ImaAdpcm,
            FormatCode::MsAdpcm => Codec::MsAdpcm,
            _ => Codec::Pcm,
        };
        let channels = std::num::NonZeroU32::new(u32::from(self.channels()))
            .ok_or_else(|| crate::Error::malformed(Some(crate::Format::Wav), "the fmt chunk gives no channels"))?;
        let sample_rate = std::num::NonZeroU32::new(self.sample_rate())
            .ok_or_else(|| crate::Error::malformed(Some(crate::Format::Wav), "the fmt chunk gives a rate of 0"))?;
        // WAVEFORMATEXTENSIBLE: wValidBitsPerSample at 18, dwChannelMask at 20.
        let (valid_bits, mask) = match self.extended_bytes() {
            Some(ext) => (
                u16::from_le_bytes([ext[2], ext[3]]),
                u32::from_le_bytes([ext[4], ext[5], ext[6], ext[7]]),
            ),
            None => (0, 0),
        };
        let channel_layout = if mask != 0 && mask.count_ones() == channels.get() {
            Some(ChannelLayout::from_mask(mask))
        } else {
            ChannelLayout::default_for(channels.get())
        };
        let bits_per_sample = matches!(codec, Codec::Pcm | Codec::Float).then(|| {
            if valid_bits != 0 && valid_bits <= self.bits_per_sample() {
                valid_bits
            } else {
                self.bits_per_sample()
            }
        });
        Ok(AudioInfo {
            format: Format::Wav,
            codec,
            sample_rate,
            channels,
            channel_layout,
            frames,
            sample_type,
            bits_per_sample,
            bitrate: self.byte_rate().checked_mul(8),
            details: FormatDetails::Wav(WavDetails {
                format_tag: code.as_u16(),
                block_align: self.block_align(),
                rf64,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_base_fmt_bytes(
        format_code: u16,
        channels: u16,
        sample_rate: u32,
        byte_rate: u32,
        block_align: u16,
        bits_per_sample: u16,
    ) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        bytes[0..2].copy_from_slice(&format_code.to_le_bytes());
        bytes[2..4].copy_from_slice(&channels.to_le_bytes());
        bytes[4..8].copy_from_slice(&sample_rate.to_le_bytes());
        bytes[8..12].copy_from_slice(&byte_rate.to_le_bytes());
        bytes[12..14].copy_from_slice(&block_align.to_le_bytes());
        bytes[14..16].copy_from_slice(&bits_per_sample.to_le_bytes());
        bytes
    }

    #[test]
    fn test_fmt_validate_rejects_zero_channels() {
        let bytes = make_base_fmt_bytes(1, 0, 44_100, 176_400, 4, 16);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        let err = fmt
            .validate_format_consistency()
            .expect_err("Expected validation to fail");
        assert!(err.to_string().contains("Channels cannot be zero"));
    }

    #[test]
    fn test_fmt_validate_rejects_block_align_mismatch() {
        // For 2ch, 16-bit, expected block_align = 4, but we set 2
        let bytes = make_base_fmt_bytes(1, 2, 44_100, 176_400, 2, 16);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        let err = fmt
            .validate_format_consistency()
            .expect_err("Expected validation to fail");
        assert!(err.to_string().contains("Block align 2 does not match expected 4"));
    }

    #[test]
    fn test_fmt_validate_rejects_byte_rate_mismatch() {
        // Expected byte_rate = sample_rate * block_align = 48_000 * 4 = 192_000
        let bytes = make_base_fmt_bytes(1, 2, 48_000, 1_000, 4, 16);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        let err = fmt
            .validate_format_consistency()
            .expect_err("Expected validation to fail");
        assert!(
            err.to_string()
                .contains("Byte rate 1000 does not match expected 192000")
        );
    }

    #[test]
    fn test_fmt_validate_rejects_non_byte_aligned_bits() {
        let bytes = make_base_fmt_bytes(1, 1, 44_100, 132_300, 3, 12);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        let err = fmt
            .validate_format_consistency()
            .expect_err("Expected validation to fail");
        assert!(err.to_string().contains("Bits per sample 12 is not byte-aligned"));
    }

    #[test]
    fn test_fmt_validate_rejects_excess_channels() {
        // 300 channels exceeds the 256-channel guardrail
        let channels = 300u16;
        let bits_per_sample = 16u16;
        let bytes_per_sample = bits_per_sample / 8; // 2
        let block_align = channels * bytes_per_sample; // 600
        let sample_rate = 44_100u32;
        let byte_rate = sample_rate * block_align as u32; // 26_460_000
        let bytes = make_base_fmt_bytes(1, channels, sample_rate, byte_rate, block_align, bits_per_sample);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        let err = fmt
            .validate_format_consistency()
            .expect_err("Expected validation to fail");
        assert!(err.to_string().contains("Too many channels"));
    }

    fn make_extensible_fmt_bytes(
        sub_format_code: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
    ) -> [u8; 40] {
        let bytes_per_sample = bits_per_sample / 8;
        let block_align = channels * bytes_per_sample;
        let byte_rate = sample_rate * block_align as u32;

        let mut bytes = [0u8; 40];
        bytes[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
        bytes[2..4].copy_from_slice(&channels.to_le_bytes());
        bytes[4..8].copy_from_slice(&sample_rate.to_le_bytes());
        bytes[8..12].copy_from_slice(&byte_rate.to_le_bytes());
        bytes[12..14].copy_from_slice(&block_align.to_le_bytes());
        bytes[14..16].copy_from_slice(&bits_per_sample.to_le_bytes());
        bytes[16..18].copy_from_slice(&22u16.to_le_bytes()); // cbSize
        bytes[18..20].copy_from_slice(&bits_per_sample.to_le_bytes()); // wValidBitsPerSample
        bytes[20..24].copy_from_slice(&0u32.to_le_bytes()); // dwChannelMask
        // SubFormat GUID: sub_format_code as u32 LE at bytes [24..28]
        bytes[24..28].copy_from_slice(&(sub_format_code as u32).to_le_bytes());
        bytes[28..30].copy_from_slice(&0u16.to_le_bytes()); // Data2
        bytes[30..32].copy_from_slice(&0x0010u16.to_le_bytes()); // Data3
        bytes[32..40].copy_from_slice(&[0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]); // Data4
        bytes
    }

    #[test]
    fn unsupported_bit_depths_are_errors() {
        let bytes = make_base_fmt_bytes(1, 1, 44_100, 88_200, 2, 12);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create FmtChunk");
        assert!(matches!(fmt.actual_sample_type(), Err(WavError::UnsupportedSampleType)));

        let bytes = make_extensible_fmt_bytes(0x0001, 1, 48_000, 12);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create extensible FmtChunk");
        assert!(matches!(fmt.subformat(), Err(WavError::UnsupportedSampleType)));
        assert!(matches!(fmt.actual_sample_type(), Err(WavError::UnsupportedSampleType)));
        assert_eq!(fmt.companding(), None);
    }

    #[test]
    fn test_subformat_extensible_pcm_identified_correctly() {
        let bytes = make_extensible_fmt_bytes(0x0001, 1, 48000, 32);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create extensible FmtChunk");
        let actual = fmt.actual_sample_type().expect("actual_sample_type failed");
        assert_eq!(actual, ValidatedSampleType::I32);
    }

    #[test]
    fn test_subformat_extensible_ieee_float_identified_correctly() {
        // The sample type comes from the sub-format code at bytes[24..26], not from the
        // valid-bits field at bytes[18..20] (32 here, which is not a format code).
        let bytes = make_extensible_fmt_bytes(0x0003, 1, 44100, 32);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create extensible FmtChunk");
        let actual = fmt.actual_sample_type().expect("actual_sample_type failed");
        assert_eq!(actual, ValidatedSampleType::F32);
    }

    #[test]
    fn test_subformat_extensible_24bit_pcm_identified_correctly() {
        let bytes = make_extensible_fmt_bytes(0x0001, 1, 192_000, 24);
        let fmt = FmtChunk::from_bytes(&bytes).expect("Failed to create extensible FmtChunk");
        let actual = fmt.actual_sample_type().expect("actual_sample_type failed");
        assert_eq!(actual, ValidatedSampleType::I24);
    }
}

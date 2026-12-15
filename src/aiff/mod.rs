//! AIFF and AIFF-C files.
//!
//! [`AiffFile`] reads a whole file and [`write_aiff`] writes one; [`aiff_file`]
//! describes the format and the encodings read. [`StreamedAiffFile`] reads a file, or
//! any `Read + Seek` source, incrementally, and [`StreamedAiffWriter`] writes one block of
//! frames at a time.

pub mod aiff_file;
pub(crate) mod backend;
pub mod extended;
pub mod streaming;
pub mod streaming_writer;

pub use aiff_file::{AiffFile, write_aiff};
pub use extended::{decode_extended, encode_extended};
pub use streaming::StreamedAiffFile;
pub use streaming_writer::StreamedAiffWriter;

/// The [`AudioInfo`](crate::AudioInfo) of an AIFF or AIFF-C file.
pub(crate) fn audio_info(
    channels: u16,
    sample_rate: std::num::NonZeroU32,
    sample_type: crate::ValidatedSampleType,
    bits_per_sample: u16,
    frames: usize,
    form_type: [u8; 4],
    compression: [u8; 4],
) -> crate::error::Result<crate::AudioInfo> {
    use crate::{AiffDetails, AudioInfo, ChannelLayout, Codec, Format, FormatDetails, ValidatedSampleType};
    let channels = std::num::NonZeroU32::new(u32::from(channels))
        .ok_or_else(|| crate::Error::malformed(Some(Format::Aiff), "the COMM chunk gives no channels"))?;
    let codec = if matches!(sample_type, ValidatedSampleType::F32 | ValidatedSampleType::F64) {
        Codec::Float
    } else {
        Codec::Pcm
    };
    Ok(AudioInfo {
        format: Format::Aiff,
        codec,
        sample_rate,
        channels,
        // AIFF orders more than two channels its own way, which is not mapped yet.
        channel_layout: if channels.get() <= 2 {
            ChannelLayout::default_for(channels.get())
        } else {
            None
        },
        frames: Some(frames as u64),
        sample_type,
        bits_per_sample: Some(bits_per_sample),
        bitrate: sample_rate
            .get()
            .checked_mul(channels.get())
            .and_then(|r| r.checked_mul(u32::from(bits_per_sample.div_ceil(8)) * 8)),
        details: FormatDetails::Aiff(AiffDetails {
            aifc: &form_type == b"AIFC",
            compression,
        }),
    })
}

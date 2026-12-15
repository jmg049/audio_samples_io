//! [`AudioInfo`], what [`info`](fn@crate::info) and every reader report about a file, with
//! [`ChannelLayout`] and the per-format [`FormatDetails`].

use core::fmt::{Display, Formatter, Result as FmtResult};
use std::num::NonZeroU32;
use std::time::Duration;

use crate::format::{Codec, Format};
use crate::types::ValidatedSampleType;

/// The speakers a file's channels feed, as WAVE channel-mask bits.
///
/// Bit `n` set means speaker `n` of the WAVE list is present, and channels come in bit order:
/// front left, front right, front centre, LFE, back left, back right, front left of centre,
/// front right of centre, back centre, side left, side right, then the top speakers. Every format
/// this crate reads maps its own channel description onto this vocabulary, and decoders output
/// channels in this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChannelLayout(u32);

impl ChannelLayout {
    /// Front left.
    pub const FRONT_LEFT: u32 = 0x1;
    /// Front right.
    pub const FRONT_RIGHT: u32 = 0x2;
    /// Front centre.
    pub const FRONT_CENTER: u32 = 0x4;
    /// Low-frequency effects.
    pub const LFE: u32 = 0x8;
    /// Back left.
    pub const BACK_LEFT: u32 = 0x10;
    /// Back right.
    pub const BACK_RIGHT: u32 = 0x20;
    /// Front left of centre.
    pub const FRONT_LEFT_OF_CENTER: u32 = 0x40;
    /// Front right of centre.
    pub const FRONT_RIGHT_OF_CENTER: u32 = 0x80;
    /// Back centre.
    pub const BACK_CENTER: u32 = 0x100;
    /// Side left.
    pub const SIDE_LEFT: u32 = 0x200;
    /// Side right.
    pub const SIDE_RIGHT: u32 = 0x400;
    /// Top front left.
    pub const TOP_FRONT_LEFT: u32 = 0x1000;
    /// Top front right.
    pub const TOP_FRONT_RIGHT: u32 = 0x4000;

    /// One channel: front centre.
    pub const MONO: ChannelLayout = ChannelLayout(Self::FRONT_CENTER);
    /// Front left and right.
    pub const STEREO: ChannelLayout = ChannelLayout(Self::FRONT_LEFT | Self::FRONT_RIGHT);
    /// Front left, right and centre, LFE, back left and right.
    pub const SURROUND_5_1: ChannelLayout = ChannelLayout(0x3F);
    /// 5.1 with side left and right added.
    pub const SURROUND_7_1: ChannelLayout = ChannelLayout(0x63F);

    /// The layout of a channel mask.
    pub const fn from_mask(mask: u32) -> ChannelLayout {
        ChannelLayout(mask)
    }

    /// The channel-mask bits.
    pub const fn mask(self) -> u32 {
        self.0
    }

    /// The number of speakers in the layout.
    pub const fn channels(self) -> u32 {
        self.0.count_ones()
    }

    /// The usual layout for `channels` channels where one is defined: the default layouts of the
    /// WAVE, FLAC and Vorbis specifications for 1 to 8 channels.
    pub const fn default_for(channels: u32) -> Option<ChannelLayout> {
        Some(ChannelLayout(match channels {
            1 => Self::FRONT_CENTER,
            2 => 0x3,
            3 => 0x7,
            4 => 0x33,
            5 => 0x37,
            6 => 0x3F,
            7 => 0x70F,
            8 => 0x63F,
            _ => return None,
        }))
    }
}

/// What a file holds and how it is stored, found from its header without decoding samples.
///
/// Returned by [`info`](fn@crate::info) and by every reader's
/// [`AudioReader::info`](crate::AudioReader::info). Lengths a header leaves out are `None`, never
/// a sentinel.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AudioInfo {
    /// The container.
    pub format: Format,
    /// How the samples are coded inside it.
    pub codec: Codec,
    /// Frames per second.
    pub sample_rate: NonZeroU32,
    /// Channels in each frame.
    pub channels: NonZeroU32,
    /// The speakers the channels feed, where the file says or its format defines a default.
    pub channel_layout: Option<ChannelLayout>,
    /// Frames in the file, where the header gives them.
    pub frames: Option<u64>,
    /// The sample type reads produce without conversion.
    pub sample_type: ValidatedSampleType,
    /// Bits of precision stored per sample, for lossless codecs.
    pub bits_per_sample: Option<u16>,
    /// Average bit rate in bits per second, where it is known without decoding.
    pub bitrate: Option<u32>,
    /// What only one format has.
    pub details: FormatDetails,
}

impl AudioInfo {
    /// The playing time, where the length is known.
    pub fn duration(&self) -> Option<Duration> {
        self.frames
            .map(|f| Duration::from_secs_f64(f as f64 / f64::from(self.sample_rate.get())))
    }
}

impl Display for AudioInfo {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "{} {} | {} Hz, {} ch, {:?}",
            self.format, self.codec, self.sample_rate, self.channels, self.sample_type
        )?;
        if let Some(bits) = self.bits_per_sample {
            write!(f, ", {bits}-bit")?;
        }
        match self.duration() {
            Some(d) => write!(f, ", {:.2} s", d.as_secs_f64()),
            None => write!(f, ", length unknown"),
        }
    }
}

/// The part of [`AudioInfo`] that only one format has.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FormatDetails {
    /// WAV.
    Wav(WavDetails),
    /// FLAC.
    Flac(FlacDetails),
    /// AIFF and AIFF-C.
    Aiff(AiffDetails),
    /// Ogg Opus.
    Opus(OpusDetails),
    /// MP3 (MPEG audio).
    Mp3(Mp3Details),
    /// Ogg Vorbis.
    Vorbis(VorbisDetails),
    /// AAC, in MP4 or ADTS.
    Aac(AacDetails),
}

/// The WAV header fields beyond [`AudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct WavDetails {
    /// The `fmt ` format tag, or the subformat's for `WAVE_FORMAT_EXTENSIBLE`.
    pub format_tag: u16,
    /// Bytes per frame (per ADPCM block for ADPCM).
    pub block_align: u16,
    /// Whether the file is RF64 or BW64, with 64-bit sizes.
    pub rf64: bool,
}

/// The FLAC STREAMINFO fields beyond [`AudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FlacDetails {
    /// Smallest and largest block, in frames.
    pub block_size: (u16, u16),
    /// Smallest and largest coded frame in bytes; 0 where unknown.
    pub frame_size: (u32, u32),
    /// MD5 signature of the decoded samples, where the encoder stored one.
    pub md5: Option<[u8; 16]>,
}

/// The AIFF header fields beyond [`AudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AiffDetails {
    /// Whether the file is AIFF-C.
    pub aifc: bool,
    /// The AIFF-C compression type (`NONE`, `sowt`, `fl32`, `fl64`...); `NONE` for AIFF.
    pub compression: [u8; 4],
}

/// The Ogg Opus header fields beyond [`AudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpusDetails {
    /// Samples at 48 kHz the decoder discards at the start (the encoder's delay).
    pub pre_skip: u16,
    /// The rate the encoder was given, from `OpusHead`; 0 where unspecified.
    pub input_sample_rate: u32,
    /// Gain to apply on output, in Q7.8 dB.
    pub output_gain: i16,
    /// The channel mapping family.
    pub mapping_family: u8,
}

/// The MPEG audio version of an MP3 stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MpegVersion {
    /// MPEG-1: 32, 44.1 and 48 kHz.
    Mpeg1,
    /// MPEG-2 low sampling frequencies: 16, 22.05 and 24 kHz.
    Mpeg2,
    /// MPEG-2.5: 8, 11.025 and 12 kHz.
    Mpeg25,
}

/// The channel mode of an MP3 stream's first audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mp3ChannelMode {
    /// Two channels coded separately.
    Stereo,
    /// Two channels with mid/side or intensity stereo.
    JointStereo,
    /// Two independent mono channels.
    DualChannel,
    /// One channel.
    Mono,
}

/// The MP3 header fields beyond [`AudioInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Mp3Details {
    /// MPEG version.
    pub version: MpegVersion,
    /// Layer: 1, 2 or 3.
    pub layer: u8,
    /// Channel mode.
    pub mode: Mp3ChannelMode,
    /// Whether the bit rate varies from frame to frame (a Xing or VBRI header says so).
    pub vbr: bool,
    /// Samples the encoder added at the start, from the LAME tag or VBRI header.
    pub encoder_delay: Option<u32>,
    /// Samples the encoder added at the end, from the LAME tag.
    pub padding: Option<u32>,
    /// The LAME tag's encoder field, such as `LAME3.100`.
    pub encoder: Option<String>,
    /// Whether reads remove the encoder delay, the decoder delay and the padding, so that they
    /// give exactly the samples the encoder was given. True when the file records them and
    /// [`ReadOptions::gapless`](crate::ReadOptions::gapless) is left on.
    pub gapless: bool,
}

/// The Ogg Vorbis header fields beyond [`AudioInfo`], from the first link's headers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct VorbisDetails {
    /// The encoder's vendor string, from the comment header.
    pub vendor: String,
    /// The bit rates the identification header declares, in bits per second, where it gives them.
    pub nominal_bitrate: Option<u32>,
    /// The declared upper bit rate.
    pub maximum_bitrate: Option<u32>,
    /// The declared lower bit rate.
    pub minimum_bitrate: Option<u32>,
    /// The short and long block sizes, in samples.
    pub block_sizes: (u16, u16),
    /// Links in a chained stream: 1 for an ordinary file.
    pub links: u32,
}

/// The AAC stream's properties beyond [`AudioInfo`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AacDetails {
    /// Whether the stream is HE-AAC: AAC-LC at half the rate with spectral band replication (SBR),
    /// which reads apply.
    pub sbr: bool,
    /// Whether the stream is HE-AAC v2: one coded channel that parametric stereo makes into two.
    pub parametric_stereo: bool,
    /// Samples the encoder added at the start, where the file records them (MP4 only).
    pub encoder_delay: Option<u64>,
    /// Samples the encoder added at the end, where the file records them (MP4 only).
    pub padding: Option<u64>,
    /// Whether reads remove the encoder delay and padding, so that they give exactly the samples
    /// the encoder was given. True when the file records them and
    /// [`ReadOptions::gapless`](crate::ReadOptions::gapless) is left on.
    pub gapless: bool,
    /// Whether the MP4 file is fragmented.
    pub fragmented: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layouts_have_their_channel_counts() {
        for n in 1..=8 {
            assert_eq!(ChannelLayout::default_for(n).map(ChannelLayout::channels), Some(n));
        }
        assert_eq!(ChannelLayout::default_for(9), None);
        assert_eq!(ChannelLayout::default_for(2), Some(ChannelLayout::STEREO));
        assert_eq!(ChannelLayout::default_for(6), Some(ChannelLayout::SURROUND_5_1));
    }
}

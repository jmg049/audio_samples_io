#![deny(clippy::indexing_slicing)]
//! AAC in MP4 (`.m4a`, `.mp4`) and ADTS (`.aac`) files, through the `ruaac` codec.
//!
//! [`StreamedAacFile`] reads a file, or any `Read + Seek` source, a block at a time and seeks to
//! the exact frame. [`StreamedAacWriter`] encodes blocks of frames to any `Write + Seek`
//! destination. The top-level functions ([`read`](crate::read), [`write`](crate::write),
//! [`open_stream`](crate::open_stream) and the rest) use them for both containers.
//!
//! # Reading
//!
//! AAC-LC reads completely, with up to 93 channels. With the `he-aac` feature so do HE-AAC and
//! HE-AAC v2 (spectral band replication and parametric stereo), at their full rate and in stereo,
//! also where the file does not say that it is one of these; [`AacDetails::sbr`] and
//! [`AacDetails::parametric_stereo`] do. Without the feature they are
//! [`Error::Unsupported`](crate::Error::Unsupported), as AAC Main, LTP, SSR and the low-delay
//! profiles always are.
//!
//! AAC decodes to `f32`; a read as another type converts each sample with the scaling rules of
//! [`audio_samples::conversions`]. Channels come out in WAVE order, whatever order AAC codes them
//! in.
//!
//! MP4 files read from their sample tables, also when fragmented. The first audio track that
//! holds AAC is read; a video file's other tracks are skipped. Other codecs in MP4, ALAC among
//! them, are not supported yet.
//!
//! MP4 reads are gapless by default: the encoder delay and padding the file records (an edit list
//! and the track's duration, or iTunes' `iTunSMPB` tag) are removed, so a read gives exactly the
//! samples the encoder was given. [`ReadOptions::gapless(false)`](crate::ReadOptions::gapless)
//! gives every decoded sample instead. An edit list is used for where the audio starts and ends;
//! one that rearranges the track is not followed. **An ADTS file has nowhere to record the delay**,
//! so its reads start with the encoder's delay (1024 samples from this crate and ffmpeg) and end
//! with its padding, as in every other reader.
//!
//! An MP4 file's length comes from its tables. An ADTS file states none: [`info`](crate::info) and
//! whole-file reads list the frames from their headers first (no decoding), and a streamed reader
//! reports the length as unknown until it reaches the end.
//!
//! Seeks are sample-accurate. The samples after a seek equal those of a read from the start, except
//! in bands coded as noise (PNS, and the high band of HE-AAC), which hold different noise of the same
//! energy. An access unit that
//! fails to decode becomes silence, so later samples keep their positions.
//!
//! A whole-file read of a longer file decodes pieces of it on several threads (at most
//! [`thread_limit`](crate::thread_limit)). Each piece starts as a seek does, and the pieces are the
//! same on every machine, so the samples do not depend on the number of threads. HE-AAC decodes in
//! one piece, since its high band depends on everything before it.
//!
//! # Writing
//!
//! Writing takes audio at the AAC sample rates (7.35, 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48,
//! 64, 88.2 and 96 kHz) with one to six or eight channels; other audio is an error, never resampled
//! or downmixed. Channels are taken in WAVE order, for the layouts AAC defines:
//!
//! | Channels | Layout |
//! |---|---|
//! | 1 | centre |
//! | 2 | left, right |
//! | 3 | left, right, centre |
//! | 4 | left, right, centre, back centre |
//! | 5 | left, right, centre, back left, back right |
//! | 6 | left, right, centre, LFE, back left, back right |
//! | 8 | left, right, centre, LFE, back left, back right, left of centre, right of centre |
//!
//! An MP4 file records the encoder delay and the exact length, so a read of it gives back exactly
//! the frames written; [`write`](crate::write) puts the index before the audio, for playback while
//! downloading, and a streamed writer puts it after. Use MP4 unless something needs a bare ADTS
//! stream.
//!
//! [`WriteOptions::bitrate`](crate::WriteOptions::bitrate) chooses the rate: [`Bitrate::Constant`]
//! and [`Bitrate::Average`] hold the bit rate over a few frames, and [`Bitrate::Quality`] is the
//! codec's quality scale. The default is 64 kb/s for each channel, not counting the LFE, and half that
//! below 32 kHz.
//!
//! Tags are not read or written yet.
//!
//! [`AacDetails::sbr`]: crate::AacDetails::sbr
//! [`AacDetails::parametric_stereo`]: crate::AacDetails::parametric_stereo

mod adts;
pub(crate) mod backend;
mod demux;
mod mux;
pub mod streaming;
pub mod writer;

use ruaac::{AacEncoder, ChannelPosition, EncoderOptions};
pub use streaming::StreamedAacFile;
pub use writer::StreamedAacWriter;

use crate::error::{Error, Malformed, Result, Unsupported};
use crate::format::{Codec, Format};
use crate::info::ChannelLayout;
use crate::options::{Bitrate, WriteOptions};

/// The sample rates AAC carries, in Hz.
pub const AAC_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350,
];

/// Samples per channel in one AAC-LC access unit.
pub(crate) const UNIT_FRAMES: usize = ruaac::FRAME_LENGTH;

/// One access unit's place in the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unit {
    pub(crate) offset: u64,
    pub(crate) len: u32,
}

/// The WAVE channel-mask bit of a speaker position, where it has one.
const fn mask_bit(position: ChannelPosition) -> Option<u32> {
    Some(match position {
        ChannelPosition::FrontLeft => ChannelLayout::FRONT_LEFT,
        ChannelPosition::FrontRight => ChannelLayout::FRONT_RIGHT,
        ChannelPosition::FrontCenter => ChannelLayout::FRONT_CENTER,
        ChannelPosition::Lfe => ChannelLayout::LFE,
        ChannelPosition::BackLeft => ChannelLayout::BACK_LEFT,
        ChannelPosition::BackRight => ChannelLayout::BACK_RIGHT,
        ChannelPosition::FrontLeftOfCenter => ChannelLayout::FRONT_LEFT_OF_CENTER,
        ChannelPosition::FrontRightOfCenter => ChannelLayout::FRONT_RIGHT_OF_CENTER,
        ChannelPosition::BackCenter => ChannelLayout::BACK_CENTER,
        ChannelPosition::SideLeft => ChannelLayout::SIDE_LEFT,
        ChannelPosition::SideRight => ChannelLayout::SIDE_RIGHT,
        ChannelPosition::TopFrontLeft => ChannelLayout::TOP_FRONT_LEFT,
        ChannelPosition::TopFrontRight => ChannelLayout::TOP_FRONT_RIGHT,
        _ => return None,
    })
}

/// The codec's channel for each channel of audio in WAVE order, and the layout when every channel
/// has a speaker of its own. Channels whose speaker is not stated follow the rest, in the codec's
/// order.
fn wave_order(positions: &[ChannelPosition]) -> (Vec<usize>, Option<ChannelLayout>) {
    let mut order: Vec<usize> = (0..positions.len()).collect();
    let bit = |c: usize| positions.get(c).copied().and_then(mask_bit);
    order.sort_by_key(|&c| bit(c).unwrap_or(u32::MAX));
    let mask = positions
        .iter()
        .try_fold(0u32, |mask, &p| mask_bit(p).filter(|b| mask & b == 0).map(|b| mask | b));
    (order, mask.map(ChannelLayout::from_mask))
}

/// An encoder for `channels` channels at `rate` Hz with the settings of `opts`, checked.
pub(crate) fn new_encoder(opts: &WriteOptions, format: Format, rate: u32, channels: u32) -> Result<AacEncoder> {
    opts.check_codec(format, &[Codec::Aac])?;
    if !AAC_SAMPLE_RATES.contains(&rate) {
        return Err(Error::unsupported(
            Some(format),
            format!(
                "AAC carries audio at 7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, \
                 88200 or 96000 Hz and this audio is {rate} Hz; resample it to one of those rates first"
            ),
        ));
    }
    if !matches!(channels, 1..=6 | 8) {
        return Err(Error::unsupported(
            Some(format),
            format!("AAC is written with 1 to 6 or 8 channels; this audio has {channels}"),
        ));
    }
    let options = EncoderOptions::new(rate, channels as usize);
    let options = match opts.get_bitrate() {
        None => {
            // The LFE needs next to nothing.
            let full = if channels >= 6 { channels - 1 } else { channels };
            options.bitrate(full * if rate < 32_000 { 32_000 } else { 64_000 })
        },
        Some(Bitrate::Constant(bps) | Bitrate::Average(bps)) => options.bitrate(bps),
        Some(Bitrate::Quality(q)) => {
            if !(0.0..=1.0).contains(&q) {
                return Err(Error::invalid_input(format!("quality {q} is not in 0 to 1")));
            }
            options.quality(1 + (9.0 * q).round() as u8)
        },
    };
    AacEncoder::new(&options).map_err(|e| match e {
        ruaac::EncodeError::InvalidBitrate => {
            // 200 to 6144 bits for each channel in an access unit of 1024 samples.
            let per_unit = |bits: u64| bits * u64::from(channels) * u64::from(rate) / UNIT_FRAMES as u64;
            Error::invalid_input(format!(
                "AAC with {channels} channels at {rate} Hz takes about {} to {} bits/s",
                per_unit(200),
                per_unit(6144)
            ))
        },
        e => encode_error(e, format),
    })
}

/// An encoding error from `ruaac`.
pub(crate) fn encode_error(error: ruaac::EncodeError, format: Format) -> Error {
    Error::Unsupported(Box::new(Unsupported {
        format: Some(format),
        what: format!("AAC encoder: {error}").into(),
        source: Some(Box::new(error)),
    }))
}

/// A configuration error from `ruaac`: a stream it does not decode, or a broken description.
pub(crate) fn config_error(error: ruaac::ConfigError, format: Format) -> Error {
    let what = format!("AAC configuration: {error}").into();
    if matches!(error, ruaac::ConfigError::Unsupported(_)) {
        Error::Unsupported(Box::new(Unsupported {
            format: Some(format),
            what,
            source: Some(Box::new(error)),
        }))
    } else {
        Error::Malformed(Box::new(Malformed {
            format: Some(format),
            offset: None,
            what,
            source: Some(Box::new(error)),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_map_to_wave_order() {
        let order = |configuration: u8| {
            let config = ruaac::AudioSpecificConfig::lc(48_000, configuration).unwrap();
            let (order, layout) = wave_order(config.channel_layout());
            (order, layout.unwrap().mask())
        };
        assert_eq!(order(1), (vec![0], 0x4));
        assert_eq!(order(2), (vec![0, 1], 0x3));
        assert_eq!(order(3), (vec![1, 2, 0], 0x7));
        assert_eq!(order(4), (vec![1, 2, 0, 3], 0x107));
        assert_eq!(order(5), (vec![1, 2, 0, 3, 4], 0x37));
        // Centre, left, right, back left, back right, LFE.
        assert_eq!(order(6), (vec![1, 2, 0, 5, 3, 4], 0x3F));
        assert_eq!(order(7), (vec![3, 4, 0, 7, 5, 6, 1, 2], 0xFF));
        assert_eq!(order(12), (vec![1, 2, 0, 7, 5, 6, 3, 4], 0x63F));
        assert_eq!(order(14), (vec![1, 2, 0, 5, 3, 4, 6, 7], 0x503F));
    }

    #[test]
    fn options_are_checked() {
        let new = |opts: WriteOptions, rate, channels| new_encoder(&opts, Format::Mp4, rate, channels).map(|_| ());
        assert!(new(WriteOptions::new(), 44_100, 2).is_ok());
        // The default bit rate is one the format can carry at every rate.
        for rate in AAC_SAMPLE_RATES {
            for channels in [1, 2, 3, 4, 5, 6, 8] {
                assert!(new(WriteOptions::new(), rate, channels).is_ok(), "{rate} {channels}");
            }
        }
        assert!(new(WriteOptions::new(), 44_101, 2).is_err());
        assert!(new(WriteOptions::new(), 44_100, 7).is_err());
        assert!(new(WriteOptions::new(), 44_100, 0).is_err());
        assert!(new(WriteOptions::new().codec(Codec::Aac), 44_100, 2).is_ok());
        assert!(new(WriteOptions::new().codec(Codec::Alac), 44_100, 2).is_err());
        for q in [0.0, 0.5, 1.0] {
            assert!(new(WriteOptions::new().bitrate(Bitrate::Quality(q)), 44_100, 2).is_ok());
        }
        for b in [
            Bitrate::Quality(1.1),
            Bitrate::Quality(f32::NAN),
            Bitrate::Constant(1000),
            Bitrate::Constant(u32::MAX),
        ] {
            assert!(new(WriteOptions::new().bitrate(b), 44_100, 2).is_err(), "{b:?}");
        }
    }
}

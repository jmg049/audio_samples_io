#![deny(clippy::indexing_slicing)]
//! MP3 files (MPEG audio Layers I, II and III), through the `rump3` codec.
//!
//! [`StreamedMp3File`] reads a file, or any `Read + Seek` source, a block at a time and seeks to
//! the exact frame. [`StreamedMp3Writer`] encodes blocks of frames to any `Write + Seek`
//! destination. The top-level functions ([`read`](crate::read), [`write`](crate::write),
//! [`open_stream`](crate::open_stream) and the rest) use them for `.mp3` files.
//!
//! # Reading
//!
//! MPEG-1, MPEG-2 and MPEG-2.5 streams of Layers I, II and III read, including free-format
//! streams. ID3v2 tags at the start and ID3v1, APEv2, Lyrics3 and appended ID3v2 tags at the end
//! are skipped; garbage between frames is skipped as decoders do. MP3 decodes to `f32`; a read as
//! another type converts each sample with the scaling rules of [`audio_samples::conversions`].
//!
//! Reads are gapless by default: when the file records the encoder delay and padding (a LAME or
//! VBRI header, as LAME, ffmpeg and this crate write), they are removed together with the
//! decoder's delay of 529 samples, so a read gives exactly the samples the encoder was given,
//! as ffmpeg and soundfile do. [`ReadOptions::gapless(false)`](crate::ReadOptions::gapless) gives
//! every decoded sample instead.
//!
//! The length comes from the Xing, Info or VBRI header when the file has one, so
//! [`info`](crate::info) reads only the start and end of the file. Without such a header,
//! `info` and whole-file reads list the frames from their headers first (no decoding), and a
//! streamed reader reports the length as unknown until it reaches the end.
//!
//! Seeks are sample-accurate: the reader finds the frame holding the target, decodes the frames
//! before it that the bit reservoir and the filterbank need, and discards up to the target, so
//! the samples after a seek equal those of a read from the start, bit for bit. A streamed reader
//! keeps a 16-byte index entry for each frame it has passed, so a seek back costs no scan.
//!
//! A whole-file read of a file of 512 KiB or more decodes on several threads (at most
//! [`thread_limit`](crate::thread_limit)), each starting a run of frames with the frames before it
//! that the decoder needs, so the samples equal those of a decode on one thread, bit for bit.
//!
//! A frame that fails to decode becomes silence, so later samples keep their positions. A
//! stereo stream with mono frames gives each mono frame on both channels; a mono stream that
//! turns stereo, or a stream that changes sample rate, is an error rather than a remix.
//!
//! # Writing
//!
//! Writing takes audio at the nine MPEG sample rates (8, 11.025, 12, 16, 22.05, 24, 32, 44.1 and
//! 48 kHz) with one or two channels; other audio is an error, never resampled or downmixed. The
//! encoder writes Layer III with an Info or Xing frame and a LAME tag (frame count, byte count,
//! seek table, encoder delay and padding), so a read of the file, by this crate, ffmpeg or
//! mpg123, gives back exactly the frames written. A destination that cannot seek gets a valid
//! file without the Info frame, and readers then return the encoder delay and padding too, as
//! with ffmpeg's own MP3 output to a pipe. [`write_to`](crate::write_to) gathers the encoded file
//! in memory first, so its output always has the Info frame.
//!
//! [`WriteOptions::bitrate`](crate::WriteOptions::bitrate) chooses the rate:
//! [`Bitrate::Constant`] takes the MPEG bit rate nearest the one asked
//! for, [`Bitrate::Average`] is average bit rate, and
//! [`Bitrate::Quality`] is VBR on LAME's `-V` scale (quality 1.0 is
//! `-V 0`, 0.0 is `-V 9`). The default is 128 kb/s constant for stereo and 64 kb/s for mono at
//! 32 kHz and above, half that below. [`WriteOptions::complexity`](crate::WriteOptions::complexity)
//! sets the encoder's effort, 0 to 10 (default 5).
//!
//! Tags (ID3) are not read or written yet.

pub(crate) mod backend;
mod source;
pub mod streaming;
pub mod writer;

pub use streaming::StreamedMp3File;
pub use writer::StreamedMp3Writer;

use crate::error::Error;
use crate::format::{Codec, Format};
use crate::options::{Bitrate, WriteOptions};

/// The sample rates MP3 carries, in Hz.
pub const MP3_SAMPLE_RATES: [u32; 9] = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000];

/// Layer III bit rates in kb/s for MPEG-1 (32, 44.1 and 48 kHz).
const RATES_MPEG1: [u32; 14] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];

/// Layer III bit rates in kb/s for MPEG-2 and 2.5 (48 kHz and below 32 kHz).
const RATES_LSF: [u32; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// An error unless `rate` and `channels` are what MP3 can carry.
pub(crate) fn check_layout(rate: u32, channels: u32) -> crate::error::Result<()> {
    if !MP3_SAMPLE_RATES.contains(&rate) {
        return Err(Error::unsupported(
            Some(Format::Mp3),
            format!(
                "MP3 carries audio at 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 or 48000 Hz and this \
                 audio is {rate} Hz; resample it to one of those rates first"
            ),
        ));
    }
    if !(1..=2).contains(&channels) {
        return Err(Error::unsupported(
            Some(Format::Mp3),
            format!("MP3 carries one or two channels; this audio has {channels}"),
        ));
    }
    Ok(())
}

/// The encoder settings `opts` asks for, for audio at `rate`, checked.
pub(crate) fn encoder_options(opts: &WriteOptions, rate: u32) -> crate::error::Result<rump3::EncoderOptions> {
    opts.check_codec(Format::Mp3, &[Codec::Mp3])?;
    let rates = if rate < 32_000 { &RATES_LSF } else { &RATES_MPEG1 };
    let (lo, hi) = (
        rates.first().copied().unwrap_or(8),
        rates.last().copied().unwrap_or(320),
    );
    let in_range = |bps: u32| -> crate::error::Result<u32> {
        let kbps = bps.saturating_add(500) / 1000;
        if kbps < lo || kbps > hi {
            return Err(Error::invalid_input(format!(
                "MP3 at {rate} Hz takes {lo} to {hi} kb/s, not {bps} bits/s"
            )));
        }
        Ok(kbps)
    };
    let bitrate = match opts.get_bitrate() {
        None => None,
        Some(Bitrate::Constant(bps)) => {
            let kbps = in_range(bps)?;
            // The nearest rate of the standard's table; a tie takes the higher.
            let nearest = rates
                .iter()
                .copied()
                .min_by_key(|&r| (r.abs_diff(kbps), u32::MAX - r))
                .unwrap_or(kbps);
            Some(rump3::BitrateMode::Cbr(nearest))
        },
        Some(Bitrate::Average(bps)) => Some(rump3::BitrateMode::Abr(in_range(bps)?)),
        Some(Bitrate::Quality(q)) => {
            if !(0.0..=1.0).contains(&q) {
                return Err(Error::invalid_input(format!("quality {q} is not in 0 to 1")));
            }
            Some(rump3::BitrateMode::Vbr((9.0 * (1.0 - q)).round() as u8))
        },
    };
    let complexity = match opts.get_complexity() {
        None => rump3::EncoderOptions::default().complexity,
        Some(c @ 0..=10) => c,
        Some(c) => {
            return Err(Error::invalid_input(format!(
                "MP3 complexity {c} is not in 0 to 10"
            )));
        },
    };
    Ok(rump3::EncoderOptions {
        bitrate,
        complexity,
        ..rump3::EncoderOptions::default()
    })
}

/// An encoding error from `rump3`.
pub(crate) fn encode_error(error: rump3::EncodeError) -> Error {
    Error::Unsupported(Box::new(crate::error::Unsupported {
        format: Some(Format::Mp3),
        what: format!("MP3 encoder: {error}").into(),
        source: Some(Box::new(error)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_rates_map_onto_the_standard_tables() {
        let mode = |b: Bitrate, rate: u32| encoder_options(&WriteOptions::new().bitrate(b), rate).map(|o| o.bitrate);
        use rump3::BitrateMode::{Abr, Cbr, Vbr};
        assert_eq!(mode(Bitrate::Constant(128_000), 44_100).unwrap(), Some(Cbr(128)));
        assert_eq!(mode(Bitrate::Constant(100_000), 44_100).unwrap(), Some(Cbr(96)));
        assert_eq!(mode(Bitrate::Constant(104_000), 44_100).unwrap(), Some(Cbr(112)));
        assert_eq!(mode(Bitrate::Constant(150_000), 16_000).unwrap(), Some(Cbr(144)));
        assert!(mode(Bitrate::Constant(320_000), 16_000).is_err());
        assert!(mode(Bitrate::Constant(8_000), 44_100).is_err());
        assert!(mode(Bitrate::Constant(u32::MAX), 44_100).is_err());
        assert_eq!(mode(Bitrate::Average(150_000), 48_000).unwrap(), Some(Abr(150)));
        assert_eq!(mode(Bitrate::Quality(1.0), 44_100).unwrap(), Some(Vbr(0)));
        assert_eq!(mode(Bitrate::Quality(0.0), 44_100).unwrap(), Some(Vbr(9)));
        assert_eq!(mode(Bitrate::Quality(0.5), 44_100).unwrap(), Some(Vbr(5)));
        assert!(mode(Bitrate::Quality(1.5), 44_100).is_err());
        assert!(encoder_options(&WriteOptions::new().complexity(11), 44_100).is_err());
        assert!(encoder_options(&WriteOptions::new().codec(Codec::Opus), 44_100).is_err());
        assert_eq!(encoder_options(&WriteOptions::new(), 44_100).unwrap().bitrate, None);
    }

    #[test]
    fn layouts_mp3_cannot_carry_are_refused() {
        assert!(check_layout(44_100, 2).is_ok());
        assert!(check_layout(8_000, 1).is_ok());
        assert!(check_layout(96_000, 2).is_err());
        assert!(check_layout(44_100, 3).is_err());
    }
}

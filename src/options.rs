//! [`ReadOptions`] and [`WriteOptions`]: the settings of every read and write, for every format.
//!
//! Both are builders: start from `default()` (or `new()`), set what you need, and pass the
//! options by reference. Each setting applies to the formats it names and is ignored by the rest,
//! so one options value can be reused across formats. Settings are checked once, when the read
//! or write starts.

use core::ops::{Bound, RangeBounds};

use crate::format::{Codec, Format};

/// How to read a file: [`read_with`](crate::read_with), [`read_from`](crate::read_from),
/// [`open_stream_with`](crate::open_stream_with) and [`info_with`](crate::info_with) take it.
///
/// ```no_run
/// use audio_samples::AudioSamples;
/// use audio_samples_io::{Format, ReadOptions};
///
/// // Two seconds from the one-second mark of a 48 kHz file, as librosa's `offset` and
/// // `duration` or soundfile's `start` and `stop` would.
/// let opts = ReadOptions::new().frames(48_000..144_000);
/// let clip: AudioSamples<'static, f32> = audio_samples_io::read_with("speech.flac", &opts)?;
///
/// // A file whose name says nothing, read as FLAC without looking at its first bytes.
/// let opts = ReadOptions::new().format(Format::Flac);
/// let audio: AudioSamples<'static, i16> = audio_samples_io::read_with("upload.bin", &opts)?;
/// # Ok::<(), audio_samples_io::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadOptions {
    format: Option<Format>,
    start: u64,
    end: Option<u64>,
    opus_rate: Option<u32>,
    raw_output: bool,
}

impl ReadOptions {
    /// The default options: the format found from the file's first bytes, every frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read the file as `format`, whatever its first bytes or name say.
    #[must_use]
    pub fn format(mut self, format: Format) -> Self {
        self.format = Some(format);
        self
    }

    /// Read only the frames in `range` (frame indices from 0, end exclusive), as the same slice
    /// of a full read would give them. An end past the file's end reads to the end; a start at
    /// or past the end is an [`Error::InvalidInput`](crate::Error::InvalidInput). The reader seeks
    /// to the start and decodes only what it needs.
    #[must_use]
    pub fn frames<R: RangeBounds<u64>>(mut self, range: R) -> Self {
        self.start = match range.start_bound() {
            Bound::Included(&s) => s,
            Bound::Excluded(&s) => s.saturating_add(1),
            Bound::Unbounded => 0,
        };
        self.end = match range.end_bound() {
            Bound::Included(&e) => Some(e.saturating_add(1)),
            Bound::Excluded(&e) => Some(e),
            Bound::Unbounded => None,
        };
        self
    }

    /// Ogg Opus: decode at `hz` (8000, 12000, 16000, 24000 or 48000) instead of the rate the file
    /// was written at.
    #[must_use]
    pub fn opus_rate(mut self, hz: u32) -> Self {
        self.opus_rate = Some(hz);
        self
    }

    /// MP3 and MP4: whether to remove the encoder delay and padding the file records (default `true`),
    /// so that a read gives exactly the samples the encoder was given, as ffmpeg and soundfile
    /// do. `false` gives every sample the decoder produces, including the decoder's own delay.
    /// Files that record no delay, ADTS among them, are read whole either way. Ogg Vorbis is always trimmed to its
    /// granule positions, which are part of the Vorbis mapping rather than optional metadata.
    #[must_use]
    pub fn gapless(mut self, gapless: bool) -> Self {
        self.raw_output = !gapless;
        self
    }

    pub(crate) const fn forced_format(&self) -> Option<Format> {
        self.format
    }

    #[cfg_attr(not(any(feature = "mp3", feature = "aac")), allow(dead_code))]
    pub(crate) const fn is_gapless(&self) -> bool {
        !self.raw_output
    }

    /// The frame range, or `None` for the whole file.
    pub(crate) const fn range(&self) -> Option<(u64, Option<u64>)> {
        if self.start == 0 && self.end.is_none() {
            None
        } else {
            Some((self.start, self.end))
        }
    }

    #[cfg_attr(not(feature = "opus"), allow(dead_code))]
    pub(crate) const fn opus_decode_rate(&self) -> Option<u32> {
        self.opus_rate
    }
}

/// How samples are stored in a PCM or lossless file: [`WriteOptions::encoding`].
///
/// Each container takes the encodings it can hold: WAV and AIFF all of them, FLAC 16 and 24
/// bits. Another is an [`Error::Unsupported`](crate::Error::Unsupported) that names what the
/// format takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Encoding {
    /// 8-bit unsigned PCM.
    Pcm8,
    /// 16-bit PCM.
    Pcm16,
    /// 24-bit PCM.
    Pcm24,
    /// 32-bit PCM.
    Pcm32,
    /// 32-bit float.
    Float32,
    /// 64-bit float.
    Float64,
}

impl Encoding {
    /// The encoding that stores samples of `sample_type` as they are.
    pub const fn of(sample_type: crate::ValidatedSampleType) -> Encoding {
        use crate::ValidatedSampleType as V;
        match sample_type {
            V::U8 => Encoding::Pcm8,
            V::I16 => Encoding::Pcm16,
            V::I24 => Encoding::Pcm24,
            V::I32 => Encoding::Pcm32,
            V::F32 => Encoding::Float32,
            V::F64 => Encoding::Float64,
        }
    }

    /// The sample type this encoding stores.
    pub const fn sample_type(self) -> crate::ValidatedSampleType {
        use crate::ValidatedSampleType as V;
        match self {
            Encoding::Pcm8 => V::U8,
            Encoding::Pcm16 => V::I16,
            Encoding::Pcm24 => V::I24,
            Encoding::Pcm32 => V::I32,
            Encoding::Float32 => V::F32,
            Encoding::Float64 => V::F64,
        }
    }
}

/// How a lossy encoder spends bits: [`WriteOptions::bitrate`].
///
/// One shape for every lossy codec. Each codec maps it onto its own controls; a codec without a
/// mode uses the nearest it has, as the table says.
///
/// | | Opus | MP3 | Vorbis | AAC |
/// |---|---|---|---|---|
/// | `Constant(b)` | `b` bits/s | the MPEG bit rate nearest `b` (32 to 320 kb/s at 32 to 48 kHz, 8 to 160 kb/s below) | average `b` bits/s with `b` as a hard ceiling | constant bit rate `b` |
/// | `Average(b)` | `b` bits/s | average bit rate `b`, in the same range | average `b` bits/s | as `Constant` |
/// | `Quality(q)` | 16 kb/s per channel at `q = 0` to 160 kb/s per channel at `q = 1`, linearly | VBR quality `round(9 (1 - q))` on LAME's `-V` scale: `q = 1` is `-V 0`, `q = 0` is `-V 9` | quality `-1 + 11 q` on the `oggenc -q` scale: `q = 0` is -1, `q = 1` is 10 | quality `round(1 + 9 q)` on ruaac's scale of 1 to 10, about 60 to 350 kb/s for stereo music |
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Bitrate {
    /// A constant bit rate, in bits per second.
    Constant(u32),
    /// An average bit rate, in bits per second: the rate varies, the average stays near it.
    Average(u32),
    /// A variable bit rate at a quality from 0.0 (smallest file) to 1.0 (best quality).
    Quality(f32),
}

/// How to write a file: [`write_with`](crate::write_with), [`write_to`](crate::write_to),
/// [`create_stream_with`](crate::create_stream_with) and [`create_stream_to`](crate::create_stream_to)
/// take it.
///
/// ```no_run
/// use audio_samples::{sample_rate, sine_wave};
/// use audio_samples_io::{Bitrate, Encoding, WriteOptions};
/// use std::time::Duration;
///
/// let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(48_000), 0.5)?;
///
/// // A 16-bit FLAC file of float audio, at the strongest compression.
/// let opts = WriteOptions::new().encoding(Encoding::Pcm16).flac_level(8);
/// audio_samples_io::write_with("tone.flac", &tone, &opts)?;
///
/// // Opus at 96 kb/s.
/// let opts = WriteOptions::new().bitrate(Bitrate::Constant(96_000));
/// audio_samples_io::write_with("tone.opus", &tone, &opts)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct WriteOptions {
    format: Option<Format>,
    codec: Option<Codec>,
    encoding: Option<Encoding>,
    bitrate: Option<Bitrate>,
    complexity: Option<u8>,
    flac_level: Option<u8>,
    flac_md5: bool,
    wav_metadata: Option<crate::wav::WavMetadata>,
    buffer_bytes: usize,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            format: None,
            codec: None,
            encoding: None,
            bitrate: None,
            complexity: None,
            flac_level: None,
            flac_md5: true,
            wav_metadata: None,
            buffer_bytes: crate::types::DEFAULT_WRITE_BUF_CAPACITY,
        }
    }
}

impl WriteOptions {
    /// The default options: the format from the path's extension, samples stored in the audio's
    /// own type (FLAC: 16 bits for `i16` audio, 24 bits otherwise), each codec's default rate
    /// and effort.
    pub fn new() -> Self {
        Self::default()
    }

    /// Write `format`, whatever the path's extension says. Needed by
    /// [`write_to`](crate::write_to), which has no path.
    #[must_use]
    pub fn format(mut self, format: Format) -> Self {
        self.format = Some(format);
        self
    }

    /// The codec, for containers that hold more than one. Ogg writes Opus unless another codec
    /// is named here.
    #[must_use]
    pub fn codec(mut self, codec: Codec) -> Self {
        self.codec = Some(codec);
        self
    }

    /// How PCM and lossless formats store samples; samples are converted block by block as they
    /// are written, with no copy of the signal. The default stores the audio's own type.
    #[must_use]
    pub fn encoding(mut self, encoding: Encoding) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Lossy codecs: the bit rate or quality. Opus defaults to 64 kb/s, MP3 to 128 kb/s
    /// constant (64 kb/s for mono, half these below 32 kHz), Vorbis to quality 5, and AAC to
    /// 64 kb/s for each channel (half that below 32 kHz).
    #[must_use]
    pub fn bitrate(mut self, bitrate: Bitrate) -> Self {
        self.bitrate = Some(bitrate);
        self
    }

    /// Lossy encoders with an effort setting (MP3, Vorbis): 0 (fastest) to 10 (best). Both
    /// default to 5; above 5 MP3's output does not change, and Vorbis tries every residue
    /// classification from 5 up. Formats without the setting ignore it.
    #[must_use]
    pub fn complexity(mut self, complexity: u8) -> Self {
        self.complexity = Some(complexity);
        self
    }

    /// FLAC: the compression level, 0 (fastest) to 8 (smallest). The default is 0, as
    /// `CompressionLevel::default()`: writes are fastest, and the file is larger than at higher
    /// levels.
    #[must_use]
    pub fn flac_level(mut self, level: u8) -> Self {
        self.flac_level = Some(level);
        self
    }

    /// FLAC: whether to store the MD5 signature of the audio (default `true`). Without it,
    /// encoding takes less time and decoders cannot verify the file.
    #[must_use]
    pub fn flac_md5(mut self, md5: bool) -> Self {
        self.flac_md5 = md5;
        self
    }

    /// WAV: tags and cue points to write after the samples.
    #[must_use]
    pub fn wav_metadata(mut self, metadata: crate::wav::WavMetadata) -> Self {
        self.wav_metadata = Some(metadata);
        self
    }

    /// Size of the write buffer in bytes. The default holds a file's header; samples go to the
    /// destination directly where their memory already has the file's layout, and otherwise in
    /// tiles of a few KiB. A larger buffer helps a destination where each write call is costly.
    #[must_use]
    pub fn buffer_bytes(mut self, bytes: usize) -> Self {
        self.buffer_bytes = bytes;
        self
    }

    pub(crate) const fn forced_format(&self) -> Option<Format> {
        self.format
    }

    #[cfg_attr(not(feature = "opus"), allow(dead_code))]
    pub(crate) const fn get_codec(&self) -> Option<Codec> {
        self.codec
    }

    /// An error when the options name a codec `format` does not write here; `writes` lists
    /// those it does.
    pub(crate) fn check_codec(&self, format: Format, writes: &[Codec]) -> crate::error::Result<()> {
        match self.codec {
            Some(codec) if !writes.contains(&codec) => Err(crate::Error::unsupported(
                Some(format),
                format!("{format} files are not written with {codec} here"),
            )),
            _ => Ok(()),
        }
    }

    pub(crate) const fn get_encoding(&self) -> Option<Encoding> {
        self.encoding
    }

    #[cfg_attr(
        not(any(feature = "opus", feature = "mp3", feature = "vorbis", feature = "aac")),
        allow(dead_code)
    )]
    pub(crate) const fn get_bitrate(&self) -> Option<Bitrate> {
        self.bitrate
    }

    #[cfg_attr(not(any(feature = "mp3", feature = "vorbis")), allow(dead_code))]
    pub(crate) const fn get_complexity(&self) -> Option<u8> {
        self.complexity
    }

    /// The FLAC level, checked.
    pub(crate) fn get_flac_level(&self) -> crate::error::Result<crate::flac::CompressionLevel> {
        match self.flac_level {
            None => Ok(crate::flac::CompressionLevel::default()),
            Some(level @ 0..=8) => Ok(crate::flac::CompressionLevel::new(level)),
            Some(level) => Err(crate::Error::invalid_input(format!(
                "FLAC level {level} is not in 0 to 8"
            ))),
        }
    }

    pub(crate) const fn get_flac_md5(&self) -> bool {
        self.flac_md5
    }

    pub(crate) fn get_wav_metadata(&self) -> Option<&crate::wav::WavMetadata> {
        self.wav_metadata.as_ref()
    }

    pub(crate) const fn get_buffer_bytes(&self) -> usize {
        self.buffer_bytes
    }
}

/// `with_encoding!(encoding, U => body)` runs `body` with `U` naming the sample type `encoding`
/// stores, so that a write picks its monomorphised writer once, before any sample is converted.
macro_rules! with_encoding {
    ($encoding:expr, $U:ident => $body:expr) => {
        match $encoding {
            $crate::options::Encoding::Pcm8 => {
                type $U = u8;
                $body
            },
            $crate::options::Encoding::Pcm16 => {
                type $U = i16;
                $body
            },
            $crate::options::Encoding::Pcm24 => {
                type $U = audio_samples::I24;
                $body
            },
            $crate::options::Encoding::Pcm32 => {
                type $U = i32;
                $body
            },
            $crate::options::Encoding::Float32 => {
                type $U = f32;
                $body
            },
            $crate::options::Encoding::Float64 => {
                type $U = f64;
                $body
            },
        }
    };
}

pub(crate) use with_encoding;

/// The encoding `opts` names, or the one that stores `T` as it is.
pub(crate) fn encoding_for<T: audio_samples::traits::StandardSample>(
    opts: &WriteOptions,
) -> crate::error::Result<Encoding> {
    match opts.get_encoding() {
        Some(e) => Ok(e),
        None => crate::ValidatedSampleType::try_from(T::SAMPLE_TYPE).map(Encoding::of),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_ranges_resolve_every_bound() {
        assert_eq!(ReadOptions::new().range(), None);
        assert_eq!(ReadOptions::new().frames(..).range(), None);
        assert_eq!(ReadOptions::new().frames(10..20).range(), Some((10, Some(20))));
        assert_eq!(ReadOptions::new().frames(10..=20).range(), Some((10, Some(21))));
        assert_eq!(ReadOptions::new().frames(10..).range(), Some((10, None)));
        assert_eq!(ReadOptions::new().frames(..5).range(), Some((0, Some(5))));
    }

    #[test]
    fn encodings_round_trip_sample_types() {
        use crate::ValidatedSampleType as V;
        for t in [V::U8, V::I16, V::I24, V::I32, V::F32, V::F64] {
            assert_eq!(Encoding::of(t).sample_type(), t);
        }
    }
}

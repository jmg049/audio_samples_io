#![deny(clippy::indexing_slicing)]

//! [`Format`], the container a file uses, and [`Codec`], how its samples are coded inside it.
//!
//! The two are separate questions: an Ogg file can hold Opus, Vorbis or FLAC, an MP4 file AAC or
//! ALAC, and a WAV file PCM, float, A-law, mu-law or ADPCM. [`AudioInfo`](crate::AudioInfo) reports
//! both.

use core::fmt::{Display, Formatter, Result as FmtResult};
use core::str::FromStr;
use std::path::Path;

/// A container format.
///
/// [`Format::detect`] finds it from a file's first bytes and [`Format::from_extension`] from a
/// file name. Which formats this build reads and writes is listed in the crate documentation; a
/// format listed here but not built in gives an error that names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// RIFF WAVE, including RF64 and BW64 (`.wav`).
    Wav,
    /// Sony Wave64 (`.w64`).
    W64,
    /// AIFF and AIFF-C (`.aiff`, `.aif`, `.aifc`).
    Aiff,
    /// Apple Core Audio Format (`.caf`).
    Caf,
    /// Sun/NeXT audio (`.au`, `.snd`).
    Au,
    /// Native FLAC (`.flac`).
    Flac,
    /// Ogg, holding Opus, Vorbis or FLAC (`.ogg`, `.oga`, `.opus`).
    Ogg,
    /// MPEG audio, Layer I, II or III (`.mp3`, `.mp2`).
    Mp3,
    /// MPEG-4 / ISO base media (`.m4a`, `.mp4`).
    Mp4,
    /// AAC in ADTS frames (`.aac`).
    Adts,
    /// Matroska and WebM (`.mka`, `.webm`).
    Matroska,
    /// WavPack (`.wv`).
    WavPack,
    /// NIST SPHERE (`.sph`, `.nist`).
    Sphere,
    /// Headerless samples (`.raw`, `.pcm`); never detected from contents.
    Raw,
}

impl Format {
    /// Bytes [`Format::detect`] needs to tell every format it knows from contents.
    pub const MAGIC_LEN: usize = 36;

    /// The format of a file from its first bytes, or `None` when they match no known signature.
    /// Pass at least [`Format::MAGIC_LEN`] bytes when the file has them.
    ///
    /// | Signature | Format |
    /// |---|---|
    /// | `RIFF....WAVE`, `RF64....WAVE`, `BW64....WAVE` | [`Format::Wav`] |
    /// | the Wave64 `riff` GUID | [`Format::W64`] |
    /// | `FORM....AIFF`, `FORM....AIFC` | [`Format::Aiff`] |
    /// | `caff` | [`Format::Caf`] |
    /// | `.snd` | [`Format::Au`] |
    /// | `fLaC` | [`Format::Flac`] |
    /// | `OggS` | [`Format::Ogg`] |
    /// | `ID3`, or an MPEG audio frame sync with a layer | [`Format::Mp3`] |
    /// | `....ftyp` | [`Format::Mp4`] |
    /// | an ADTS frame sync (layer bits zero) | [`Format::Adts`] |
    /// | `1A 45 DF A3` | [`Format::Matroska`] |
    /// | `wvpk` | [`Format::WavPack`] |
    /// | `NIST_1A` | [`Format::Sphere`] |
    pub const fn detect(head: &[u8]) -> Option<Format> {
        match head {
            [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..]
            | [b'R', b'F', b'6', b'4', _, _, _, _, b'W', b'A', b'V', b'E', ..]
            | [b'B', b'W', b'6', b'4', _, _, _, _, b'W', b'A', b'V', b'E', ..] => Some(Format::Wav),
            [
                b'r',
                b'i',
                b'f',
                b'f',
                0x2E,
                0x91,
                0xCF,
                0x11,
                0xA5,
                0xD6,
                0x28,
                0xDB,
                0x04,
                0xC1,
                0x00,
                0x00,
                ..,
            ] => Some(Format::W64),
            [b'F', b'O', b'R', b'M', _, _, _, _, b'A', b'I', b'F', b'F', ..]
            | [b'F', b'O', b'R', b'M', _, _, _, _, b'A', b'I', b'F', b'C', ..] => Some(Format::Aiff),
            [b'c', b'a', b'f', b'f', ..] => Some(Format::Caf),
            [b'.', b's', b'n', b'd', ..] => Some(Format::Au),
            [b'f', b'L', b'a', b'C', ..] => Some(Format::Flac),
            [b'O', b'g', b'g', b'S', ..] => Some(Format::Ogg),
            [0x1A, 0x45, 0xDF, 0xA3, ..] => Some(Format::Matroska),
            [b'w', b'v', b'p', b'k', ..] => Some(Format::WavPack),
            [b'N', b'I', b'S', b'T', b'_', b'1', b'A', ..] => Some(Format::Sphere),
            [_, _, _, _, b'f', b't', b'y', b'p', ..] => Some(Format::Mp4),
            [b'I', b'D', b'3', ..] => Some(Format::Mp3),
            // 12 set bits, then the MPEG-4/2 ID bit, then layer bits 00: ADTS.
            [0xFF, b1, ..] if *b1 & 0xF6 == 0xF0 => Some(Format::Adts),
            // 11 set bits and a layer other than the reserved 00: MPEG audio.
            [0xFF, b1, ..] if *b1 & 0xE0 == 0xE0 && *b1 & 0x06 != 0 => Some(Format::Mp3),
            _ => None,
        }
    }

    /// The format a file extension names, ignoring case: `"wav"`, `"FLAC"`, `"opus"` (Ogg) and
    /// so on. `None` for an extension no format uses.
    pub fn from_extension(ext: &str) -> Option<Format> {
        let lower = ext.to_ascii_lowercase();
        Some(match lower.as_str() {
            "wav" | "wave" | "rf64" | "bw64" => Format::Wav,
            "w64" => Format::W64,
            "aiff" | "aif" | "aifc" => Format::Aiff,
            "caf" => Format::Caf,
            "au" | "snd" => Format::Au,
            "flac" => Format::Flac,
            "ogg" | "oga" | "opus" => Format::Ogg,
            "mp3" | "mp2" | "mp1" | "mpga" => Format::Mp3,
            "m4a" | "mp4" | "m4b" | "mov" => Format::Mp4,
            "aac" | "adts" => Format::Adts,
            "mka" | "mkv" | "webm" => Format::Matroska,
            "wv" => Format::WavPack,
            "sph" | "nist" => Format::Sphere,
            "raw" | "pcm" => Format::Raw,
            _ => return None,
        })
    }

    /// The format a path's extension names; see [`Format::from_extension`].
    pub fn from_path<P: AsRef<Path>>(path: P) -> Option<Format> {
        path.as_ref()
            .extension()
            .and_then(|e| e.to_str())
            .and_then(Format::from_extension)
    }

    /// The usual file extension, lowercase, without the dot.
    pub const fn extension(self) -> &'static str {
        match self {
            Format::Wav => "wav",
            Format::W64 => "w64",
            Format::Aiff => "aiff",
            Format::Caf => "caf",
            Format::Au => "au",
            Format::Flac => "flac",
            Format::Ogg => "ogg",
            Format::Mp3 => "mp3",
            Format::Mp4 => "m4a",
            Format::Adts => "aac",
            Format::Matroska => "mka",
            Format::WavPack => "wv",
            Format::Sphere => "sph",
            Format::Raw => "raw",
        }
    }

    /// A readable name: `"WAV"`, `"FLAC"`, `"Ogg"` and so on.
    pub const fn name(self) -> &'static str {
        match self {
            Format::Wav => "WAV",
            Format::W64 => "Wave64",
            Format::Aiff => "AIFF",
            Format::Caf => "CAF",
            Format::Au => "AU",
            Format::Flac => "FLAC",
            Format::Ogg => "Ogg",
            Format::Mp3 => "MP3",
            Format::Mp4 => "MP4",
            Format::Adts => "ADTS",
            Format::Matroska => "Matroska",
            Format::WavPack => "WavPack",
            Format::Sphere => "NIST SPHERE",
            Format::Raw => "raw PCM",
        }
    }
}

impl Display for Format {
    /// The name, as [`Format::name`] gives it.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.name())
    }
}

/// The error of [`Format::from_str`] and [`Codec::from_str`]: the text named no format or codec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseFormatError {
    text: String,
}

impl ParseFormatError {
    /// The text that was not recognised.
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl Display for ParseFormatError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "'{}' names no known audio format or codec", self.text)
    }
}

impl std::error::Error for ParseFormatError {}

impl FromStr for Format {
    type Err = ParseFormatError;

    /// A format from its extension (`"wav"`, `"m4a"`) or its name (`"Wave64"`, `"Matroska"`),
    /// ignoring case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(format) = Format::from_extension(s) {
            return Ok(format);
        }
        const ALL: [Format; 14] = [
            Format::Wav,
            Format::W64,
            Format::Aiff,
            Format::Caf,
            Format::Au,
            Format::Flac,
            Format::Ogg,
            Format::Mp3,
            Format::Mp4,
            Format::Adts,
            Format::Matroska,
            Format::WavPack,
            Format::Sphere,
            Format::Raw,
        ];
        ALL.into_iter()
            .find(|f| f.name().eq_ignore_ascii_case(s))
            .ok_or_else(|| ParseFormatError { text: s.to_string() })
    }
}

/// How the samples are coded inside a container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Codec {
    /// Linear integer PCM.
    Pcm,
    /// IEEE floating point.
    Float,
    /// ITU-T G.711 A-law.
    ALaw,
    /// ITU-T G.711 mu-law.
    MuLaw,
    /// IMA (DVI) ADPCM.
    ImaAdpcm,
    /// Microsoft ADPCM.
    MsAdpcm,
    /// FLAC.
    Flac,
    /// Opus.
    Opus,
    /// Vorbis.
    Vorbis,
    /// MPEG audio Layer I, II or III.
    Mp3,
    /// AAC.
    Aac,
    /// Apple Lossless.
    Alac,
    /// WavPack.
    WavPack,
}

impl Codec {
    /// A readable name: `"PCM"`, `"FLAC"`, `"Opus"` and so on.
    pub const fn name(self) -> &'static str {
        match self {
            Codec::Pcm => "PCM",
            Codec::Float => "float",
            Codec::ALaw => "A-law",
            Codec::MuLaw => "mu-law",
            Codec::ImaAdpcm => "IMA ADPCM",
            Codec::MsAdpcm => "Microsoft ADPCM",
            Codec::Flac => "FLAC",
            Codec::Opus => "Opus",
            Codec::Vorbis => "Vorbis",
            Codec::Mp3 => "MP3",
            Codec::Aac => "AAC",
            Codec::Alac => "ALAC",
            Codec::WavPack => "WavPack",
        }
    }

    /// Whether decoding gives back exactly the samples that were encoded. WavPack counts as
    /// lossless; its hybrid lossy mode without a correction file does not, which
    /// [`AudioInfo`](crate::AudioInfo) cannot tell from the codec alone.
    pub const fn is_lossless(self) -> bool {
        matches!(
            self,
            Codec::Pcm | Codec::Float | Codec::Flac | Codec::Alac | Codec::WavPack
        )
    }
}

impl Display for Codec {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.name())
    }
}

impl FromStr for Codec {
    type Err = ParseFormatError;

    /// A codec from its name, ignoring case and the characters ` `, `-` and `_`: `"pcm"`,
    /// `"alaw"`, `"mu-law"`, `"ima_adpcm"`, `"opus"` and so on.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let key: String = s
            .chars()
            .filter(|c| !matches!(c, ' ' | '-' | '_'))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Ok(match key.as_str() {
            "pcm" => Codec::Pcm,
            "float" => Codec::Float,
            "alaw" => Codec::ALaw,
            "mulaw" | "ulaw" => Codec::MuLaw,
            "imaadpcm" => Codec::ImaAdpcm,
            "msadpcm" | "microsoftadpcm" => Codec::MsAdpcm,
            "flac" => Codec::Flac,
            "opus" => Codec::Opus,
            "vorbis" => Codec::Vorbis,
            "mp3" => Codec::Mp3,
            "aac" => Codec::Aac,
            "alac" => Codec::Alac,
            "wavpack" => Codec::WavPack,
            _ => return Err(ParseFormatError { text: s.to_string() }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_known_signatures() {
        assert_eq!(Format::detect(b"RIFF\x24\x08\x00\x00WAVE"), Some(Format::Wav));
        assert_eq!(Format::detect(b"RF64\xFF\xFF\xFF\xFFWAVE"), Some(Format::Wav));
        assert_eq!(Format::detect(b"fLaC\x00\x00\x00\x22"), Some(Format::Flac));
        assert_eq!(Format::detect(b"FORM\x00\x00\x10\x00AIFC"), Some(Format::Aiff));
        assert_eq!(Format::detect(b"OggS\x00\x02"), Some(Format::Ogg));
        assert_eq!(Format::detect(b"ID3\x04\x00"), Some(Format::Mp3));
        assert_eq!(Format::detect(&[0xFF, 0xFB, 0x90, 0x00]), Some(Format::Mp3));
        assert_eq!(Format::detect(&[0xFF, 0xF1, 0x50, 0x80]), Some(Format::Adts));
        assert_eq!(Format::detect(b"\0\0\0\x20ftypM4A "), Some(Format::Mp4));
        assert_eq!(Format::detect(&[0x1A, 0x45, 0xDF, 0xA3, 0x01]), Some(Format::Matroska));
        assert_eq!(Format::detect(b"caff\x00\x01"), Some(Format::Caf));
        assert_eq!(Format::detect(b".snd\x00\x00\x00\x18"), Some(Format::Au));
        assert_eq!(Format::detect(b"wvpk"), Some(Format::WavPack));
        assert_eq!(Format::detect(b"NIST_1A\n   1024\n"), Some(Format::Sphere));
        let mut w64 = b"riff".to_vec();
        w64.extend_from_slice(&[0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00]);
        assert_eq!(Format::detect(&w64), Some(Format::W64));
    }

    #[test]
    fn detect_rejects_non_signatures() {
        assert_eq!(Format::detect(b""), None);
        assert_eq!(Format::detect(b"RIFF"), None);
        assert_eq!(Format::detect(b"RIFF\x00\x00\x00\x00AVI "), None);
        assert_eq!(Format::detect(&[0xFF, 0x7F, 0x00, 0x00]), None);
        assert_eq!(Format::detect(&[0xFF, 0xE0, 0x00, 0x00]), None);
        assert_eq!(Format::detect(b"random bytes"), None);
    }

    #[test]
    fn extensions_and_names_parse() {
        assert_eq!(Format::from_extension("WAV"), Some(Format::Wav));
        assert_eq!(Format::from_extension("opus"), Some(Format::Ogg));
        assert_eq!(Format::from_extension("xyz"), None);
        assert_eq!(Format::from_path("a/b.Flac"), Some(Format::Flac));
        assert_eq!("m4a".parse::<Format>(), Ok(Format::Mp4));
        assert_eq!("wave64".parse::<Format>(), Ok(Format::W64));
        let err = "nope".parse::<Format>().unwrap_err();
        assert_eq!(err.text(), "nope");
        assert_eq!("mu-law".parse::<Codec>(), Ok(Codec::MuLaw));
        assert_eq!("IMA_ADPCM".parse::<Codec>(), Ok(Codec::ImaAdpcm));
        assert!("x".parse::<Codec>().is_err());
        assert!(Codec::Flac.is_lossless());
        assert!(!Codec::Opus.is_lossless());
    }
}

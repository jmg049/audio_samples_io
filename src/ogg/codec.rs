//! Which codec an Ogg stream holds, from the first packet of each logical stream.

use super::page::{PageCheck, check_page, first_packet};

/// What the first packet of a logical stream says it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OggCodec {
    Vorbis,
    Opus,
    Flac,
    Speex,
    Theora,
    Skeleton,
    Other,
}

impl OggCodec {
    /// The codec of a logical stream whose first packet is `packet`.
    pub(crate) fn identify(packet: &[u8]) -> OggCodec {
        if packet.starts_with(b"\x01vorbis") {
            OggCodec::Vorbis
        } else if packet.starts_with(b"OpusHead") {
            OggCodec::Opus
        } else if packet.starts_with(b"\x7FFLAC") {
            OggCodec::Flac
        } else if packet.starts_with(b"Speex   ") {
            OggCodec::Speex
        } else if packet.starts_with(b"\x80theora") {
            OggCodec::Theora
        } else if packet.starts_with(b"fishead\0") || packet.starts_with(b"fisbone\0") {
            OggCodec::Skeleton
        } else {
            OggCodec::Other
        }
    }

    /// Whether the stream is audio this crate may decode.
    pub(crate) const fn is_audio(self) -> bool {
        matches!(
            self,
            OggCodec::Vorbis | OggCodec::Opus | OggCodec::Flac | OggCodec::Speex
        )
    }

    /// A readable name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            OggCodec::Vorbis => "Vorbis",
            OggCodec::Opus => "Opus",
            OggCodec::Flac => "FLAC",
            OggCodec::Speex => "Speex",
            OggCodec::Theora => "Theora",
            OggCodec::Skeleton => "Skeleton",
            OggCodec::Other => "an unknown codec",
        }
    }
}

/// The first audio codec among the streams that start at the beginning of `head`, the first
/// bytes of an Ogg file: the BOS pages come first, one per logical stream.
pub(crate) fn identify_head(head: &[u8]) -> Option<OggCodec> {
    let mut at = 0;
    let mut first = None;
    while let Some(rest) = head.get(at..) {
        let PageCheck::Page(h) = check_page(rest) else {
            break;
        };
        if !h.bos {
            break;
        }
        let codec = OggCodec::identify(first_packet(rest, &h));
        if codec.is_audio() {
            return Some(codec);
        }
        first.get_or_insert(codec);
        at += h.len();
    }
    first
}

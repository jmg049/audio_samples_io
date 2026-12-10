#![deny(clippy::indexing_slicing)]
//! Ogg (RFC 3533): the container of Vorbis and Opus.
//!
//! An Ogg file is a sequence of pages, each with a CRC, carrying the packets of one or more
//! logical streams. This module holds the page layer: page parsing with CRC checks and resync
//! after damage, packet assembly across pages, a page writer, and the Vorbis mapping on top of
//! them (the `vorbis` module): granule positions for exact lengths, bisection seeking, chained streams.
//! Ogg Opus is read and written through `ruopus`'s own Ogg layer (the `opus` module).
//!
//! Reading picks the codec from the first packet of each logical stream at the start of the file,
//! so [`read`](crate::read) opens Ogg Opus and Ogg Vorbis alike whatever the extension. Writing
//! `.ogg`, `.oga` or `.opus` gives Opus unless [`WriteOptions::codec`](crate::WriteOptions::codec)
//! names [`Codec::Vorbis`](crate::Codec::Vorbis); a build without the `opus` feature writes
//! Vorbis.
//!
//! # Validation
//!
//! Each page is checked once, when it is read: capture pattern, version, that its segment table
//! and body lie inside the bytes read, and its CRC. Packet assembly then copies ranges proven by
//! that check. A packet that spans a missing page is dropped whole. This module has no `unsafe`.

pub(crate) mod backend;
pub(crate) mod codec;
// The page layer serves the Vorbis mapping; without it only codec identification is used.
#[cfg_attr(not(feature = "vorbis"), allow(dead_code))]
pub(crate) mod page;
#[cfg_attr(not(feature = "vorbis"), allow(dead_code))]
pub(crate) mod reader;
#[cfg(feature = "vorbis")]
pub mod vorbis;

#[cfg(feature = "vorbis")]
pub use vorbis::{StreamedVorbisFile, StreamedVorbisWriter, write_vorbis};

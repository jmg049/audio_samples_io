//! AIFF and AIFF-C files.
//!
//! [`AiffFile`] reads a whole file and [`write_aiff`] writes one; [`aiff_file`]
//! describes the format and the encodings read. [`StreamedAiffFile`] reads a file, or
//! any `Read + Seek` source, incrementally, and [`StreamedAiffWriter`] writes one block of
//! frames at a time.

pub(crate) mod backend;
pub mod aiff_file;
pub mod extended;
pub mod streaming;
pub mod streaming_writer;

pub use aiff_file::{AiffFile, AiffFileInfo, write_aiff};
pub use extended::{decode_extended, encode_extended};
pub use streaming::StreamedAiffFile;
pub use streaming_writer::StreamedAiffWriter;

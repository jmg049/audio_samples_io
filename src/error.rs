//! The error type of the crate.
//!
//! Every fallible function returns [`AudioIOResult`], whose error, [`AudioIOError`],
//! separates operating-system I/O failures, malformed or corrupted files (with the
//! byte offset in [`ErrorPosition`]), formats or encodings that are not supported,
//! formats whose cargo feature is not enabled, and errors from `audio_samples`
//! itself. The WAV and FLAC modules add their own detailed errors, wrapped in
//! `AudioIOError`.

use core::fmt::{Display, Formatter, Result as FmtResult};
use std::io;

use thiserror::Error;

#[cfg(feature = "flac")]
use crate::flac::error::FlacError;
#[cfg(feature = "wav")]
use crate::wav::error::WavError;

/// Result type for audio_samples_io operations
#[allow(clippy::result_large_err)]
pub type AudioIOResult<T> = Result<T, AudioIOError>;

/// Copies the `N` bytes that start at `at`. When the data ends first, returns a
/// [`AudioIOError::CorruptedData`] error that names `what`.
#[cfg(any(feature = "wav", feature = "aiff", feature = "flac"))]
pub(crate) fn bytes_at<const N: usize>(bytes: &[u8], at: usize, what: &str) -> AudioIOResult<[u8; N]> {
    at.checked_add(N)
        .and_then(|end| bytes.get(at..end))
        .and_then(|slice| <[u8; N]>::try_from(slice).ok())
        .ok_or_else(|| {
            AudioIOError::corrupted_data(
                format!("{what} runs past the end of the data"),
                format!("Needs {N} bytes at offset {at}, data has {} bytes", bytes.len()),
                ErrorPosition::new(at).with_description(what.to_string()),
            )
        })
}

/// Comprehensive error type for audio_samples_io operations
#[derive(Debug, Error)]
pub enum AudioIOError {
    /// File I/O errors (file not found, permission denied, etc.)
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("AudioSamples error: {0}")]
    AudioSamples(#[from] audio_samples::AudioSampleError),

    #[error("Corrupted data at {position}: {description} - {details}")]
    /// Data corruption or format compliance errors
    CorruptedData {
        description: String,
        details: String,
        position: ErrorPosition,
    },

    #[cfg(feature = "wav")]
    #[error("Wav error: {0}")]
    WavError(#[from] WavError),

    #[cfg(feature = "flac")]
    #[error("FLAC error: {0}")]
    FlacError(#[from] FlacError),

    #[error("Seek error: {0}")]
    SeekError(String),

    #[error("End of stream: {0}")]
    EndOfStream(String),

    #[error("Missing feature: {0}")]
    MissingFeature(String),

    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),
}

/// Position information for errors that occur during parsing
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ErrorPosition {
    /// Byte offset in the file where the error occurred
    pub offset: usize,
    /// Human-readable description of the position
    pub description: String,
}

impl ErrorPosition {
    /// Create a new error position at the given byte offset
    pub fn new(offset: usize) -> Self {
        Self {
            offset,
            description: format!("byte offset {offset}"),
        }
    }

    /// Set a custom description for the error position
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }
}

impl Display for ErrorPosition {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}", self.description)
    }
}

impl AudioIOError {
    /// Create a CorruptedData error with position information
    pub fn corrupted_data(description: impl Into<String>, details: impl Into<String>, position: ErrorPosition) -> Self {
        AudioIOError::CorruptedData {
            description: description.into(),
            details: details.into(),
            position,
        }
    }

    /// Create a CorruptedData error without position information (uses default position)
    pub fn corrupted_data_simple(description: impl Into<String>, details: impl Into<String>) -> Self {
        AudioIOError::CorruptedData {
            description: description.into(),
            details: details.into(),
            position: ErrorPosition::default(),
        }
    }

    /// Create a SeekError with a custom message
    pub fn seek_error(message: impl Into<String>) -> Self {
        AudioIOError::SeekError(message.into())
    }

    /// Create an EndOfStream error with a custom message
    pub fn end_of_stream(message: impl Into<String>) -> Self {
        AudioIOError::EndOfStream(message.into())
    }

    /// Create a MissingFeature error with a custom message
    pub fn missing_feature(message: impl Into<String>) -> Self {
        AudioIOError::MissingFeature(message.into())
    }

    /// Create an UnsupportedFormat error with a custom message
    pub fn unsupported_format(message: impl Into<String>) -> Self {
        AudioIOError::UnsupportedFormat(message.into())
    }
}

#[cfg(all(test, any(feature = "wav", feature = "aiff")))]
mod tests {
    use super::*;

    #[test]
    fn bytes_at_copies_bytes_in_range() {
        let data = [1u8, 2, 3, 4, 5];
        assert_eq!(bytes_at::<2>(&data, 3, "field").unwrap(), [4, 5]);
    }

    #[test]
    fn bytes_at_reports_data_that_ends_early() {
        let data = [1u8, 2, 3];
        let err = bytes_at::<4>(&data, 1, "chunk size").unwrap_err();
        assert!(matches!(err, AudioIOError::CorruptedData { position, .. } if position.offset == 1));
        assert!(bytes_at::<4>(&data, usize::MAX, "chunk size").is_err());
    }
}

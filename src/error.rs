//! The error type of the crate.
//!
//! Every fallible function returns [`Result`], whose [`Error`](enum@Error) has the same variants under every
//! feature set: an operating-system I/O failure, a file whose data is malformed (with the format
//! and byte offset where known), something valid that this crate does not support, a format whose
//! cargo feature is off, a caller's argument that cannot be used, and an error from
//! `audio_samples`. The detailed cause from a format or codec (a `WavError`, a `FlacError`, an
//! Opus stream error) is kept behind
//! [`std::error::Error::source`].
//!
//! The error is 24 bytes, so a `Result` returned for every chunk of a streamed read stays small;
//! the payloads of the rarer variants are boxed.

use core::fmt::{Display, Formatter, Result as FmtResult};
use std::borrow::Cow;
use std::io;

use thiserror::Error;

use crate::format::Format;

/// The cause attached to a [`Malformed`] or [`Unsupported`] error.
pub type Source = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Result type of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;

/// An error from reading or writing audio.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The operating system failed a read, write, open or seek.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// The file's data breaks its format: truncated, inconsistent or corrupted.
    #[error(transparent)]
    Malformed(Box<Malformed>),
    /// The file or request is valid but uses something this crate does not support.
    #[error(transparent)]
    Unsupported(Box<Unsupported>),
    /// The format is supported, but its cargo feature is not enabled in this build.
    #[error("the '{feature}' feature must be enabled for {format} files")]
    FeatureDisabled {
        /// The format.
        format: Format,
        /// The feature that adds it.
        feature: &'static str,
    },
    /// An argument cannot be used: a read buffer whose channels or rate differ from the file's,
    /// a seek past the end, audio whose layout differs from the writer's.
    #[error("invalid argument: {0}")]
    InvalidInput(Box<str>),
    /// An error from `audio_samples`.
    #[error("audio_samples error: {0}")]
    Core(Box<audio_samples::AudioSampleError>),
}

/// The payload of [`Error::Malformed`].
#[derive(Debug)]
#[non_exhaustive]
pub struct Malformed {
    /// The format whose rules the data breaks, where known.
    pub format: Option<Format>,
    /// The byte offset in the file where the problem was found, where known.
    pub offset: Option<u64>,
    /// What is wrong.
    pub what: Cow<'static, str>,
    /// The format or codec's own error, where there is one.
    pub source: Option<Source>,
}

impl Display for Malformed {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self.format {
            Some(format) => write!(f, "malformed {format} data")?,
            None => write!(f, "malformed data")?,
        }
        if let Some(offset) = self.offset {
            write!(f, " at byte {offset}")?;
        }
        write!(f, ": {}", self.what)
    }
}

impl std::error::Error for Malformed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.as_deref().map(|s| s as &(dyn std::error::Error + 'static))
    }
}

/// The payload of [`Error::Unsupported`].
#[derive(Debug)]
#[non_exhaustive]
pub struct Unsupported {
    /// The format concerned, where known.
    pub format: Option<Format>,
    /// What is not supported.
    pub what: Cow<'static, str>,
    /// The format or codec's own error, where there is one.
    pub source: Option<Source>,
}

impl Display for Unsupported {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self.format {
            Some(format) => write!(f, "unsupported {format} feature: {}", self.what),
            None => write!(f, "unsupported: {}", self.what),
        }
    }
}

impl std::error::Error for Unsupported {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.as_deref().map(|s| s as &(dyn std::error::Error + 'static))
    }
}

impl From<audio_samples::AudioSampleError> for Error {
    fn from(e: audio_samples::AudioSampleError) -> Self {
        Error::Core(Box::new(e))
    }
}

#[cfg(feature = "wav")]
impl From<crate::wav::error::WavError> for Error {
    fn from(e: crate::wav::error::WavError) -> Self {
        use crate::wav::error::WavError;
        let what: Cow<'static, str> = e.to_string().into();
        if matches!(e, WavError::UnsupportedSampleType) {
            Error::Unsupported(Box::new(Unsupported {
                format: Some(Format::Wav),
                what,
                source: Some(Box::new(e)),
            }))
        } else {
            Error::Malformed(Box::new(Malformed {
                format: Some(Format::Wav),
                offset: None,
                what,
                source: Some(Box::new(e)),
            }))
        }
    }
}

#[cfg(feature = "flac")]
impl From<crate::flac::FlacError> for Error {
    fn from(e: crate::flac::FlacError) -> Self {
        use crate::flac::FlacError;
        let what: Cow<'static, str> = e.to_string().into();
        if matches!(e, FlacError::UnsupportedFeature(_)) {
            Error::Unsupported(Box::new(Unsupported {
                format: Some(Format::Flac),
                what,
                source: Some(Box::new(e)),
            }))
        } else {
            Error::Malformed(Box::new(Malformed {
                format: Some(Format::Flac),
                offset: None,
                what,
                source: Some(Box::new(e)),
            }))
        }
    }
}

/// Copies the `N` bytes that start at `at`. When the data ends first, returns a malformed-data
/// error that names `what`.
#[cfg(any(feature = "wav", feature = "aiff", feature = "flac"))]
pub(crate) fn bytes_at<const N: usize>(bytes: &[u8], at: usize, what: &str) -> Result<[u8; N]> {
    at.checked_add(N)
        .and_then(|end| bytes.get(at..end))
        .and_then(|slice| <[u8; N]>::try_from(slice).ok())
        .ok_or_else(|| {
            Error::corrupted_data(
                format!("{what} runs past the end of the data"),
                format!("Needs {N} bytes at offset {at}, data has {} bytes", bytes.len()),
                ErrorPosition::new(at).with_description(what.to_string()),
            )
        })
}

/// A byte offset in a file, for [`Error::corrupted_data`].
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

impl Error {
    /// A [`Error::Malformed`] error of `format` with no offset.
    pub fn malformed(format: Option<Format>, what: impl Into<Cow<'static, str>>) -> Self {
        Error::Malformed(Box::new(Malformed {
            format,
            offset: None,
            what: what.into(),
            source: None,
        }))
    }

    /// A [`Error::Unsupported`] error of `format`.
    pub fn unsupported(format: Option<Format>, what: impl Into<Cow<'static, str>>) -> Self {
        Error::Unsupported(Box::new(Unsupported {
            format,
            what: what.into(),
            source: None,
        }))
    }

    /// A [`Error::InvalidInput`] error.
    pub fn invalid_input(what: impl Into<String>) -> Self {
        Error::InvalidInput(what.into().into_boxed_str())
    }

    /// A [`Error::Malformed`] error at `position`, with a description and details.
    pub fn corrupted_data(description: impl Into<String>, details: impl Into<String>, position: ErrorPosition) -> Self {
        Error::Malformed(Box::new(Malformed {
            format: None,
            offset: Some(position.offset as u64),
            what: format!("{} - {}", description.into(), details.into()).into(),
            source: None,
        }))
    }

    /// A [`Error::Malformed`] error with a description and details and no offset.
    pub fn corrupted_data_simple(description: impl Into<String>, details: impl Into<String>) -> Self {
        Error::malformed(None, format!("{} - {}", description.into(), details.into()))
    }

    /// A [`Error::InvalidInput`] error for a seek that cannot be made.
    pub fn seek_error(message: impl Into<String>) -> Self {
        Error::invalid_input(message)
    }

    /// A [`Error::Malformed`] error for data that ends early.
    pub fn end_of_stream(message: impl Into<String>) -> Self {
        Error::malformed(None, format!("unexpected end of data: {}", message.into()))
    }

    /// A [`Error::Unsupported`] error with a message.
    pub fn unsupported_format(message: impl Into<String>) -> Self {
        Error::unsupported(None, message.into())
    }

    /// The format the error concerns, where it names one.
    pub fn format(&self) -> Option<Format> {
        match self {
            Error::Malformed(m) => m.format,
            Error::Unsupported(u) => u.format,
            Error::FeatureDisabled { format, .. } => Some(*format),
            _ => None,
        }
    }

    /// The error with `format` filled in where it names none.
    #[cfg_attr(
        not(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus")),
        allow(dead_code)
    )]
    pub(crate) fn in_format(mut self, format: Format) -> Self {
        match &mut self {
            Error::Malformed(m) if m.format.is_none() => m.format = Some(format),
            Error::Unsupported(u) if u.format.is_none() => u.format = Some(format),
            _ => {},
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_is_24_bytes() {
        assert_eq!(std::mem::size_of::<Error>(), 24);
        assert_eq!(std::mem::size_of::<Result<usize>>(), 24);
    }

    #[test]
    fn display_names_format_and_offset() {
        let e = Error::corrupted_data("bad chunk", "size", ErrorPosition::new(12)).in_format(Format::Wav);
        assert_eq!(e.to_string(), "malformed WAV data at byte 12: bad chunk - size");
        assert_eq!(e.format(), Some(Format::Wav));
        let e = Error::FeatureDisabled {
            format: Format::Ogg,
            feature: "opus",
        };
        assert_eq!(e.to_string(), "the 'opus' feature must be enabled for Ogg files");
    }

    #[cfg(any(feature = "wav", feature = "aiff", feature = "flac"))]
    #[test]
    fn bytes_at_copies_bytes_in_range() {
        let data = [1u8, 2, 3, 4, 5];
        assert_eq!(bytes_at::<2>(&data, 3, "field").unwrap(), [4, 5]);
    }

    #[cfg(any(feature = "wav", feature = "aiff", feature = "flac"))]
    #[test]
    fn bytes_at_reports_data_that_ends_early() {
        let data = [1u8, 2, 3];
        let err = bytes_at::<4>(&data, 1, "chunk size").unwrap_err();
        assert!(matches!(err, Error::Malformed(m) if m.offset == Some(1)));
        assert!(bytes_at::<4>(&data, usize::MAX, "chunk size").is_err());
    }
}

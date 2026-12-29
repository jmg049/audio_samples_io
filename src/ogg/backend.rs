// With a codec feature off, its arms are compiled out and some arguments go unused.
#![cfg_attr(not(all(feature = "opus", feature = "vorbis")), allow(unused_variables))]
//! Ogg in the format registry: picks the codec backend from the file's first packets when
//! reading, and from [`WriteOptions::codec`] when writing.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use super::codec::{OggCodec, identify_head};
use crate::error::{Error, Result};
use crate::options::{ReadOptions, WriteOptions};
use crate::registry::{Backend, HEAD_LEN, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::{AudioInfo, Codec, Format, WriteSeek};

/// The Ogg backend: routes to the Opus or Vorbis backend.
pub(crate) struct OggBackend;

/// The codec backends this crate has for Ogg.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    Opus,
    Vorbis,
}

/// The backend for a stream whose first bytes are `head`, or the error for a codec this build
/// does not read.
fn read_route(head: &[u8]) -> Result<Route> {
    let route = match identify_head(head) {
        Some(OggCodec::Opus) => Route::Opus,
        Some(OggCodec::Vorbis) => Route::Vorbis,
        Some(codec @ (OggCodec::Flac | OggCodec::Speex)) => {
            return Err(Error::unsupported(
                Some(Format::Ogg),
                format!("this Ogg file holds {}, which is not read here", codec.name()),
            ));
        },
        Some(codec) => {
            return Err(Error::unsupported(
                Some(Format::Ogg),
                format!("this Ogg file holds {} and no audio stream", codec.name()),
            ));
        },
        None => {
            return Err(Error::malformed(
                Some(Format::Ogg),
                "no valid Ogg page at the start of the file",
            ));
        },
    };
    available(route)
}

/// `route` if its feature is on, else the feature error.
fn available(route: Route) -> Result<Route> {
    match route {
        #[cfg(feature = "opus")]
        Route::Opus => Ok(route),
        #[cfg(not(feature = "opus"))]
        Route::Opus => Err(Error::FeatureDisabled {
            format: Format::Ogg,
            feature: "opus",
        }),
        #[cfg(feature = "vorbis")]
        Route::Vorbis => Ok(route),
        #[cfg(not(feature = "vorbis"))]
        Route::Vorbis => Err(Error::FeatureDisabled {
            format: Format::Ogg,
            feature: "vorbis",
        }),
    }
}

/// The backend writes go to: the codec `opts` names, else Opus, else (without the `opus`
/// feature) Vorbis.
fn write_route(opts: &WriteOptions) -> Result<Route> {
    match opts.get_codec() {
        None if cfg!(feature = "opus") => available(Route::Opus),
        None if cfg!(feature = "vorbis") => available(Route::Vorbis),
        None | Some(Codec::Opus) => available(Route::Opus),
        Some(Codec::Vorbis) => available(Route::Vorbis),
        Some(codec) => Err(Error::unsupported(
            Some(Format::Ogg),
            format!("Ogg files are written with Opus or Vorbis here, not {codec}"),
        )),
    }
}

/// The first bytes of `reader`, which is then put back where it was.
fn sniff<R: Read + Seek>(reader: &mut R) -> io::Result<Vec<u8>> {
    let start = reader.stream_position()?;
    let mut head = vec![0u8; HEAD_LEN];
    let n = crate::fastio::read_full(reader, &mut head)?;
    head.truncate(n);
    reader.seek(SeekFrom::Start(start))?;
    Ok(head)
}

/// Runs `$opus` or `$vorbis` for `route`, each only in builds with its feature.
macro_rules! route {
    ($route:expr, opus => $opus:expr, vorbis => $vorbis:expr $(,)?) => {
        match $route {
            #[cfg(feature = "opus")]
            Route::Opus => $opus,
            #[cfg(feature = "vorbis")]
            Route::Vorbis => $vorbis,
            #[allow(unreachable_patterns)]
            other => Err(available(other)
                .err()
                .unwrap_or_else(|| crate::registry::not_supported(Some(Format::Ogg)))),
        }
    };
}

impl Backend for OggBackend {
    fn info(src: Source<'_>, opts: &ReadOptions) -> Result<AudioInfo> {
        route!(read_route(src.head())?,
            opus => crate::opus::backend::OpusBackend::info(src, opts),
            vorbis => vorbis::info(src),
        )
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        route!(read_route(src.head())?,
            opus => crate::opus::backend::OpusBackend::read(src, opts),
            vorbis => vorbis::read(src, opts),
        )
    }

    fn open_stream(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        route!(read_route(src.head())?,
            opus => crate::opus::backend::OpusBackend::open_stream(src, opts),
            vorbis => {
                let (file, path) = src.into_parts()?;
                Ok(StreamedAudioReader::Vorbis(crate::ogg::StreamedVorbisFile::new_with_path(
                    BufReader::new(file),
                    path.to_path_buf(),
                )?))
            },
        )
    }

    fn open_reader<R>(mut reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        let head = sniff(&mut reader)?;
        route!(read_route(&head)?,
            opus => crate::opus::backend::OpusBackend::open_reader(reader, opts),
            vorbis => Ok(StreamedAudioReader::Vorbis(crate::ogg::StreamedVorbisFile::new_with_path(
                reader,
                std::path::PathBuf::from("<stream>"),
            )?)),
        )
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        Self::write_to(io::BufWriter::with_capacity(opts.get_buffer_bytes(), file), audio, opts)
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        route!(write_route(opts)?,
            opus => crate::opus::backend::OpusBackend::write_to(writer, audio, opts),
            vorbis => crate::ogg::write_vorbis(writer, audio, opts),
        )
    }

    fn create_stream<T, W>(
        writer: W,
        channels: u16,
        sample_rate: u32,
        opts: &WriteOptions,
    ) -> Result<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: WriteSeek,
    {
        route!(write_route(opts)?,
            opus => crate::opus::backend::OpusBackend::create_stream::<T, W>(writer, channels, sample_rate, opts),
            vorbis => Ok(StreamedAudioWriter::Vorbis(crate::ogg::StreamedVorbisWriter::with_options(
                writer,
                channels,
                sample_rate,
                crate::ogg::vorbis::encoder_options(opts)?,
            )?)),
        )
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        route!(read_route(src.head())?,
            opus => crate::opus::backend::OpusBackend::read_interleaved(src),
            vorbis => vorbis::read_interleaved(src),
        )
    }
}

/// Ogg Vorbis reads.
#[cfg(feature = "vorbis")]
mod vorbis {
    use std::fs::File;
    use std::io::Read;

    use audio_samples::{AudioSamples, traits::StandardSample};

    use crate::error::Result;
    use crate::ogg::StreamedVorbisFile;
    use crate::options::ReadOptions;
    use crate::registry::{Source, read_stream_range};
    use crate::{AudioInfo, AudioReader};

    pub(super) fn info(src: Source<'_>) -> Result<AudioInfo> {
        let len = src.len()?;
        // Header pages from the bytes already read, the end of the file with one positioned read.
        let reader = StreamedVorbisFile::new(src.reader(len))?;
        Ok(reader.info().clone())
    }

    /// A reader over the file, which the page reader reads in large blocks itself.
    fn open(src: Source<'_>) -> Result<StreamedVorbisFile<File>> {
        let (file, path) = src.into_parts()?;
        StreamedVorbisFile::new_with_path(file, path.to_path_buf())
    }

    pub(super) fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        match opts.range() {
            Some((start, end)) => read_stream_range(&mut open(src)?, start, end),
            None => {
                // The whole file in one read; large files then decode on several threads.
                let mut data = Vec::with_capacity(usize::try_from(src.len()?).unwrap_or(0));
                src.into_parts()?.0.read_to_end(&mut data)?;
                crate::ogg::vorbis::read_all(&data)
            },
        }
    }

    #[cfg(feature = "numpy")]
    pub(super) fn read_interleaved<T>(
        src: Source<'_>,
    ) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let mut reader = open(src)?;
        let info = reader.base_info()?;
        let audio: AudioSamples<'static, T> = read_stream_range(&mut reader, 0, None)?;
        Ok((audio.to_interleaved_vec(), info))
    }
}

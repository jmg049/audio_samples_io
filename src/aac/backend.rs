#![deny(clippy::indexing_slicing)]
//! AAC in the format registry: MP4 and ADTS.

use std::fs::File;
use std::io::{BufReader, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use super::StreamedAacFile;
use super::writer::{StreamedAacWriter, write_aac_to};
use crate::WriteSeek;
use crate::error::{Error, Result};
use crate::format::Format;
use crate::options::{ReadOptions, WriteOptions};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};

/// The backend of MP4 files (`MP4` true) or ADTS files.
pub(crate) struct AacBackend<const MP4: bool>;

/// The MP4 backend.
pub(crate) type Mp4Backend = AacBackend<true>;

/// The ADTS backend.
pub(crate) type AdtsBackend = AacBackend<false>;

impl<const MP4: bool> AacBackend<MP4> {
    const FORMAT: Format = if MP4 { Format::Mp4 } else { Format::Adts };

    /// The whole file behind `src`, or the range `opts` names.
    fn read_file<T>(src: Source<'_>, opts: &ReadOptions) -> Result<(AudioSamples<'static, T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let (file, path) = src.into_parts()?;
        let mut stream = StreamedAacFile::open(file, path.to_path_buf(), MP4, opts.is_gapless(), true)?;
        if opts.range().is_none()
            && let Some(audio) = stream.read_pieces::<T>()?
        {
            return Ok((audio, stream.base_audio_info()));
        }
        let (start, end) = opts.range().unwrap_or((0, None));
        let total = crate::AudioReader::info(&stream).frames.unwrap_or(0);
        let end = end.map_or(total, |end| end.min(total));
        if start >= end {
            return Err(Error::invalid_input(format!(
                "frames {start}..{end} hold no frame of this file"
            )));
        }
        if start > 0 {
            stream.seek_to(start)?;
        }
        let audio = stream.read_rest::<T>(Some(end - start))?;
        Ok((audio, stream.base_audio_info()))
    }
}

impl<const MP4: bool> Backend for AacBackend<MP4> {
    fn info(src: Source<'_>, opts: &ReadOptions) -> Result<crate::AudioInfo> {
        let len = src.len()?;
        let stream = StreamedAacFile::open(src.reader(len), src.path.to_path_buf(), MP4, opts.is_gapless(), true)?;
        Ok(crate::AudioReader::info(&stream).clone())
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        Self::read_file(src, opts).map(|(audio, _)| audio)
    }

    fn open_stream(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        let (file, path) = src.into_parts()?;
        Ok(StreamedAudioReader::Aac(StreamedAacFile::open(
            BufReader::new(file),
            path.to_path_buf(),
            MP4,
            opts.is_gapless(),
            false,
        )?))
    }

    fn open_reader<R>(reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Aac(StreamedAacFile::open(
            reader,
            std::path::PathBuf::from("<stream>"),
            MP4,
            opts.is_gapless(),
            false,
        )?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        write_aac_to(file, audio, Self::FORMAT, opts)
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_aac_to(writer, audio, Self::FORMAT, opts)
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
        // The format may have come from the path.
        let opts = opts.clone().format(Self::FORMAT);
        Ok(StreamedAudioWriter::Aac(StreamedAacWriter::new(
            writer,
            channels,
            sample_rate,
            &opts,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let (audio, info) = Self::read_file::<T>(src, &ReadOptions::default())?;
        Ok((audio.to_interleaved_vec(), info))
    }
}

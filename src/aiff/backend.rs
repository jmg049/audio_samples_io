//! AIFF in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::WriteSeek;
use crate::aiff::{AiffFile, StreamedAiffFile, StreamedAiffWriter, write_aiff};
use crate::error::Result;
use crate::options::{Encoding, ReadOptions, WriteOptions, encoding_for, with_encoding};
use crate::registry::read_stream_range;
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::AudioFileRead;

/// The AIFF backend.
pub(crate) struct AiffBackend;

/// A streamed reader over the file behind `src`.
pub(crate) fn open_buffered(src: Source<'_>) -> Result<StreamedAiffFile<BufReader<File>>> {
    let (file, path) = src.into_parts()?;
    StreamedAiffFile::new_with_path(BufReader::new(file), path.to_path_buf())
}

/// The parsed file behind `src`.
fn parse(src: Source<'_>) -> Result<AiffFile<'static>> {
    let (file, path) = src.into_parts()?;
    AiffFile::from_file(file, path.to_path_buf())
}

impl Backend for AiffBackend {
    fn info(src: Source<'_>, _opts: &ReadOptions) -> Result<crate::AudioInfo> {
        parse(src)?.audio_info()
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        if let Some((start, end)) = opts.range() {
            return read_stream_range(&mut open_buffered(src)?, start, end);
        }
        let aiff_file = parse(src)?;
        let samples = aiff_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_stream(src: Source<'_>, _opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Aiff(open_buffered(src)?))
    }

    fn open_reader<R>(reader: R, _opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Aiff(StreamedAiffFile::new(reader)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        opts.check_codec(crate::Format::Aiff, &[crate::Codec::Pcm, crate::Codec::Float])?;
        Self::write_to(BufWriter::with_capacity(opts.get_buffer_bytes(), file), audio, opts)
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        opts.check_codec(crate::Format::Aiff, &[crate::Codec::Pcm, crate::Codec::Float])?;
        let encoding = encoding_for::<T>(opts)?;
        if encoding == Encoding::of(crate::validated_sample_type_of::<T>()?) {
            return write_aiff(writer, audio);
        }
        // The AIFF writer stores the audio's own type: convert first.
        with_encoding!(encoding, U => {
            use audio_samples::AudioTypeConversion;
            write_aiff(writer, &audio.to_format::<U>())
        })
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
        opts.check_codec(crate::Format::Aiff, &[crate::Codec::Pcm, crate::Codec::Float])?;
        Ok(StreamedAudioWriter::Aiff(StreamedAiffWriter::new(
            writer,
            channels,
            sample_rate,
            encoding_for::<T>(opts)?.sample_type(),
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let aiff_file = parse(src)?;
        let info = aiff_file.base_info()?;
        let interleaved_vec = aiff_file.read::<T>()?.to_interleaved_vec();
        Ok((interleaved_vec, info))
    }
}

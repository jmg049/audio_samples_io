//! FLAC in the format registry.

use std::fs::File;
use std::io::{BufReader, Write};

use audio_samples::{AudioSamples, I24, traits::StandardSample};

use crate::WriteSeek;
use crate::error::Result;
use crate::flac::{FlacFile, StreamedFlacFile, StreamedFlacWriter};
use crate::options::{Encoding, ReadOptions, WriteOptions};
use crate::registry::{Backend, Source, read_stream_range};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::AudioFileRead;
use crate::types::ValidatedSampleType;

/// The FLAC backend.
pub(crate) struct FlacBackend;

/// How a FLAC write stores samples: as FLAC's rule for the audio's own type (16 bits for `i16`,
/// 24 bits otherwise), or 16 or 24 bits as `opts` asks.
#[derive(Clone, Copy)]
enum Store {
    Native,
    Bits16,
    Bits24,
}

fn store(opts: &WriteOptions) -> Result<Store> {
    match opts.get_encoding() {
        None => Ok(Store::Native),
        Some(Encoding::Pcm16) => Ok(Store::Bits16),
        Some(Encoding::Pcm24) => Ok(Store::Bits24),
        Some(other) => Err(crate::Error::unsupported(
            Some(crate::Format::Flac),
            format!("FLAC stores 16 or 24 bits per sample, not {other:?}"),
        )),
    }
}

/// A streamed reader over the file behind `src`.
pub(crate) fn open_buffered(src: Source<'_>) -> Result<StreamedFlacFile<BufReader<File>>> {
    let len = src.len()?;
    let (file, path) = src.into_parts()?;
    let mut flac = StreamedFlacFile::new_with_path(BufReader::new(file), path.to_path_buf())?;
    flac.set_bitrate_from_len(len);
    Ok(flac)
}

impl Backend for FlacBackend {
    fn info(src: Source<'_>, _opts: &ReadOptions) -> Result<crate::AudioInfo> {
        let len = src.len()?;
        let mut flac = StreamedFlacFile::new(src.reader(len))?;
        // When STREAMINFO leaves the length out, the end of the file gives it.
        flac.find_length_from_end()?;
        flac.set_bitrate_from_len(len);
        Ok(crate::AudioReader::info(&flac).clone())
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        if let Some((start, end)) = opts.range() {
            return read_stream_range(&mut open_buffered(src)?, start, end);
        }
        let (file, path) = src.into_parts()?;
        let flac_file = FlacFile::from_file(file, path.to_path_buf())?;
        let samples = flac_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_stream(src: Source<'_>, _opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Flac(open_buffered(src)?))
    }

    fn open_reader<R>(reader: R, _opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Flac(StreamedFlacFile::new(reader)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        opts.check_codec(crate::Format::Flac, &[crate::Codec::Flac])?;
        let (buffer, level, md5) = (opts.get_buffer_bytes(), opts.get_flac_level()?, opts.get_flac_md5());
        match store(opts)? {
            Store::Native => crate::flac::flac_file::write_flac_file::<T, T>(file, buffer, audio, level, md5),
            Store::Bits16 => crate::flac::flac_file::write_flac_file::<T, i16>(file, buffer, audio, level, md5),
            Store::Bits24 => crate::flac::flac_file::write_flac_file::<T, I24>(file, buffer, audio, level, md5),
        }
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        opts.check_codec(crate::Format::Flac, &[crate::Codec::Flac])?;
        let (level, md5) = (opts.get_flac_level()?, opts.get_flac_md5());
        match store(opts)? {
            Store::Native => crate::flac::flac_file::write_flac_to::<W, T, T>(writer, audio, level, md5),
            Store::Bits16 => crate::flac::flac_file::write_flac_to::<W, T, i16>(writer, audio, level, md5),
            Store::Bits24 => crate::flac::flac_file::write_flac_to::<W, T, I24>(writer, audio, level, md5),
        }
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
        opts.check_codec(crate::Format::Flac, &[crate::Codec::Flac])?;
        let sample_type = match store(opts)? {
            Store::Native => crate::validated_sample_type_of::<T>()?,
            Store::Bits16 => ValidatedSampleType::I16,
            Store::Bits24 => ValidatedSampleType::I24,
        };
        Ok(StreamedAudioWriter::Flac(StreamedFlacWriter::new(
            writer,
            channels,
            sample_rate,
            sample_type,
            opts.get_flac_level()?,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let (file, path) = src.into_parts()?;
        let flac_file = FlacFile::from_file(file, path.to_path_buf())?;
        let mut info = flac_file.base_info()?;
        // A stream cut short holds fewer frames than STREAMINFO says: the decoded samples count.
        let audio = flac_file.read::<T>()?;
        let interleaved = audio.to_interleaved_vec();
        info.total_samples = interleaved.len().get();
        Ok((interleaved, info))
    }
}

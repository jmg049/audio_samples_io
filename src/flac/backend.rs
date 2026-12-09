//! FLAC in the format registry.

use std::fs::File;
use std::io::{BufReader, Write};

use audio_samples::{AudioSamples, ConvertFrom, ConvertTo, traits::StandardSample};

use crate::error::AudioIOResult;
use crate::flac::{CompressionLevel, FlacFile, StreamedFlacFile, StreamedFlacWriter};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::{AudioFile, AudioFileMetadata, AudioFileRead};
use crate::types::{BaseAudioInfo, OpenOptions, ValidatedSampleType, WriteOptions};
use crate::WriteSeek;

/// The FLAC backend.
pub(crate) struct FlacBackend;

/// A streamed reader over the file behind `src`.
pub(crate) fn open_buffered(src: Source<'_>) -> AudioIOResult<StreamedFlacFile<BufReader<File>>> {
    StreamedFlacFile::new_with_path(BufReader::new(src.file), src.path.to_path_buf())
}

/// A `StreamedFlacWriter` for samples of type `T` at the default compression level.
pub(crate) fn writer_for_type<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedFlacWriter<W>>
where
    T: StandardSample + 'static,
    W: WriteSeek,
{
    let sample_type = crate::validated_sample_type_of::<T>()?;
    StreamedFlacWriter::new(writer, channels, sample_rate, sample_type, CompressionLevel::default())
}

impl Backend for FlacBackend {
    fn info(src: Source<'_>) -> AudioIOResult<BaseAudioInfo> {
        let len = src.len()?;
        let mut flac = StreamedFlacFile::new(src.reader(len))?;
        // When STREAMINFO leaves the length out, the end of the file gives it.
        flac.find_length_from_end()?;
        flac.base_info()
    }

    fn native_type(src: Source<'_>) -> AudioIOResult<ValidatedSampleType> {
        let flac_file = FlacFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())?;
        let info = flac_file.base_info()?;
        ValidatedSampleType::try_from(info.sample_type).map_err(|_| {
            crate::AudioIOError::unsupported_format(format!("Unsupported native sample type: {:?}", info.sample_type))
        })
    }

    fn read<T>(src: Source<'_>) -> AudioIOResult<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let flac_file = FlacFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())?;
        let samples = flac_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_file(src: Source<'_>) -> AudioIOResult<Box<dyn AudioFile>> {
        Ok(Box::new(FlacFile::from_file(
            src.file,
            src.path.to_path_buf(),
            OpenOptions::default(),
        )?))
    }

    fn open_stream(src: Source<'_>) -> AudioIOResult<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Flac(open_buffered(src)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        crate::flac::flac_file::write_flac_file::<T, T>(
            file,
            opts.write_buf_capacity,
            audio,
            CompressionLevel::default(),
            true,
        )
    }

    fn write_file_as<T, U>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + ConvertTo<U> + ConvertFrom<U> + Sync + 'static,
        U: StandardSample + 'static,
    {
        crate::flac::flac_file::write_flac_file::<T, U>(
            file,
            opts.write_buf_capacity,
            audio,
            CompressionLevel::default(),
            true,
        )
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, _opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        crate::flac::write_flac(writer, audio, CompressionLevel::default())
    }

    fn create_stream<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: WriteSeek,
    {
        Ok(StreamedAudioWriter::Flac(writer_for_type::<T, W>(
            writer,
            channels,
            sample_rate,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> AudioIOResult<(non_empty_slice::NonEmptyVec<T>, BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let flac_file = FlacFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())?;
        let mut info = flac_file.base_info()?;
        // A stream cut short holds fewer frames than STREAMINFO says: the decoded samples count.
        let audio = flac_file.read::<T>()?;
        let interleaved = audio.to_interleaved_vec();
        info.total_samples = interleaved.len().get();
        Ok((interleaved, info))
    }
}

//! AIFF in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::aiff::{AiffFile, StreamedAiffFile, StreamedAiffWriter, write_aiff};
use crate::error::AudioIOResult;
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::{AudioFile, AudioFileMetadata, AudioFileRead};
use crate::types::{BaseAudioInfo, OpenOptions, ValidatedSampleType, WriteOptions};
use crate::WriteSeek;

/// The AIFF backend.
pub(crate) struct AiffBackend;

/// The parsed file behind `src`.
fn parse(src: Source<'_>) -> AudioIOResult<AiffFile<'static>> {
    AiffFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())
}

impl Backend for AiffBackend {
    fn info(src: Source<'_>) -> AudioIOResult<BaseAudioInfo> {
        parse(src)?.base_info()
    }

    fn native_type(src: Source<'_>) -> AudioIOResult<ValidatedSampleType> {
        Ok(parse(src)?.sample_type())
    }

    fn read<T>(src: Source<'_>) -> AudioIOResult<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let aiff_file = parse(src)?;
        let samples = aiff_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_file(src: Source<'_>) -> AudioIOResult<Box<dyn AudioFile>> {
        Ok(Box::new(parse(src)?))
    }

    fn open_stream(src: Source<'_>) -> AudioIOResult<StreamedAudioReader<BufReader<File>>> {
        let reader = BufReader::new(src.file);
        Ok(StreamedAudioReader::Aiff(StreamedAiffFile::new_with_path(
            reader,
            src.path.to_path_buf(),
        )?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        write_aiff(BufWriter::with_capacity(opts.write_buf_capacity, file), audio)
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, _opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_aiff(writer, audio)
    }

    fn create_stream<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: WriteSeek,
    {
        Ok(StreamedAudioWriter::Aiff(StreamedAiffWriter::new(
            writer,
            channels,
            sample_rate,
            crate::validated_sample_type_of::<T>()?,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> AudioIOResult<(non_empty_slice::NonEmptyVec<T>, BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let aiff_file = parse(src)?;
        let info = aiff_file.base_info()?;
        let interleaved_vec = aiff_file.read::<T>()?.to_interleaved_vec();
        Ok((interleaved_vec, info))
    }
}

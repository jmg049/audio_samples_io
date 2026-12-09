//! Ogg Opus in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::error::AudioIOResult;
use crate::opus::{DEFAULT_BITRATE, OpusFile, StreamedOpusFile, StreamedOpusWriter, write_opus};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::{AudioFile, AudioFileMetadata, AudioFileRead};
use crate::types::{BaseAudioInfo, ValidatedSampleType, WriteOptions};
use crate::WriteSeek;

/// The Ogg Opus backend.
pub(crate) struct OpusBackend;

/// A streamed reader over the file behind `src`.
pub(crate) fn open_buffered(src: Source<'_>) -> AudioIOResult<StreamedOpusFile<BufReader<File>>> {
    StreamedOpusFile::new_with_path(BufReader::new(src.file), src.path.to_path_buf())
}

/// The whole file behind `src`, read into memory.
fn load(mut src: Source<'_>) -> AudioIOResult<OpusFile> {
    let len = usize::try_from(src.len()?).unwrap_or(0);
    let mut data = Vec::with_capacity(len);
    src.file.read_to_end(&mut data)?;
    OpusFile::from_bytes(data, src.path.to_path_buf())
}

impl Backend for OpusBackend {
    fn info(src: Source<'_>) -> AudioIOResult<BaseAudioInfo> {
        // The headers and the last page only.
        open_buffered(src)?.base_info()
    }

    fn native_type(_src: Source<'_>) -> AudioIOResult<ValidatedSampleType> {
        // Opus decodes to f32.
        Ok(ValidatedSampleType::F32)
    }

    fn read<T>(src: Source<'_>) -> AudioIOResult<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let opus_file = load(src)?;
        let samples = opus_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_file(src: Source<'_>) -> AudioIOResult<Box<dyn AudioFile>> {
        Ok(Box::new(load(src)?))
    }

    fn open_stream(src: Source<'_>) -> AudioIOResult<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Opus(open_buffered(src)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        write_opus(
            BufWriter::with_capacity(opts.write_buf_capacity, file),
            audio,
            DEFAULT_BITRATE,
        )
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, _opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_opus(writer, audio, DEFAULT_BITRATE)
    }

    fn create_stream<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: WriteSeek,
    {
        Ok(StreamedAudioWriter::Opus(StreamedOpusWriter::new(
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
        let opus_file = load(src)?;
        let info = opus_file.base_info()?;
        let interleaved_vec = opus_file.read::<T>()?.to_interleaved_vec();
        Ok((interleaved_vec, info))
    }
}

//! WAV in the format registry.

use std::any::TypeId;
use std::fs::File;
use std::io::{BufReader, Write};

use audio_samples::{
    AudioSamples, ConvertFrom, ConvertTo, I24,
    traits::StandardSample,
};

use crate::error::{AudioIOError, AudioIOResult};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::{AudioFile, AudioFileRead};
use crate::types::{BaseAudioInfo, OpenOptions, ValidatedSampleType, WriteOptions};
use crate::wav::wav_file::{WavMetadata, wav_header_from};
use crate::wav::{StreamedWavFile, StreamedWavWriter, WavFile};
use crate::WriteSeek;

/// The WAV backend.
pub(crate) struct WavBackend;

/// The header of the file behind `src`.
fn header(src: &Source<'_>) -> AudioIOResult<BaseAudioInfo> {
    let len = src.len()?;
    wav_header_from(src.head(), &src.file, len).map(|(info, _, _)| info)
}

/// A streamed reader over the file behind `src`, buffered by its [`StreamPlan`](crate::StreamPlan).
pub(crate) fn open_buffered(src: Source<'_>) -> AudioIOResult<StreamedWavFile<BufReader<File>>> {
    let plan = crate::fastio::stream_plan(&src.file);
    // A standard buffered reader passes requests of its capacity and more straight through, so
    // the large buffer of the `StreamPlan` is used only where the plan never reads straight into
    // the caller's memory (off the disk on ext4 and xfs).
    let capacity = if plan.direct_min == usize::MAX {
        plan.buffer
    } else {
        8 * 1024
    };
    StreamedWavFile::new_with_len(
        BufReader::with_capacity(capacity, src.file),
        src.path.to_path_buf(),
        plan.len,
    )
}

/// A `StreamedWavWriter` that stores samples of type `T`.
pub(crate) fn writer_for_type<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedWavWriter<W>>
where
    T: StandardSample + 'static,
    W: WriteSeek,
{
    let type_id = TypeId::of::<T>();
    match type_id {
        id if id == TypeId::of::<u8>() => StreamedWavWriter::new_u8(writer, channels, sample_rate),
        id if id == TypeId::of::<i16>() => StreamedWavWriter::new_i16(writer, channels, sample_rate),
        id if id == TypeId::of::<I24>() => StreamedWavWriter::new_i24(writer, channels, sample_rate),
        id if id == TypeId::of::<i32>() => StreamedWavWriter::new_i32(writer, channels, sample_rate),
        id if id == TypeId::of::<f32>() => StreamedWavWriter::new_f32(writer, channels, sample_rate),
        id if id == TypeId::of::<f64>() => StreamedWavWriter::new_f64(writer, channels, sample_rate),
        _ => Err(AudioIOError::unsupported_format(format!(
            "No WAV encoding for sample type (TypeId: {type_id:?})"
        ))),
    }
}

impl Backend for WavBackend {
    fn info(src: Source<'_>) -> AudioIOResult<BaseAudioInfo> {
        // Header only: the file is neither mapped nor read further.
        header(&src)
    }

    fn native_type(src: Source<'_>) -> AudioIOResult<ValidatedSampleType> {
        let info = header(&src)?;
        ValidatedSampleType::try_from(info.sample_type).map_err(|_| {
            AudioIOError::unsupported_format(format!("Unsupported native sample type: {:?}", info.sample_type))
        })
    }

    fn read<T>(src: Source<'_>) -> AudioIOResult<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        #[cfg(all(any(unix, windows), target_endian = "little"))]
        if let Some(samples) = crate::wav::wav_file::read_direct::<T>(&src.file, src.head(), src.len()?) {
            return Ok(samples);
        }
        let wav_file = WavFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())?;
        let samples = wav_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_file(src: Source<'_>) -> AudioIOResult<Box<dyn AudioFile>> {
        Ok(Box::new(WavFile::from_file(
            src.file,
            src.path.to_path_buf(),
            OpenOptions::default(),
        )?))
    }

    fn open_stream(src: Source<'_>) -> AudioIOResult<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Wav(open_buffered(src)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
    {
        crate::wav::wav_file::write_wav_file(file, audio, opts, &WavMetadata::default())
    }

    fn write_file_as<T, U>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + ConvertTo<U> + ConvertFrom<U> + Sync + 'static,
        U: StandardSample + 'static,
    {
        crate::wav::wav_file::write_wav_file_as::<T, U>(file, audio, opts, &WavMetadata::default())
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> AudioIOResult<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        crate::wav::wav_file::write_wav(writer, audio, opts)
    }

    fn create_stream<T, W>(writer: W, channels: u16, sample_rate: u32) -> AudioIOResult<StreamedAudioWriter<W>>
    where
        T: StandardSample + 'static,
        W: WriteSeek,
    {
        Ok(StreamedAudioWriter::Wav(writer_for_type::<T, W>(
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
        use crate::traits::AudioFileMetadata;

        // Samples of the file's own type are read straight into the vector.
        #[cfg(target_endian = "little")]
        if TypeId::of::<T>() != TypeId::of::<I24>()
            && let Some(result) = read_native_interleaved::<T>(&src)?
        {
            return Ok(result);
        }

        // General path: type conversion, I24, big-endian, companded and ADPCM data.
        let wav_file = WavFile::from_file(src.file, src.path.to_path_buf(), OpenOptions::default())?;
        let info = wav_file.base_info()?;
        let fmt_chunk = wav_file.fmt_chunk();
        if fmt_chunk.format_code().is_adpcm() || fmt_chunk.companding().is_some() {
            // Companded and ADPCM data are decoded to 16-bit linear PCM, then converted.
            let interleaved_vec = wav_file.read::<T>()?.to_interleaved_vec();
            return Ok((interleaved_vec, info));
        }
        let data_chunk = wav_file.data();
        let interleaved_vec = match wav_file.sample_type() {
            ValidatedSampleType::U8 => data_chunk.read_samples::<u8, T>(),
            ValidatedSampleType::I16 => data_chunk.read_samples::<i16, T>(),
            ValidatedSampleType::I24 => data_chunk.read_samples::<I24, T>(),
            ValidatedSampleType::I32 => data_chunk.read_samples::<i32, T>(),
            ValidatedSampleType::F32 => data_chunk.read_samples::<f32, T>(),
            ValidatedSampleType::F64 => data_chunk.read_samples::<f64, T>(),
        }?;
        Ok((interleaved_vec, info))
    }
}

/// The samples of a linear PCM or float file whose sample type is `T`, read straight into a
/// vector. `None` when the file is compressed or of another type, for the general path.
#[cfg(all(feature = "numpy", target_endian = "little"))]
fn read_native_interleaved<T>(
    src: &Source<'_>,
) -> AudioIOResult<Option<(non_empty_slice::NonEmptyVec<T>, BaseAudioInfo)>>
where
    T: StandardSample + 'static,
{
    use crate::wav::wav_file::WavEncoding;

    let len = src.len()?;
    let Ok((info, offset, encoding)) = wav_header_from(src.head(), &src.file, len) else {
        return Ok(None);
    };
    if encoding != WavEncoding::Linear || info.sample_type != T::SAMPLE_TYPE {
        return Ok(None);
    }
    let total_samples = info.total_samples;
    let Some(byte_count) = total_samples.checked_mul(std::mem::size_of::<T>()) else {
        return Ok(None);
    };
    if offset.checked_add(byte_count as u64).is_none_or(|end| end > len) {
        return Ok(None);
    }
    let mut vec: Vec<T> = Vec::with_capacity(total_samples);
    // SAFETY: the capacity holds `total_samples` values of T, `byte_count` bytes; they are only
    // read after the read below fills them.
    let bytes = unsafe { std::slice::from_raw_parts_mut(vec.as_mut_ptr().cast::<u8>(), byte_count) };
    if crate::fastio::read_exact_at(&src.file, offset, bytes).is_err() {
        return Ok(None);
    }
    // SAFETY: T is a plain numeric type and the read wrote every byte of the first
    // `total_samples` values.
    unsafe { vec.set_len(total_samples) };
    Ok(non_empty_slice::NonEmptyVec::try_from(vec)
        .ok()
        .map(|nev| (nev, info)))
}

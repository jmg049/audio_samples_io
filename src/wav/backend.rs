//! WAV in the format registry.

use std::any::TypeId;
use std::fs::File;
use std::io::{BufReader, Write};

use audio_samples::{AudioSamples, I24, traits::StandardSample};

use crate::WriteSeek;
use crate::error::{Error, Result};
use crate::options::{ReadOptions, WriteOptions, encoding_for, with_encoding};
use crate::registry::{Backend, Source, read_stream_range};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::AudioFileRead;
#[cfg(feature = "numpy")]
use crate::types::ValidatedSampleType;
use crate::wav::wav_file::{WavMetadata, wav_header_from};
use crate::wav::{StreamedWavFile, StreamedWavWriter, WavFile};

/// The WAV backend.
pub(crate) struct WavBackend;

/// The header of the file behind `src`.
fn header(src: &Source<'_>) -> Result<crate::AudioInfo> {
    let len = src.len()?;
    wav_header_from(src.head(), src.file(), len).map(|h| h.info)
}

/// The metadata `opts` asks for, or none.
fn metadata(opts: &WriteOptions) -> std::borrow::Cow<'_, WavMetadata> {
    match opts.get_wav_metadata() {
        Some(m) => std::borrow::Cow::Borrowed(m),
        None => std::borrow::Cow::Owned(WavMetadata::default()),
    }
}

/// A streamed reader over the file behind `src`, buffered by its [`StreamPlan`](crate::StreamPlan).
pub(crate) fn open_buffered(src: Source<'_>) -> Result<StreamedWavFile<BufReader<File>>> {
    let plan = crate::fastio::stream_plan(src.file());
    // A standard buffered reader passes requests of its capacity and more straight through, so
    // the large buffer of the `StreamPlan` is used only where the plan never reads straight into
    // the caller's memory (off the disk on ext4 and xfs).
    let capacity = if plan.direct_min == usize::MAX {
        plan.buffer
    } else {
        8 * 1024
    };
    let (file, path) = src.into_parts()?;
    StreamedWavFile::new_with_len(BufReader::with_capacity(capacity, file), path.to_path_buf(), plan.len)
}

/// A `StreamedWavWriter` that stores samples of type `T`.
pub(crate) fn writer_for_type<T, W>(writer: W, channels: u16, sample_rate: u32) -> Result<StreamedWavWriter<W>>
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
        _ => Err(Error::unsupported_format(format!(
            "No WAV encoding for sample type (TypeId: {type_id:?})"
        ))),
    }
}

impl Backend for WavBackend {
    fn info(src: Source<'_>, _opts: &ReadOptions) -> Result<crate::AudioInfo> {
        // Header only: the file is neither mapped nor read further.
        header(&src)
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        #[cfg(all(any(unix, windows), target_endian = "little"))]
        if let Some(read) = crate::wav::wav_file::read_direct::<T>(src.file(), src.head(), src.len()?, opts.range()) {
            return read;
        }
        if let Some((start, end)) = opts.range() {
            return read_stream_range(&mut open_buffered(src)?, start, end);
        }
        let (file, path) = src.into_parts()?;
        let wav_file = WavFile::from_file(file, path.to_path_buf())?;
        let samples = wav_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_stream(src: Source<'_>, _opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Wav(open_buffered(src)?))
    }

    fn open_reader<R>(reader: R, _opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Wav(StreamedWavFile::new(reader)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        opts.check_codec(crate::Format::Wav, &[crate::Codec::Pcm, crate::Codec::Float])?;
        let metadata = metadata(opts);
        match opts.get_encoding() {
            // The audio's own type: the same code path as with no options.
            None => crate::wav::wav_file::write_wav_file_as::<T, T>(file, audio, opts, &metadata),
            Some(encoding) => write_file_converted(file, audio, opts, &metadata, encoding),
        }
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        opts.check_codec(crate::Format::Wav, &[crate::Codec::Pcm, crate::Codec::Float])?;
        let metadata = metadata(opts);
        match opts.get_encoding() {
            // The audio's own type: the same code path as with no options.
            None => crate::wav::wav_file::write_wav_as::<T, T, W>(writer, audio, opts, &metadata),
            Some(encoding) => write_to_converted(writer, audio, opts, &metadata, encoding),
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
        opts.check_codec(crate::Format::Wav, &[crate::Codec::Pcm, crate::Codec::Float])?;
        let mut stream = with_encoding!(encoding_for::<T>(opts)?, U => {
            writer_for_type::<U, W>(writer, channels, sample_rate)?
        });
        if let Some(metadata) = opts.get_wav_metadata() {
            stream.set_metadata(metadata)?;
        }
        Ok(StreamedAudioWriter::Wav(stream))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        // Samples of the file's own type are read straight into the vector.
        #[cfg(target_endian = "little")]
        if TypeId::of::<T>() != TypeId::of::<I24>()
            && let Some(result) = read_native_interleaved::<T>(&src)?
        {
            return Ok(result);
        }

        // General path: type conversion, I24, big-endian, companded and ADPCM data.
        let (file, path) = src.into_parts()?;
        let wav_file = WavFile::from_file(file, path.to_path_buf())?;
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

/// [`Backend::write_file`] storing `encoding`; kept out of line so that the default path compiles
/// as it does without options.
#[inline(never)]
fn write_file_converted<T>(
    file: &mut File,
    audio: &AudioSamples<'_, T>,
    opts: &WriteOptions,
    metadata: &WavMetadata,
    encoding: crate::Encoding,
) -> Result<()>
where
    T: StandardSample + 'static,
{
    with_encoding!(encoding, U => crate::wav::wav_file::write_wav_file_as::<T, U>(file, audio, opts, metadata))
}

/// [`Backend::write_to`] storing `encoding`; kept out of line as [`write_file_converted`] is.
#[inline(never)]
fn write_to_converted<T, W>(
    writer: W,
    audio: &AudioSamples<'_, T>,
    opts: &WriteOptions,
    metadata: &WavMetadata,
    encoding: crate::Encoding,
) -> Result<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    with_encoding!(encoding, U => crate::wav::wav_file::write_wav_as::<T, U, W>(writer, audio, opts, metadata))
}

/// The samples of a linear PCM or float file whose sample type is `T`, read straight into a
/// vector. `None` when the file is compressed or of another type, for the general path.
#[cfg(all(feature = "numpy", target_endian = "little"))]
fn read_native_interleaved<T>(
    src: &Source<'_>,
) -> Result<Option<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>>
where
    T: StandardSample + 'static,
{
    use crate::wav::wav_file::WavEncoding;

    let len = src.len()?;
    let Ok(crate::wav::wav_file::WavHeader {
        base: info,
        offset,
        encoding,
        ..
    }) = wav_header_from(src.head(), src.file(), len)
    else {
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
    if crate::fastio::read_exact_at(src.file(), offset, bytes).is_err() {
        return Ok(None);
    }
    // SAFETY: T is a plain numeric type and the read wrote every byte of the first
    // `total_samples` values.
    unsafe { vec.set_len(total_samples) };
    Ok(non_empty_slice::NonEmptyVec::try_from(vec).ok().map(|nev| (nev, info)))
}

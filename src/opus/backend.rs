//! Ogg Opus in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::error::Result;
use crate::opus::{DEFAULT_BITRATE, OpusFile, StreamedOpusFile, StreamedOpusWriter, write_opus};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::{AudioFile, AudioFileRead};
use crate::types::{ValidatedSampleType, WriteOptions};
use crate::WriteSeek;

/// The Ogg Opus backend.
pub(crate) struct OpusBackend;

/// An error unless the Ogg file behind `src` holds Opus, the one Ogg codec read here.
fn require_opus(src: &Source<'_>) -> Result<()> {
    // The first page of an Ogg Opus file holds one packet, `OpusHead`, after the 27-byte page
    // header and the 1-byte segment table.
    match src.head().get(28..36) {
        Some(b"OpusHead") => Ok(()),
        _ if src.head().starts_with(b"OggS") => {
            let codec = match src.head().get(29..35) {
                Some(b"vorbis") => "Vorbis",
                Some(b"FLAC\x01\x00") | Some(b"FLAC\x01\x01") => "FLAC",
                _ => "a codec other than Opus",
            };
            Err(crate::Error::unsupported(
                Some(crate::Format::Ogg),
                format!("this Ogg file holds {codec}; only Ogg Opus is read"),
            ))
        },
        // Not Ogg at all: the Opus parser reports what is wrong.
        _ => Ok(()),
    }
}

/// A streamed reader over the file behind `src`.
pub(crate) fn open_buffered(src: Source<'_>) -> Result<StreamedOpusFile<BufReader<File>>> {
    require_opus(&src)?;
    StreamedOpusFile::new_with_path(BufReader::new(src.file), src.path.to_path_buf())
}

/// The whole file behind `src`, read into memory.
fn load(mut src: Source<'_>) -> Result<OpusFile> {
    require_opus(&src)?;
    let len = usize::try_from(src.len()?).unwrap_or(0);
    let mut data = Vec::with_capacity(len);
    src.file.read_to_end(&mut data)?;
    OpusFile::from_bytes(data, src.path.to_path_buf())
}

impl Backend for OpusBackend {
    fn info(src: Source<'_>) -> Result<crate::AudioInfo> {
        // The headers and the last page only.
        Ok(crate::AudioReader::info(&open_buffered(src)?).clone())
    }

    fn native_type(src: Source<'_>) -> Result<ValidatedSampleType> {
        require_opus(&src)?;
        // Opus decodes to f32.
        Ok(ValidatedSampleType::F32)
    }

    fn read<T>(src: Source<'_>) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        let opus_file = load(src)?;
        let samples = opus_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_file(src: Source<'_>) -> Result<Box<dyn AudioFile>> {
        Ok(Box::new(load(src)?))
    }

    fn open_stream(src: Source<'_>) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Opus(open_buffered(src)?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        write_opus(
            BufWriter::with_capacity(opts.write_buf_capacity, file),
            audio,
            DEFAULT_BITRATE,
        )
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, _opts: WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_opus(writer, audio, DEFAULT_BITRATE)
    }

    fn create_stream<T, W>(writer: W, channels: u16, sample_rate: u32) -> Result<StreamedAudioWriter<W>>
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
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let opus_file = load(src)?;
        let info = opus_file.base_info()?;
        let interleaved_vec = opus_file.read::<T>()?.to_interleaved_vec();
        Ok((interleaved_vec, info))
    }
}

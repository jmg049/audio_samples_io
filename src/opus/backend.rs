//! Ogg Opus in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use crate::error::Result;
use crate::opus::{DEFAULT_BITRATE, OpusFile, StreamedOpusFile, StreamedOpusWriter, write_opus};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};
use crate::traits::AudioFileRead;
use crate::options::{Bitrate, ReadOptions, WriteOptions};
use crate::registry::read_stream_range;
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

/// The Opus read options `opts` asks for.
fn read_options(opts: &ReadOptions) -> crate::opus::OpusReadOptions {
    crate::opus::OpusReadOptions {
        sample_rate: opts.opus_decode_rate(),
    }
}

/// The bit rate `opts` asks for, for `channels` channels.
fn bitrate(opts: &WriteOptions, channels: u32) -> Result<u32> {
    if let Some(codec) = opts.get_codec()
        && codec != crate::Codec::Opus
    {
        return Err(crate::Error::unsupported(
            Some(crate::Format::Ogg),
            format!("Ogg is written with Opus; {codec} is not supported"),
        ));
    }
    Ok(match opts.get_bitrate() {
        None => DEFAULT_BITRATE,
        Some(Bitrate::Constant(b) | Bitrate::Average(b)) => b,
        Some(Bitrate::Quality(q)) => {
            if !(0.0..=1.0).contains(&q) {
                return Err(crate::Error::invalid_input(format!("quality {q} is not in 0 to 1")));
            }
            // 16 kb/s per channel at 0 to 160 kb/s per channel at 1.
            ((16_000.0 + 144_000.0 * f64::from(q)) * f64::from(channels)).round() as u32
        },
    })
}

/// A streamed reader over the file behind `src`.
fn open_buffered_with(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedOpusFile<BufReader<File>>> {
    require_opus(&src)?;
    StreamedOpusFile::with_options(BufReader::new(src.file), src.path.to_path_buf(), read_options(opts))
}

/// The whole file behind `src`, read into memory.
fn load(mut src: Source<'_>, opts: &ReadOptions) -> Result<OpusFile> {
    require_opus(&src)?;
    let len = usize::try_from(src.len()?).unwrap_or(0);
    let mut data = Vec::with_capacity(len);
    src.file.read_to_end(&mut data)?;
    OpusFile::from_bytes_with_options(data, src.path.to_path_buf(), read_options(opts))
}

impl Backend for OpusBackend {
    fn info(src: Source<'_>, opts: &ReadOptions) -> Result<crate::AudioInfo> {
        // The headers and the last page only.
        Ok(crate::AudioReader::info(&open_buffered_with(src, opts)?).clone())
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        if let Some((start, end)) = opts.range() {
            return read_stream_range(&mut open_buffered_with(src, opts)?, start, end);
        }
        let opus_file = load(src, opts)?;
        let samples = opus_file.read::<T>()?;
        Ok(samples.into_owned())
    }

    fn open_stream(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Opus(open_buffered_with(src, opts)?))
    }

    fn open_reader<R>(reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Opus(StreamedOpusFile::with_options(
            reader,
            std::path::PathBuf::from("<stream>"),
            read_options(opts),
        )?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        Self::write_to(BufWriter::with_capacity(opts.get_buffer_bytes(), file), audio, opts)
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_opus(writer, audio, bitrate(opts, audio.num_channels().get())?)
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
        Ok(StreamedAudioWriter::Opus(StreamedOpusWriter::with_bitrate(
            writer,
            channels,
            sample_rate,
            bitrate(opts, u32::from(channels))?,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let opus_file = load(src, &ReadOptions::default())?;
        let info = opus_file.base_info()?;
        let interleaved_vec = opus_file.read::<T>()?.to_interleaved_vec();
        Ok((interleaved_vec, info))
    }
}

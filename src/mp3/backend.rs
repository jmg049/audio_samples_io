//! MP3 in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use super::StreamedMp3File;
use super::writer::{StreamedMp3Writer, write_mp3_to};
use crate::WriteSeek;
use crate::error::Result;
use crate::options::{ReadOptions, WriteOptions};
use crate::registry::{Backend, Source, read_stream_range};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};

/// The MP3 backend.
pub(crate) struct Mp3Backend;

/// The whole file behind `src`, or the range `opts` names. A whole read lists the frames first
/// when the header gives no length, so the result is allocated once.
fn read_file<T>(src: Source<'_>, opts: &ReadOptions) -> Result<(AudioSamples<'static, T>, StreamedMp3File<File>)>
where
    T: StandardSample + 'static,
{
    let (start, end) = opts.range().unwrap_or((0, None));
    let whole = opts.range().is_none();
    let mut stream = StreamedMp3File::open(src.file, src.path.to_path_buf(), opts.is_gapless(), whole)?;
    let audio = read_stream_range(&mut stream, start, end)?;
    Ok((audio, stream))
}

impl Backend for Mp3Backend {
    fn info(src: Source<'_>, opts: &ReadOptions) -> Result<crate::AudioInfo> {
        // The headers at the start and the tags at the end; the frame headers too when no
        // header gives the length.
        let len = src.len()?;
        let stream = StreamedMp3File::open(src.reader(len), src.path.to_path_buf(), opts.is_gapless(), true)?;
        Ok(crate::AudioReader::info(&stream).clone())
    }

    fn read<T>(src: Source<'_>, opts: &ReadOptions) -> Result<AudioSamples<'static, T>>
    where
        T: StandardSample + 'static,
    {
        read_file(src, opts).map(|(audio, _)| audio)
    }

    fn open_stream(src: Source<'_>, opts: &ReadOptions) -> Result<StreamedAudioReader<BufReader<File>>> {
        Ok(StreamedAudioReader::Mp3(StreamedMp3File::with_options(
            BufReader::new(src.file),
            src.path.to_path_buf(),
            opts,
        )?))
    }

    fn open_reader<R>(reader: R, opts: &ReadOptions) -> Result<StreamedAudioReader<R>>
    where
        R: crate::ReadSeek,
    {
        Ok(StreamedAudioReader::Mp3(StreamedMp3File::with_options(
            reader,
            std::path::PathBuf::from("<stream>"),
            opts,
        )?))
    }

    fn write_file<T>(file: &mut File, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
    {
        let writer = BufWriter::with_capacity(opts.get_buffer_bytes().max(64 * 1024), file);
        let channels = u16::try_from(audio.num_channels().get()).unwrap_or(u16::MAX);
        let mut mp3 = StreamedMp3Writer::new(writer, channels, audio.sample_rate().get(), opts)?;
        mp3.write_audio(audio)?;
        let mut writer = crate::AudioWriter::finish(mp3)?;
        writer.flush()?;
        Ok(())
    }

    fn write_to<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
    where
        T: StandardSample + 'static,
        W: Write,
    {
        write_mp3_to(writer, audio, opts)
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
        Ok(StreamedAudioWriter::Mp3(StreamedMp3Writer::new(
            writer,
            channels,
            sample_rate,
            opts,
        )?))
    }

    #[cfg(feature = "numpy")]
    fn read_interleaved<T>(src: Source<'_>) -> Result<(non_empty_slice::NonEmptyVec<T>, crate::BaseAudioInfo)>
    where
        T: StandardSample + 'static,
    {
        let (audio, stream) = read_file::<T>(src, &ReadOptions::default())?;
        Ok((audio.to_interleaved_vec(), stream.base_audio_info()))
    }
}

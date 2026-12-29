//! MP3 in the format registry.

use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};

use audio_samples::{AudioSamples, traits::StandardSample};

use super::StreamedMp3File;
use super::writer::{StreamedMp3Writer, write_mp3_to};
use crate::WriteSeek;
use crate::error::Result;
use crate::options::{ReadOptions, WriteOptions};
use crate::registry::{Backend, Source};
use crate::streaming::{StreamedAudioReader, StreamedAudioWriter};

/// The MP3 backend.
pub(crate) struct Mp3Backend;

/// MP3 bytes a decode thread should have at least: below this, threads cost more than they save.
const MIN_BYTES_PER_THREAD: usize = 256 * 1024;

/// The whole file behind `src`, or the range `opts` names. A whole read lists the frames first
/// when the header gives no length, so the result is allocated once; a large file is read into
/// memory and decoded on several threads. Samples are kept in the file's interleaved order (a
/// column-major array, as WAV reads give), which saves a pass over them.
fn read_file<T>(src: Source<'_>, opts: &ReadOptions) -> Result<(AudioSamples<'static, T>, crate::BaseAudioInfo)>
where
    T: StandardSample + 'static,
{
    let whole = opts.range().is_none();
    let len = usize::try_from(src.len()?).unwrap_or(usize::MAX);
    let (mut file, path) = src.into_parts()?;
    if whole && crate::fastio::decode_threads() > 1 && len >= 2 * MIN_BYTES_PER_THREAD {
        let permit = crate::fastio::ThreadsPermit::try_acquire();
        let threads = permit.threads(crate::fastio::decode_threads().min(len / MIN_BYTES_PER_THREAD));
        if threads > 1 {
            let mut bytes = Vec::with_capacity(len);
            file.read_to_end(&mut bytes)?;
            let stream = StreamedMp3File::open(
                Cursor::new(bytes.as_slice()),
                path.to_path_buf(),
                opts.is_gapless(),
                true,
            )?;
            return decode(stream, opts, Some((&bytes, threads)));
        }
    }
    let stream = StreamedMp3File::open(file, path.to_path_buf(), opts.is_gapless(), whole)?;
    decode(stream, opts, None)
}

/// The frames `opts` names from `stream`, on the threads `parallel` offers with the stream's bytes.
fn decode<R, T>(
    mut stream: StreamedMp3File<R>,
    opts: &ReadOptions,
    parallel: Option<(&[u8], usize)>,
) -> Result<(AudioSamples<'static, T>, crate::BaseAudioInfo)>
where
    R: crate::ReadSeek,
    T: StandardSample + 'static,
{
    let (start, end) = opts.range().unwrap_or((0, None));
    let total = crate::AudioReader::info(&stream).frames;
    let end = match (end, total) {
        (Some(e), Some(t)) => Some(e.min(t)),
        (e, t) => e.or(t),
    };
    if let Some(e) = end
        && start >= e
    {
        return Err(crate::Error::invalid_input(format!(
            "frames {start}..{e} hold no frame of this file"
        )));
    }
    if start > 0 {
        crate::AudioReader::seek(&mut stream, start)?;
    }
    let threaded = match parallel {
        Some((bytes, threads)) => stream.read_interleaved_parallel::<T>(bytes, threads)?,
        None => None,
    };
    let samples = match threaded {
        Some(samples) => samples,
        None => stream.read_interleaved::<T>(end.map(|e| e - start))?,
    };
    let channels = crate::AudioReader::info(&stream).channels;
    let rate = crate::AudioReader::info(&stream).sample_rate;
    let frames = samples.len() / channels.get() as usize;
    if frames == 0 {
        return Err(crate::Error::invalid_input(format!(
            "frame {start} is at or past the end"
        )));
    }
    let audio = if channels.get() == 1 {
        AudioSamples::new_mono(ndarray::Array1::from_vec(samples), rate)?
    } else {
        use ndarray::ShapeBuilder;
        let array = ndarray::Array2::from_shape_vec((channels.get() as usize, frames).f(), samples)
            .map_err(|e| crate::Error::malformed(Some(crate::Format::Mp3), format!("buffer shape: {e}")))?;
        AudioSamples::new_multi_channel(array, rate)?
    };
    Ok((audio, stream.base_audio_info()))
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
        let (file, path) = src.into_parts()?;
        Ok(StreamedAudioReader::Mp3(StreamedMp3File::with_options(
            BufReader::new(file),
            path.to_path_buf(),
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
        let (audio, info) = read_file::<T>(src, &ReadOptions::default())?;
        Ok((audio.to_interleaved_vec(), info))
    }
}

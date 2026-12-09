//! `open_streamed_any` and `StreamedAudioReader`: one streamed reader for WAV, FLAC and AIFF.

#![cfg(all(feature = "wav", feature = "flac", feature = "aiff"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use audio_samples::{AudioSamples, nzu, sample_rate};
use audio_samples_io::traits::AudioReader;
use audio_samples_io::{FileType, Format, StreamedAudioReader, open_streamed_any, read, write};

fn stereo_i16(frames: usize) -> AudioSamples<'static, i16> {
    let left: Vec<i16> = (0..frames).map(|i| ((i * 37) % 2000) as i16 - 1000).collect();
    let right: Vec<i16> = (0..frames).map(|i| ((i * 91) % 3000) as i16 - 1500).collect();
    let data = ndarray::Array2::from_shape_vec((2, frames), [left, right].concat()).expect("shape");
    AudioSamples::new_multi_channel(data, sample_rate!(22050)).expect("audio")
}

fn read_all<S: AudioReader>(stream: &mut S, chunk: usize) -> Vec<i16> {
    let info = stream.info().clone();
    let chunk = std::num::NonZeroUsize::new(chunk).expect("chunk");
    let mut buffer = AudioSamples::<i16>::zeros_multi(info.channels, chunk, info.sample_rate);
    let mut out = Vec::new();
    while stream.read_into(&mut buffer, chunk).expect("read") > 0 {
        out.extend(buffer.to_interleaved_vec().into_vec());
    }
    out
}

#[test]
fn every_format_reads_the_same_samples_as_a_whole_file_read() {
    let audio = stereo_i16(3001);
    let dir = tempfile::tempdir().expect("temp dir");
    for (ext, format) in [("wav", Format::Wav), ("flac", Format::Flac), ("aiff", Format::Aiff)] {
        let path = dir.path().join(format!("any.{ext}"));
        write(&path, &audio).expect("write");
        let expected = read::<_, i16>(&path).expect("read").to_interleaved_vec().into_vec();

        let mut stream = open_streamed_any(&path).expect("open");
        assert_eq!(stream.info().format, format);
        assert_eq!(stream.info().frames, Some(3001));
        assert_eq!(stream.info().channels.get(), 2);
        assert_eq!(read_all(&mut stream, 256), expected, "{ext}");

        // Seeking works through the enum too.
        stream.seek(3000).expect("seek");
        assert_eq!(read_all(&mut stream, 64), expected[6000..].to_vec(), "{ext} after seek");

        // A wrong buffer is refused, as by the wrapped reader.
        stream.seek(0).expect("seek to the start");
        let mut mono = AudioSamples::<i16>::zeros_mono(nzu!(16), sample_rate!(22050));
        assert!(stream.read_into(&mut mono, nzu!(16)).is_err());
        assert_eq!(stream.position(), 0);
    }
}

#[test]
fn reader_variants_wrap_in_memory_sources() {
    let audio = stereo_i16(500);
    let mut bytes = Vec::new();
    audio_samples_io::write_with(&mut bytes, &audio, FileType::WAV).expect("write");
    let wav = audio_samples_io::wav::StreamedWavFile::new(std::io::Cursor::new(bytes)).expect("open");
    let mut stream = StreamedAudioReader::Wav(wav);
    assert_eq!(read_all(&mut stream, 100), audio.to_interleaved_vec().into_vec());
}

#[test]
fn unknown_extension_is_refused() {
    let err = open_streamed_any("file.xyz").expect_err("not a format");
    assert!(err.to_string().to_lowercase().contains("unsupported"), "{err}");
}

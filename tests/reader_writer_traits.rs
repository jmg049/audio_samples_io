#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, reason = "tests may panic on a failed check")]
#![cfg(all(feature = "wav", feature = "flac", feature = "aiff"))]
//! `AudioReader`, `AudioWriter` and `AudioInfo` across the formats.

use std::io::Cursor;
use std::num::NonZeroU32;

use audio_samples::{AudioSamples, nzu};
use audio_samples_io::{
    AudioInfo, AudioReader, AudioWriter, ChannelLayout, Codec, Error, FileType, Format, FormatDetails, StreamedAudioReader,
    StreamedAudioWriter, create_streamed_with, info, open_streamed_any,
};

fn stereo(frames: usize) -> AudioSamples<'static, i16> {
    let data: Vec<i16> = (0..2 * frames).map(|i| ((i * 37) % 20_000) as i16 - 10_000).collect();
    let data = ndarray::Array2::from_shape_vec((2, frames), data).unwrap();
    AudioSamples::new_multi_channel(data, NonZeroU32::new(44_100).unwrap()).unwrap()
}

/// Writes `audio` through `AudioWriter` into memory as `format`, returning the bytes.
fn write_through_trait(audio: &AudioSamples<'_, i16>, format: FileType) -> Vec<u8> {
    let mut writer: StreamedAudioWriter<Cursor<Vec<u8>>> =
        create_streamed_with::<_, i16>(Cursor::new(Vec::new()), 2, 44_100, format).unwrap();
    // Two blocks, to cover more than one write.
    let frames = audio.samples_per_channel().get();
    let half = frames / 2;
    let first = audio.slice_samples(0..half).unwrap();
    let second = audio.slice_samples(half..frames).unwrap();
    writer.write(&first).unwrap();
    writer.write(&second).unwrap();
    assert_eq!(writer.frames_written(), frames as u64);
    writer.finish().unwrap().into_inner()
}

fn read_all<R: AudioReader>(reader: &mut R) -> Vec<i16> {
    let info = reader.info().clone();
    let mut block = AudioSamples::<i16>::zeros_multi(info.channels, nzu!(1000), info.sample_rate);
    let mut out = Vec::new();
    while reader.read_into(&mut block, nzu!(1000)).unwrap() > 0 {
        out.extend(block.to_interleaved_vec().into_vec());
    }
    out
}

#[test]
fn every_format_round_trips_through_the_traits() {
    let audio = stereo(10_000);
    let expected = audio.to_interleaved_vec().into_vec();
    for (file_type, format, ext) in [
        (FileType::WAV, Format::Wav, "wav"),
        (FileType::FLAC, Format::Flac, "flac"),
        (FileType::AIFF, Format::Aiff, "aiff"),
    ] {
        let bytes = write_through_trait(&audio, file_type);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("traits.{ext}"));
        std::fs::write(&path, &bytes).unwrap();

        let meta: AudioInfo = info(&path).unwrap();
        assert_eq!(meta.format, format);
        assert_eq!(meta.channels.get(), 2);
        assert_eq!(meta.frames, Some(10_000));
        assert_eq!(meta.channel_layout, Some(ChannelLayout::STEREO));
        assert_eq!(meta.bits_per_sample, Some(16));

        let mut reader: StreamedAudioReader<_> = open_streamed_any(&path).unwrap();
        assert_eq!(reader.info(), &meta, "{ext}: reader and info() agree");
        assert_eq!(reader.remaining(), Some(10_000));
        assert_eq!(read_all(&mut reader), expected, "{ext}");
        assert_eq!(reader.position(), 10_000);

        reader.seek(2_500).unwrap();
        assert_eq!(reader.position(), 2_500);
        let rest = read_all(&mut reader);
        assert_eq!(rest, expected[5_000..], "{ext} after seek");
        let err = reader.seek(10_001).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{ext}: {err}");
    }
}

#[test]
fn info_reports_codec_and_details() {
    let audio = stereo(1_000);
    let dir = tempfile::tempdir().unwrap();

    let wav = dir.path().join("a.wav");
    audio_samples_io::write(&wav, &audio).unwrap();
    let meta = info(&wav).unwrap();
    assert_eq!(meta.codec, Codec::Pcm);
    assert_eq!(meta.bitrate, Some(44_100 * 2 * 16));
    assert!(matches!(&meta.details, FormatDetails::Wav(d) if d.format_tag == 1 && d.block_align == 4));
    let duration = meta.duration().unwrap();
    assert!((duration.as_secs_f64() - 1_000.0 / 44_100.0).abs() < 1e-9);

    let flac = dir.path().join("a.flac");
    audio_samples_io::write(&flac, &audio).unwrap();
    let meta = info(&flac).unwrap();
    assert_eq!(meta.codec, Codec::Flac);
    assert!(matches!(&meta.details, FormatDetails::Flac(d) if d.md5.is_some()));
}

#[test]
fn a_mismatched_buffer_is_an_invalid_argument() {
    let audio = stereo(1_000);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.wav");
    audio_samples_io::write(&path, &audio).unwrap();
    let mut reader = open_streamed_any(&path).unwrap();
    let mut mono = AudioSamples::<f32>::zeros_mono(nzu!(100), NonZeroU32::new(44_100).unwrap());
    let err = reader.read_into(&mut mono, nzu!(100)).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
    assert_eq!(reader.position(), 0);
}

#[test]
fn errors_name_the_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken.flac");
    std::fs::write(&path, b"fLaC\x80\x00\x00\x05abc").unwrap();
    let err = info(&path).unwrap_err();
    assert_eq!(err.format(), Some(Format::Flac), "{err}");

    let path = dir.path().join("unknown.xyz");
    std::fs::write(&path, b"not audio at all").unwrap();
    let err = audio_samples_io::read::<_, f32>(&path).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

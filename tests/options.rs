#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests may panic on a failed check"
)]
//! `ReadOptions` and `WriteOptions` through the 0.5 functions.

use std::io::Cursor;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use audio_samples::{AudioSamples, AudioTypeConversion, I24, nzu, sample_rate};
use audio_samples_io::{
    AudioReader, AudioWriter, Codec, Encoding, Error, Format, FormatDetails, ReadOptions, WriteOptions,
};

fn signal(frames: usize, channels: usize, rate: u32) -> AudioSamples<'static, f32> {
    let data: Vec<f32> = (0..frames * channels)
        .map(|i| ((i as f32) * 0.0137).sin() * 0.6 + ((i % 7) as f32) * 0.01)
        .collect();
    let rate = NonZeroU32::new(rate).unwrap();
    if channels == 1 {
        AudioSamples::new_mono(ndarray::Array1::from_vec(data), rate).unwrap()
    } else {
        let data = ndarray::Array2::from_shape_vec((channels, frames), data).unwrap();
        AudioSamples::new_multi_channel(data, rate).unwrap()
    }
}

fn path(dir: &tempfile::TempDir, name: &str) -> PathBuf {
    dir.path().join(name)
}

/// Frames `start..end` of `audio`, channel by channel.
fn slice<T: audio_samples::traits::StandardSample>(audio: &AudioSamples<'_, T>, start: usize, end: usize) -> Vec<T> {
    audio.slice_samples(start..end).unwrap().to_interleaved_vec().into_vec()
}

fn check_ranges<T>(file: &Path, frames: usize)
where
    T: audio_samples::traits::StandardSample + std::fmt::Debug + 'static,
{
    let full: AudioSamples<'static, T> = audio_samples_io::read(file).unwrap();
    assert_eq!(full.samples_per_channel().get(), frames);
    for (start, end) in [
        (0, frames),
        (1, 2),
        (1000, 5000),
        (4095, 4097),
        (frames - 10, frames),
        (7, frames + 1000),
    ] {
        let opts = ReadOptions::new().frames(start as u64..end as u64);
        let part: AudioSamples<'static, T> = audio_samples_io::read_with(file, &opts).unwrap();
        let end = end.min(frames);
        assert_eq!(
            part.samples_per_channel().get(),
            end - start,
            "{}: {start}..{end}",
            file.display()
        );
        assert_eq!(part.num_channels(), full.num_channels());
        assert_eq!(part.sample_rate(), full.sample_rate());
        assert_eq!(
            part.to_interleaved_vec().into_vec(),
            slice(&full, start, end),
            "{}: {start}..{end}",
            file.display()
        );

        let bytes = std::fs::read(file).unwrap();
        let from: AudioSamples<'static, T> = audio_samples_io::read_from(Cursor::new(bytes), &opts).unwrap();
        assert_eq!(
            from.to_interleaved_vec().into_vec(),
            slice(&full, start, end),
            "read_from {start}..{end}"
        );
    }
    let open_ended: AudioSamples<'static, T> =
        audio_samples_io::read_with(file, &ReadOptions::new().frames(100..)).unwrap();
    assert_eq!(open_ended.to_interleaved_vec().into_vec(), slice(&full, 100, frames));

    for bad in [frames as u64..frames as u64 + 5, 10..10] {
        let err = audio_samples_io::read_with::<_, T>(file, &ReadOptions::new().frames(bad.clone())).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "{}: {bad:?}: {err}",
            file.display()
        );
    }
}

#[test]
fn frame_ranges_equal_the_same_slice_of_a_full_read() {
    let dir = tempfile::tempdir().unwrap();
    let frames = 20_000;
    for channels in [1, 2] {
        let audio = signal(frames, channels, 44_100);
        let wav16 = path(&dir, &format!("r{channels}.wav"));
        audio_samples_io::write(&wav16, &audio.to_format::<i16>()).unwrap();
        check_ranges::<i16>(&wav16, frames);
        check_ranges::<f32>(&wav16, frames);

        let wav24 = path(&dir, &format!("r24_{channels}.wav"));
        audio_samples_io::write(&wav24, &audio.to_format::<I24>()).unwrap();
        check_ranges::<I24>(&wav24, frames);
        check_ranges::<f64>(&wav24, frames);

        let aiff = path(&dir, &format!("r{channels}.aiff"));
        audio_samples_io::write(&aiff, &audio.to_format::<i16>()).unwrap();
        check_ranges::<i16>(&aiff, frames);

        let flac = path(&dir, &format!("r{channels}.flac"));
        audio_samples_io::write(&flac, &audio.to_format::<i16>()).unwrap();
        check_ranges::<i16>(&flac, frames);
        check_ranges::<f32>(&flac, frames);
    }
}

#[cfg(feature = "opus")]
#[test]
fn opus_frame_ranges_equal_the_same_slice_of_a_full_read() {
    let dir = tempfile::tempdir().unwrap();
    let file = path(&dir, "r.opus");
    audio_samples_io::write(&file, &signal(48_000, 2, 48_000)).unwrap();
    check_ranges::<f32>(&file, 48_000);
}

#[test]
fn a_forced_format_reads_a_file_whatever_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(1000, 2, 16_000).to_format::<i16>();
    let mut bytes = Vec::new();
    audio_samples_io::write_to(&mut bytes, &audio, &WriteOptions::new().format(Format::Flac)).unwrap();
    // Bytes that no signature matches, followed by FLAC: only the forced format reads them as FLAC.
    let file = path(&dir, "upload.bin");
    std::fs::write(&file, &bytes).unwrap();
    let read: AudioSamples<'static, i16> =
        audio_samples_io::read_with(&file, &ReadOptions::new().format(Format::Flac)).unwrap();
    assert_eq!(read.to_interleaved_vec(), audio.to_interleaved_vec());
    // Read as WAV, the same bytes are malformed.
    let err = audio_samples_io::read_with::<_, i16>(&file, &ReadOptions::new().format(Format::Wav)).unwrap_err();
    assert_eq!(err.format(), Some(Format::Wav), "{err}");
}

#[test]
fn read_from_finds_the_format_from_the_bytes() {
    let audio = signal(3000, 2, 22_050).to_format::<i16>();
    for format in [Format::Wav, Format::Flac, Format::Aiff] {
        let mut bytes = Vec::new();
        audio_samples_io::write_to(&mut bytes, &audio, &WriteOptions::new().format(format)).unwrap();
        let read: AudioSamples<'static, i16> =
            audio_samples_io::read_from(Cursor::new(bytes.clone()), &ReadOptions::new()).unwrap();
        assert_eq!(read.to_interleaved_vec(), audio.to_interleaved_vec(), "{format}");
        let stream = audio_samples_io::open_stream_from(Cursor::new(bytes), &ReadOptions::new()).unwrap();
        assert_eq!(stream.info().format, format);
        assert_eq!(stream.info().frames, Some(3000));
    }
    let err = audio_samples_io::read_from::<_, f32>(Cursor::new(b"nothing".to_vec()), &ReadOptions::new()).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[test]
fn encodings_store_the_type_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(4000, 2, 48_000);
    for (encoding, bits) in [
        (Encoding::Pcm8, 8),
        (Encoding::Pcm16, 16),
        (Encoding::Pcm24, 24),
        (Encoding::Pcm32, 32),
        (Encoding::Float32, 32),
        (Encoding::Float64, 64),
    ] {
        for ext in ["wav", "aiff"] {
            let file = path(&dir, &format!("e_{bits}_{encoding:?}.{ext}"));
            audio_samples_io::write_with(&file, &audio, &WriteOptions::new().encoding(encoding)).unwrap();
            let info = audio_samples_io::info(&file).unwrap();
            assert_eq!(info.sample_type, encoding.sample_type(), "{ext} {encoding:?}");
            assert_eq!(info.bits_per_sample, Some(bits), "{ext} {encoding:?}");
            // The stored samples are the conversion of the audio to that type.
            let expected = match encoding {
                Encoding::Pcm16 => audio.to_format::<i16>().to_format::<f32>(),
                Encoding::Float32 => audio.clone(),
                _ => continue,
            };
            let read: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
            assert_eq!(
                read.to_interleaved_vec(),
                expected.to_interleaved_vec(),
                "{ext} {encoding:?}"
            );
        }
    }
    for (encoding, bits) in [(Encoding::Pcm16, 16), (Encoding::Pcm24, 24)] {
        let file = path(&dir, &format!("e{bits}.flac"));
        audio_samples_io::write_with(&file, &audio, &WriteOptions::new().encoding(encoding)).unwrap();
        assert_eq!(audio_samples_io::info(&file).unwrap().bits_per_sample, Some(bits));
    }
    let err = audio_samples_io::write_with(
        path(&dir, "float.flac"),
        &audio,
        &WriteOptions::new().encoding(Encoding::Float32),
    )
    .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
    assert_eq!(err.format(), Some(Format::Flac));
}

#[test]
fn a_codec_the_format_does_not_write_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(100, 1, 8000);
    let err =
        audio_samples_io::write_with(path(&dir, "a.wav"), &audio, &WriteOptions::new().codec(Codec::Flac)).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
    audio_samples_io::write_with(path(&dir, "b.wav"), &audio, &WriteOptions::new().codec(Codec::Float)).unwrap();
    audio_samples_io::write_with(path(&dir, "c.flac"), &audio, &WriteOptions::new().codec(Codec::Flac)).unwrap();
}

#[test]
fn flac_level_and_md5_options_apply() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(50_000, 2, 44_100).to_format::<i16>();
    let fast = path(&dir, "l0.flac");
    let best = path(&dir, "l8.flac");
    audio_samples_io::write_with(&fast, &audio, &WriteOptions::new().flac_level(0)).unwrap();
    audio_samples_io::write_with(&best, &audio, &WriteOptions::new().flac_level(8)).unwrap();
    let size = |p: &Path| std::fs::metadata(p).unwrap().len();
    assert!(
        size(&best) < size(&fast),
        "level 8 {} vs level 0 {}",
        size(&best),
        size(&fast)
    );
    let a: AudioSamples<'static, i16> = audio_samples_io::read(&best).unwrap();
    assert_eq!(a.to_interleaved_vec(), audio.to_interleaved_vec());

    let no_md5 = path(&dir, "nomd5.flac");
    audio_samples_io::write_with(&no_md5, &audio, &WriteOptions::new().flac_md5(false)).unwrap();
    let info = audio_samples_io::info(&no_md5).unwrap();
    assert!(matches!(info.details, FormatDetails::Flac(ref d) if d.md5.is_none()));

    let err = audio_samples_io::write_with(&no_md5, &audio, &WriteOptions::new().flac_level(9)).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
}

#[test]
fn write_to_needs_a_format_and_matches_write() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(2000, 1, 8000).to_format::<i16>();
    let err = audio_samples_io::write_to(Vec::new(), &audio, &WriteOptions::new()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
    for (format, ext) in [(Format::Wav, "wav"), (Format::Flac, "flac"), (Format::Aiff, "aiff")] {
        let mut bytes = Vec::new();
        audio_samples_io::write_to(&mut bytes, &audio, &WriteOptions::new().format(format)).unwrap();
        let file = path(&dir, &format!("w.{ext}"));
        audio_samples_io::write(&file, &audio).unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), bytes, "{format}");
    }
}

#[test]
fn wav_metadata_is_written() {
    use audio_samples_io::wav::{CuePoint, WavFile, WavMetadata, list_info::InfoMetadata};
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(2000, 2, 44_100).to_format::<i16>();
    let metadata = WavMetadata {
        info: Some(InfoMetadata {
            title: Some("A tone".into()),
            ..Default::default()
        }),
        cue_points: vec![CuePoint {
            id: 1,
            position: 100,
            data_chunk_id: audio_samples_io::wav::chunks::ChunkID::new(b"data"),
            chunk_start: 0,
            block_start: 0,
            sample_offset: 100,
        }],
    };
    let file = path(&dir, "meta.wav");
    audio_samples_io::write_with(&file, &audio, &WriteOptions::new().wav_metadata(metadata.clone())).unwrap();
    let wav = <WavFile as audio_samples_io::AudioFile>::open(&file).unwrap();
    assert_eq!(wav.cue().unwrap().unwrap().cue_points().unwrap().len(), 1);
    let mut bytes = Vec::new();
    audio_samples_io::write_to(
        &mut bytes,
        &audio,
        &WriteOptions::new().format(Format::Wav).wav_metadata(metadata),
    )
    .unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn streams_take_options() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(10_000, 2, 44_100);
    let channels = NonZeroU32::new(2).unwrap();
    let rate = sample_rate!(44_100);
    let file = path(&dir, "s.wav");
    let mut writer = audio_samples_io::create_stream_with::<_, f32>(
        &file,
        channels,
        rate,
        &WriteOptions::new().encoding(Encoding::Pcm24),
    )
    .unwrap();
    writer.write(&audio).unwrap();
    writer.finish().unwrap();
    let info = audio_samples_io::info(&file).unwrap();
    assert_eq!(info.bits_per_sample, Some(24));
    assert_eq!(info.frames, Some(10_000));

    let mut stream = audio_samples_io::open_stream(&file).unwrap();
    let mut block = AudioSamples::<f32>::zeros_multi(channels, nzu!(512), rate);
    stream.seek(9_800).unwrap();
    assert_eq!(stream.read_into(&mut block, nzu!(512)).unwrap(), 200);

    let err = audio_samples_io::open_stream_with(&file, &ReadOptions::new().frames(5..)).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
    let err =
        audio_samples_io::create_stream_to::<_, f32>(Cursor::new(Vec::new()), channels, rate, &WriteOptions::new())
            .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
}

#[cfg(feature = "opus")]
#[test]
fn opus_bitrate_and_codec_options() {
    let dir = tempfile::tempdir().unwrap();
    let audio = signal(48_000, 2, 48_000);
    let low = path(&dir, "low.opus");
    let high = path(&dir, "high.ogg");
    audio_samples_io::write_with(
        &low,
        &audio,
        &WriteOptions::new().bitrate(audio_samples_io::Bitrate::Constant(24_000)),
    )
    .unwrap();
    audio_samples_io::write_with(
        &high,
        &audio,
        &WriteOptions::new().bitrate(audio_samples_io::Bitrate::Quality(1.0)),
    )
    .unwrap();
    let size = |p: &Path| std::fs::metadata(p).unwrap().len();
    assert!(size(&low) * 4 < size(&high), "{} vs {}", size(&low), size(&high));
    let info = audio_samples_io::info(&high).unwrap();
    assert_eq!((info.format, info.codec), (Format::Ogg, Codec::Opus));

    let err = audio_samples_io::write_with(
        &low,
        &audio,
        &WriteOptions::new().bitrate(audio_samples_io::Bitrate::Quality(1.5)),
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
    let err = audio_samples_io::write_with(&low, &audio, &WriteOptions::new().codec(Codec::Mp3)).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");

    let at16k: AudioSamples<'static, f32> =
        audio_samples_io::read_with(&low, &ReadOptions::new().opus_rate(16_000)).unwrap();
    assert_eq!(at16k.sample_rate().get(), 16_000);
    assert_eq!(
        audio_samples_io::info_with(&low, &ReadOptions::new().opus_rate(16_000))
            .unwrap()
            .sample_rate
            .get(),
        16_000
    );
}

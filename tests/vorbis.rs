//! Ogg Vorbis reading and writing.
#![cfg(feature = "vorbis")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;
use std::num::NonZeroU32;

use audio_samples::{AudioSamples, AudioTypeConversion, nzu};
use audio_samples_io::{
    AudioReader, AudioWriter, Bitrate, ChannelLayout, Codec, Format, FormatDetails, ReadOptions, StreamedVorbisFile,
    StreamedVorbisWriter, WriteOptions,
};

fn resource(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join(name)
}

/// A different tone in each channel, `frames` long.
fn tones(rate: u32, channels: usize, frames: usize) -> AudioSamples<'static, f32> {
    let rate = NonZeroU32::new(rate).unwrap();
    let planar: Vec<f32> = (0..channels)
        .flat_map(|c| {
            let f = 300.0 + 200.0 * c as f64;
            (0..frames)
                .map(move |n| 0.4 * (2.0 * std::f64::consts::PI * f * n as f64 / f64::from(rate.get())).sin() as f32)
        })
        .collect();
    if channels == 1 {
        return AudioSamples::new_mono(planar.into(), rate).unwrap();
    }
    AudioSamples::new_multi_channel(
        ndarray::Array2::from_shape_vec((channels, frames), planar).unwrap(),
        rate,
    )
    .unwrap()
}

fn vorbis() -> WriteOptions {
    WriteOptions::new().format(Format::Ogg).codec(Codec::Vorbis)
}

fn encode(audio: &AudioSamples<'_, f32>, opts: &WriteOptions) -> Vec<u8> {
    let mut bytes = Vec::new();
    audio_samples_io::write_to(&mut bytes, audio, opts).unwrap();
    bytes
}

fn planar(audio: &AudioSamples<'_, f32>) -> Vec<f32> {
    audio.as_slice().unwrap().to_vec()
}

fn snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    let signal: f64 = reference.iter().map(|&s| f64::from(s).powi(2)).sum();
    let noise: f64 = reference
        .iter()
        .zip(decoded)
        .map(|(&r, &d)| (f64::from(r) - f64::from(d)).powi(2))
        .sum();
    10.0 * (signal / noise).log10()
}

/// The frequency with the most energy among `candidates`, in one channel.
fn strongest(samples: &[f32], rate: u32, candidates: &[f64]) -> f64 {
    let power = |freq: f64| {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (n, &s) in samples.iter().enumerate() {
            let p = 2.0 * std::f64::consts::PI * freq * n as f64 / f64::from(rate);
            re += f64::from(s) * p.cos();
            im += f64::from(s) * p.sin();
        }
        re * re + im * im
    };
    candidates
        .iter()
        .copied()
        .max_by(|a, b| power(*a).total_cmp(&power(*b)))
        .unwrap()
}

#[test]
fn round_trip_keeps_length_rate_channels_and_signal() {
    for (rate, channels, frames) in [
        (44_100, 2, 44_100),
        (16_000, 1, 1000),
        (48_000, 6, 9_999),
        (8_000, 1, 1),
    ] {
        let audio = tones(rate, channels, frames);
        let bytes = encode(&audio, &vorbis());
        assert!(bytes.starts_with(b"OggS"));
        let back: AudioSamples<'static, f32> =
            audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
        assert_eq!(back.samples_per_channel().get(), frames, "{rate} {channels}");
        assert_eq!(back.num_channels().get() as usize, channels);
        assert_eq!(back.sample_rate().get(), rate);
        if frames > 1000 {
            let snr = snr_db(&planar(&audio), &planar(&back));
            assert!(snr > 15.0, "{rate} Hz {channels} ch: SNR {snr:.1} dB");
        }
    }
}

#[test]
fn channels_come_back_in_wave_order() {
    let audio = tones(48_000, 6, 24_000);
    let back: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(encode(&audio, &vorbis())), &ReadOptions::new()).unwrap();
    let candidates: Vec<f64> = (0..6).map(|c| 300.0 + 200.0 * c as f64).collect();
    let data = back.as_slice().unwrap();
    for c in 0..6 {
        let ch = &data[c * 24_000..(c + 1) * 24_000];
        assert_eq!(
            strongest(&ch[4000..20_000], 48_000, &candidates),
            candidates[c],
            "channel {c}"
        );
    }
}

#[test]
fn libvorbis_files_read_with_exact_lengths_and_layouts() {
    let info = audio_samples_io::info(resource("libvorbis_stereo_44100.ogg")).unwrap();
    assert_eq!((info.format, info.codec), (Format::Ogg, Codec::Vorbis));
    assert_eq!(info.frames, Some(66_150));
    assert_eq!(info.channel_layout, Some(ChannelLayout::STEREO));
    let FormatDetails::Vorbis(details) = &info.details else {
        panic!("{:?}", info.details)
    };
    assert!(!details.vendor.is_empty());
    assert_eq!(details.links, 1);
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(resource("libvorbis_stereo_44100.ogg")).unwrap();
    assert_eq!(audio.samples_per_channel().get(), 66_150);

    // 5.1 in Vorbis order (L C R Ls Rs LFE) comes out in WAVE order (L R C LFE Ls Rs).
    let info = audio_samples_io::info(resource("libvorbis_5.1_48000.ogg")).unwrap();
    assert_eq!(info.frames, Some(24_000));
    assert_eq!(info.channel_layout, Some(ChannelLayout::SURROUND_5_1));
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(resource("libvorbis_5.1_48000.ogg")).unwrap();
    // ffmpeg made the file from tones of 300, 500, 700, 100, 1100 and 1300 Hz in WAVE order.
    let wave = [300.0, 500.0, 700.0, 100.0, 1100.0, 1300.0];
    let data = audio.as_slice().unwrap();
    for (c, &f) in wave.iter().enumerate() {
        let ch = &data[c * 24_000..(c + 1) * 24_000];
        assert_eq!(strongest(&ch[2000..22_000], 48_000, &wave), f, "channel {c}");
    }
}

#[test]
fn chained_links_read_as_one_stream() {
    let path = resource("libvorbis_chained_16000.ogg");
    let info = audio_samples_io::info(&path).unwrap();
    // 0.7 s of 440 Hz then 0.3 s of 880 Hz.
    assert_eq!(info.frames, Some(16_000));
    let FormatDetails::Vorbis(details) = &info.details else {
        panic!()
    };
    assert_eq!(details.links, 2);
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
    assert_eq!(audio.samples_per_channel().get(), 16_000);
    let data = audio.as_slice().unwrap();
    assert_eq!(strongest(&data[1000..10_000], 16_000, &[440.0, 880.0]), 440.0);
    assert_eq!(strongest(&data[12_000..15_500], 16_000, &[440.0, 880.0]), 880.0);
    // Seeks across the link boundary land on the same samples as the whole read.
    let mut stream = audio_samples_io::open_stream(&path).unwrap();
    for start in [0u64, 11_000, 11_199, 11_200, 11_201, 15_000, 3] {
        stream.seek(start).unwrap();
        let mut buf = AudioSamples::<f32>::zeros_mono(nzu!(500), audio.sample_rate());
        let n = stream.read_into(&mut buf, nzu!(500)).unwrap();
        let want = &data[start as usize..(start as usize + 500).min(16_000)];
        assert_eq!(n, want.len());
        assert_eq!(&buf.as_slice().unwrap()[..n], want, "seek to {start}");
    }
}

#[test]
fn ranges_equal_slices_of_a_full_read() {
    let audio = tones(22_050, 2, 50_000);
    let bytes = encode(&audio, &vorbis());
    let full: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("r.ogg");
    std::fs::write(&path, &bytes).unwrap();
    for (start, end) in [
        (0u64, 10u64),
        (1, 2),
        (4000, 4100),
        (12_345, 40_000),
        (49_000, 50_000),
        (0, 50_000),
    ] {
        let part: AudioSamples<'static, f32> =
            audio_samples_io::read_with(&path, &ReadOptions::new().frames(start..end)).unwrap();
        let all = full.as_slice().unwrap();
        let (s, e) = (start as usize, end as usize);
        let want: Vec<f32> = [&all[s..e], &all[50_000 + s..50_000 + e]].concat();
        assert_eq!(part.as_slice().unwrap(), &want[..], "{start}..{end}");
        let from: AudioSamples<'static, i16> =
            audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new().frames(start..end)).unwrap();
        assert_eq!(from.samples_per_channel().get() as u64, end - start);
    }
}

#[test]
fn seeks_land_on_the_exact_frame() {
    let audio = tones(44_100, 2, 200_000);
    let bytes = encode(&audio, &vorbis());
    let full: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let full = full.as_slice().unwrap().to_vec();
    let mut stream = StreamedVorbisFile::new(Cursor::new(&bytes)).unwrap();
    let rate = NonZeroU32::new(44_100).unwrap();
    let mut buf = AudioSamples::<f32>::zeros_multi(audio_samples::channels!(2), nzu!(777), rate);
    for start in [
        0u64, 1, 127, 128, 1023, 1024, 50_000, 100_001, 199_000, 199_999, 7, 150_000,
    ] {
        stream.seek_to_frame(start).unwrap();
        let n = stream.read_frames_into(&mut buf, nzu!(777)).unwrap();
        assert_eq!(n as u64, 777.min(200_000 - start));
        let got = buf.as_slice().unwrap();
        for c in 0..2 {
            let want = &full[c * 200_000 + start as usize..c * 200_000 + start as usize + n];
            assert_eq!(&got[c * n..(c + 1) * n], want, "seek to {start}, channel {c}");
        }
    }
    stream.seek_to_frame(200_000).unwrap();
    assert_eq!(stream.read_frames_into(&mut buf, nzu!(777)).unwrap(), 0);
    assert!(stream.seek_to_frame(200_001).is_err());
}

#[test]
fn streamed_reads_of_any_size_equal_the_whole_read() {
    let audio = tones(32_000, 1, 70_001);
    let bytes = encode(&audio, &vorbis());
    let full: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    for chunk in [1usize, 100, 1024, 4096, 65_536] {
        let mut stream = audio_samples_io::open_stream_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
        let size = std::num::NonZeroUsize::new(chunk).unwrap();
        let mut buf = AudioSamples::<f32>::zeros_mono(size, audio.sample_rate());
        let mut all = Vec::new();
        loop {
            let n = stream.read_into(&mut buf, size).unwrap();
            if n == 0 {
                break;
            }
            all.extend_from_slice(&buf.as_slice().unwrap()[..n]);
        }
        assert_eq!(all, full.as_slice().unwrap(), "chunk {chunk}");
    }
}

/// A sink with no `Seek`, recording what reached it.
struct Pipe(Vec<u8>);

impl std::io::Write for Pipe {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn streamed_writer_works_without_seek_and_matches_whole_write() {
    let audio = tones(24_000, 2, 30_000);
    let mut w = StreamedVorbisWriter::new(Pipe(Vec::new()), 2, 24_000).unwrap();
    for start in (0..30_000).step_by(7_000) {
        let block = audio
            .slice_samples(start..(start + 7_000).min(30_000))
            .unwrap()
            .into_owned();
        w.write(&block).unwrap();
    }
    assert_eq!(w.frames_written(), 30_000);
    let pipe = w.finish().unwrap();
    let streamed: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&pipe.0), &ReadOptions::new()).unwrap();
    let whole: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(encode(&audio, &vorbis())), &ReadOptions::new()).unwrap();
    assert_eq!(streamed.samples_per_channel().get(), 30_000);
    // The encoder sees the same samples whatever the block sizes, so the audio is identical.
    assert_eq!(streamed.as_slice().unwrap(), whole.as_slice().unwrap());

    // Through the format-independent writer, to a file.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.ogg");
    let mut w = audio_samples_io::create_stream_with::<_, f32>(
        &path,
        NonZeroU32::new(2).unwrap(),
        NonZeroU32::new(24_000).unwrap(),
        &vorbis(),
    )
    .unwrap();
    w.write(&audio).unwrap();
    w.finish().unwrap();
    let info = audio_samples_io::info(&path).unwrap();
    assert_eq!((info.codec, info.frames), (Codec::Vorbis, Some(30_000)));
}

#[test]
fn ogg_writes_opus_by_default_and_vorbis_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let audio = tones(48_000, 1, 4_800);
    let path = dir.path().join("x.ogg");
    audio_samples_io::write(&path, &audio).unwrap();
    let expected = if cfg!(feature = "opus") {
        Codec::Opus
    } else {
        Codec::Vorbis
    };
    assert_eq!(audio_samples_io::info(&path).unwrap().codec, expected);
    audio_samples_io::write_with(&path, &audio, &WriteOptions::new().codec(Codec::Vorbis)).unwrap();
    assert_eq!(audio_samples_io::info(&path).unwrap().codec, Codec::Vorbis);
    let err = audio_samples_io::write_with(&path, &audio, &WriteOptions::new().codec(Codec::Flac)).unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::Unsupported(_)), "{err}");
}

#[test]
fn bitrate_options_change_the_size() {
    let audio = tones(44_100, 2, 88_200);
    let size = |b: Bitrate| encode(&audio, &vorbis().bitrate(b)).len();
    let low = size(Bitrate::Quality(0.0));
    let high = size(Bitrate::Quality(1.0));
    assert!(low * 2 < high, "{low} {high}");
    let avg = size(Bitrate::Average(64_000));
    // Two seconds at 64 kb/s is 16 kB, within the encoder's steering.
    assert!((10_000..24_000).contains(&avg), "{avg}");
    let cbr = size(Bitrate::Constant(96_000));
    assert!(cbr < 30_000, "{cbr}");
    let mut sink = Vec::new();
    let err = audio_samples_io::write_to(&mut sink, &audio, &vorbis().bitrate(Bitrate::Quality(1.5))).unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::InvalidInput(_)), "{err}");
    // Complexity is passed on: below 5 the encoder takes the first exact residue class.
    let fast = encode(&audio, &vorbis().complexity(0));
    let read: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&fast), &ReadOptions::new()).unwrap();
    assert_eq!(read.samples_per_channel().get(), 88_200);
    assert_ne!(fast, encode(&audio, &vorbis()));
    let err = audio_samples_io::write_to(&mut sink, &audio, &vorbis().complexity(11)).unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::InvalidInput(_)), "{err}");
}

#[test]
fn integer_reads_convert_each_sample() {
    let audio = tones(16_000, 1, 8_000);
    let bytes = encode(&audio, &vorbis());
    let f: AudioSamples<'static, f32> = audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let i: AudioSamples<'static, i16> = audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let want = f.to_format::<i16>();
    assert_eq!(i.as_slice().unwrap(), want.as_slice().unwrap());
}

#[test]
fn our_files_decode_in_ffmpeg() {
    let Ok(out) = std::process::Command::new("ffmpeg").arg("-version").output() else {
        eprintln!("ffmpeg not found; skipped");
        return;
    };
    if !out.status.success() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (rate, channels, frames) in [
        (44_100u32, 2usize, 44_100usize),
        (16_000, 1, 12_345),
        (48_000, 6, 10_000),
    ] {
        let audio = tones(rate, channels, frames);
        let path = dir.path().join(format!("o{channels}.ogg"));
        audio_samples_io::write_with(&path, &audio, &WriteOptions::new().codec(Codec::Vorbis)).unwrap();
        let decoded = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-threads", "1", "-i"])
            .arg(&path)
            .args(["-f", "f32le", "-"])
            .output()
            .unwrap();
        assert!(decoded.status.success(), "{}", String::from_utf8_lossy(&decoded.stderr));
        // libvorbis (through libsndfile) decodes exactly `frames` frames from these files. ffmpeg's
        // native decoder sometimes ends up to one short block early, also on libvorbis's own files,
        // so its length is checked to within a block and its samples over that length.
        let theirs_frames = decoded.stdout.len() / (channels * 4);
        assert!(
            theirs_frames <= frames && frames - theirs_frames <= 512,
            "{rate} Hz {channels} ch: {theirs_frames}"
        );
        // ffmpeg's samples are interleaved in WAVE order; ours planar.
        let ours: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        let ours = ours.as_slice().unwrap();
        let theirs: Vec<f32> = decoded
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let mut max = 0.0f32;
        for f in 0..theirs_frames {
            for c in 0..channels {
                max = max.max((ours[c * frames + f] - theirs[f * channels + c]).abs());
            }
        }
        assert!(max < 1e-4, "{rate} Hz {channels} ch: max difference {max}");
    }
}

#[test]
fn info_needs_no_decode_and_matches_the_reader() {
    let audio = tones(44_100, 2, 100_000);
    let bytes = encode(&audio, &vorbis());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("i.ogg");
    std::fs::write(&path, &bytes).unwrap();
    let info = audio_samples_io::info(&path).unwrap();
    let stream = audio_samples_io::open_stream(&path).unwrap();
    assert_eq!(&info, stream.info());
    assert_eq!(info.frames, Some(100_000));
    assert_eq!(info.sample_type, audio_samples_io::ValidatedSampleType::F32);
    let bitrate = info.bitrate.unwrap();
    assert!((20_000..400_000).contains(&bitrate), "{bitrate}");
}

#[test]
fn empty_and_tiny_streams() {
    for frames in [1usize, 2, 63, 64, 65, 255, 256, 2047, 2048, 2049] {
        let audio = tones(44_100, 2, frames);
        let bytes = encode(&audio, &vorbis());
        let back: AudioSamples<'static, f32> =
            audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
        assert_eq!(back.samples_per_channel().get(), frames);
    }
    // A stream with no audio at all reads as an error, not a panic, and its length is 0.
    let w = StreamedVorbisWriter::new(Vec::new(), 1, 8_000).unwrap();
    let bytes = w.finish().unwrap();
    let stream = StreamedVorbisFile::new(Cursor::new(&bytes)).unwrap();
    assert_eq!(stream.info().frames, Some(0));
}

#[test]
fn threaded_whole_reads_equal_one_thread() {
    // Noise at the best quality, long enough to be split across threads (over 512 KiB).
    let frames = 12 * 48_000;
    let mut x = 0x1234_5678u32;
    let planar: Vec<f32> = (0..2 * frames)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * 0.8
        })
        .collect();
    let audio = AudioSamples::new_multi_channel(
        ndarray::Array2::from_shape_vec((2, frames), planar).unwrap(),
        NonZeroU32::new(48_000).unwrap(),
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("long.ogg");
    audio_samples_io::write_with(
        &path,
        &audio,
        &WriteOptions::new().codec(Codec::Vorbis).bitrate(Bitrate::Quality(1.0)),
    )
    .unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() > 600_000);
    audio_samples_io::set_thread_limit(std::num::NonZeroUsize::new(4));
    let threaded: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
    audio_samples_io::set_thread_limit(std::num::NonZeroUsize::new(1));
    let single: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
    audio_samples_io::set_thread_limit(None);
    // And a streamed read, which never uses threads.
    let streamed: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(std::fs::read(&path).unwrap()), &ReadOptions::new()).unwrap();
    assert_eq!(threaded.samples_per_channel().get(), frames);
    assert!(threaded.as_slice().unwrap() == single.as_slice().unwrap());
    assert!(threaded.as_slice().unwrap() == streamed.as_slice().unwrap());
}

#[test]
#[ignore = "writes files for manual comparison"]
fn dump_files() {
    let dir = std::env::var("VORBIS_DUMP").unwrap();
    for (rate, channels, frames) in [
        (44_100u32, 2usize, 44_100usize),
        (16_000, 1, 12_345),
        (48_000, 6, 10_000),
    ] {
        let audio = tones(rate, channels, frames);
        let path = std::path::Path::new(&dir).join(format!("o{rate}_{channels}.ogg"));
        audio_samples_io::write_with(&path, &audio, &WriteOptions::new().codec(Codec::Vorbis)).unwrap();
    }
}

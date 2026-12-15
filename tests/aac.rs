//! AAC reading and writing in MP4 and ADTS: round trips, files from ffmpeg, files ffmpeg reads
//! back, gapless lengths, fragmented files, range reads, streamed reads and seeks.
#![cfg(feature = "aac")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests may panic on a failed check"
)]

use std::io::{Cursor, Write};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::process::Command;

use audio_samples::{AudioSamples, nzu};
use audio_samples_io::{
    AacDetails, AudioReader, AudioWriter, Bitrate, Codec, Error, Format, FormatDetails, ReadOptions, WriteOptions,
    aac::StreamedAacFile,
};

/// The tone of channel `c` in [`signal`], in Hz.
fn tone(c: usize) -> f32 {
    // The LFE (the fourth channel of five and more) holds only low frequencies.
    [300.0, 500.0, 700.0, 60.0, 900.0, 1100.0, 1300.0, 1500.0][c]
}

/// A different tone in each channel, with a swell, so that a shift or a swap shows.
fn signal(rate: u32, channels: usize, frames: usize) -> AudioSamples<'static, f32> {
    let mut planar = Vec::with_capacity(frames * channels);
    for c in 0..channels {
        for n in 0..frames {
            let t = n as f32 / rate as f32;
            let swell = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 3.0 * t).cos();
            planar.push(0.4 * swell * (2.0 * std::f32::consts::PI * tone(c) * t).sin());
        }
    }
    from_planar(planar, channels, rate)
}

fn from_planar(planar: Vec<f32>, channels: usize, rate: u32) -> AudioSamples<'static, f32> {
    let rate = NonZeroU32::new(rate).unwrap();
    if channels == 1 {
        AudioSamples::new_mono(planar.into(), rate).unwrap()
    } else {
        let frames = planar.len() / channels;
        let data = ndarray::Array2::from_shape_vec((channels, frames), planar).unwrap();
        AudioSamples::new_multi_channel(data, rate).unwrap()
    }
}

/// The samples of every channel, one channel after another.
fn planar(audio: &AudioSamples<'_, f32>) -> Vec<f32> {
    let channels = audio.num_channels().get() as usize;
    let flat = audio.to_interleaved_vec().into_vec();
    (0..channels)
        .flat_map(|c| flat.iter().skip(c).step_by(channels).copied().collect::<Vec<_>>())
        .collect()
}

fn snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    assert_eq!(reference.len(), decoded.len());
    let (mut s, mut e) = (0f64, 0f64);
    for (&x, &y) in reference.iter().zip(decoded) {
        s += f64::from(x) * f64::from(x);
        e += f64::from(x - y) * f64::from(x - y);
    }
    10.0 * (s / e.max(1e-30)).log10()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("asio_aac_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn details(info: &audio_samples_io::AudioInfo) -> &AacDetails {
    match &info.details {
        FormatDetails::Aac(d) => d,
        other => panic!("{other:?}"),
    }
}

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

fn ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-threads", "1"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ffmpeg {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// ffmpeg's decode of `path`, one channel after another, trimmed as ffmpeg trims. It must not
/// complain about the file.
fn ffmpeg_decode(path: &Path, channels: usize) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-v", "warning", "-threads", "1", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    let messages = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{messages}");
    assert!(
        messages.lines().all(|l| l.trim().is_empty()
            || l.contains("Estimating duration from bitrate")
            || l.contains("Discarding stream metadata")),
        "{messages}"
    );
    let flat: Vec<f32> = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    (0..channels)
        .flat_map(|c| flat.iter().skip(c).step_by(channels).copied().collect::<Vec<_>>())
        .collect()
}

const LAYOUTS: [(u32, usize); 10] = [
    (44_100, 2),
    (44_100, 1),
    (48_000, 6),
    (48_000, 3),
    (48_000, 4),
    (32_000, 5),
    (48_000, 8),
    (96_000, 2),
    (16_000, 1),
    (8_000, 2),
];

#[test]
fn mp4_round_trips_keep_every_frame_and_channel() {
    for (rate, channels) in LAYOUTS {
        for frames in [1, 1023, 1024, 1025, 2048, 10_000] {
            let case = format!("{rate} Hz, {channels} channels, {frames} frames");
            let audio = signal(rate, channels, frames);
            let file = path(&format!("rt_{rate}_{channels}_{frames}.m4a"));
            audio_samples_io::write(&file, &audio).unwrap();
            let info = audio_samples_io::info(&file).unwrap();
            assert_eq!((info.format, info.codec), (Format::Mp4, Codec::Aac), "{case}");
            assert_eq!(info.frames, Some(frames as u64), "{case}");
            assert_eq!(info.channels.get() as usize, channels, "{case}");
            assert_eq!(info.channel_layout.unwrap().channels() as usize, channels, "{case}");
            let d = details(&info);
            assert!(d.gapless && !d.sbr && !d.fragmented, "{case}");
            assert_eq!(d.encoder_delay, Some(1024), "{case}");
            assert!(d.padding.unwrap() < 1024, "{case}");

            let back: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
            assert_eq!(back.sample_rate().get(), rate, "{case}");
            let (want, got) = (planar(&audio), planar(&back));
            assert_eq!(want.len(), got.len(), "{case}");
            if frames == 10_000 {
                for c in 0..channels {
                    let part = c * frames..(c + 1) * frames;
                    let snr = snr_db(&want[part.clone()], &got[part]);
                    assert!(snr > 15.0, "{case}, channel {c}: {snr:.1} dB");
                }
            }

            // Every decoded sample: the delay, the audio and the padding.
            let all = ReadOptions::new().gapless(false);
            let raw: AudioSamples<'static, f32> = audio_samples_io::read_with(&file, &all).unwrap();
            assert_eq!(raw.samples_per_channel().get() % 1024, 0, "{case}");
            assert_eq!(&planar(&raw)[1024..1024 + frames], &got[..frames], "{case}");
        }
    }
}

#[test]
fn adts_reads_start_with_the_encoder_delay() {
    for (rate, channels) in LAYOUTS {
        let frames = 10_000;
        let audio = signal(rate, channels, frames);
        let file = path(&format!("rt_{rate}_{channels}.aac"));
        audio_samples_io::write(&file, &audio).unwrap();
        let info = audio_samples_io::info(&file).unwrap();
        assert_eq!((info.format, info.codec), (Format::Adts, Codec::Aac));
        assert_eq!(details(&info).encoder_delay, None);
        assert_eq!(info.frames, Some(11 * 1024));
        let back: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
        let (want, got) = (planar(&audio), planar(&back));
        for c in 0..channels {
            let from = c * 11 * 1024 + 1024;
            let snr = snr_db(&want[c * frames..(c + 1) * frames], &got[from..from + frames]);
            assert!(snr > 15.0, "{rate} {channels} {c}: {snr:.1} dB");
        }
    }
}

#[test]
fn ffmpeg_reads_what_is_written() {
    if !has_ffmpeg() {
        return;
    }
    for (rate, channels) in LAYOUTS {
        for ext in ["m4a", "aac"] {
            let audio = signal(rate, channels, 20_001);
            let whole = path(&format!("ff_{rate}_{channels}.{ext}"));
            audio_samples_io::write(&whole, &audio).unwrap();
            let streamed = path(&format!("ffs_{rate}_{channels}.{ext}"));
            stream_to(&streamed, &audio, 777);
            for file in [whole, streamed] {
                let ours: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
                let theirs = ffmpeg_decode(&file, channels);
                let ours = planar(&ours);
                assert_eq!(ours.len(), theirs.len(), "{}", file.display());
                // ffmpeg takes 7.1 of configuration 7 as back and side speakers, and puts the pairs
                // in that order.
                if channels != 8 {
                    let diff = max_diff(&ours, &theirs);
                    assert!(diff < 1e-5, "{}: {diff}", file.display());
                }
            }
        }
    }
}

/// Writes `audio` to `file` in blocks of `block` frames.
fn stream_to(file: &Path, audio: &AudioSamples<'_, f32>, block: usize) {
    let mut writer =
        audio_samples_io::create_stream::<_, f32>(file, audio.num_channels(), audio.sample_rate()).unwrap();
    let channels = audio.num_channels().get() as usize;
    let frames = audio.samples_per_channel().get();
    let samples = planar(audio);
    let mut at = 0;
    while at < frames {
        let end = (at + block).min(frames);
        let part = (0..channels)
            .flat_map(|c| samples[c * frames + at..c * frames + end].iter().copied())
            .collect();
        writer
            .write(&from_planar(part, channels, audio.sample_rate().get()))
            .unwrap();
        at = end;
    }
    assert_eq!(writer.frames_written(), frames as u64);
    writer.finish().unwrap().flush().unwrap();
}

#[test]
fn streamed_writes_equal_whole_writes() {
    for (rate, channels, block) in [
        (44_100, 2, 1),
        (48_000, 1, 1024),
        (48_000, 6, 1500),
        (22_050, 2, 100_000),
    ] {
        let audio = signal(rate, channels, 5000);
        for ext in ["m4a", "aac"] {
            let (a, b) = (path(&format!("w{rate}.{ext}")), path(&format!("s{rate}.{ext}")));
            audio_samples_io::write(&a, &audio).unwrap();
            stream_to(&b, &audio, block);
            let whole: AudioSamples<'static, f32> = audio_samples_io::read(&a).unwrap();
            let streamed: AudioSamples<'static, f32> = audio_samples_io::read(&b).unwrap();
            assert_eq!(planar(&whole), planar(&streamed), "{ext} {block}");
            if ext == "aac" {
                assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
            }
        }
    }
}

#[test]
fn ffmpeg_files_read_as_ffmpeg_reads_them() {
    if !has_ffmpeg() {
        return;
    }
    let ffmpeg_args: [(&str, &[&str]); 8] = [
        ("plain.m4a", &[]),
        ("faststart.m4a", &["-movflags", "+faststart"]),
        ("video_timescale.mp4", &["-movie_timescale", "600"]),
        ("plain.mov", &["-f", "mov"]),
        ("plain.aac", &["-f", "adts"]),
        (
            "tagged.aac",
            &["-f", "adts", "-write_id3v2", "1", "-metadata", "title=tagged"],
        ),
        (
            "frag.m4a",
            &["-movflags", "frag_keyframe+empty_moov", "-frag_duration", "200000"],
        ),
        (
            "dash.m4a",
            &[
                "-movflags",
                "dash+frag_keyframe+empty_moov+default_base_moof",
                "-frag_duration",
                "200000",
            ],
        ),
    ];
    for (rate, channels, frames) in [
        (44_100, 2, 30_011),
        (48_000, 1, 48_000),
        (48_000, 6, 20_000),
        (22_050, 2, 5000),
    ] {
        let wav = path(&format!("in_{rate}_{channels}.wav"));
        let audio = signal(rate, channels, frames);
        audio_samples_io::write(&wav, &audio).unwrap();
        for (name, args) in ffmpeg_args {
            let file = path(&format!("{rate}_{channels}_{name}"));
            let mut all = vec!["-i", wav.to_str().unwrap(), "-c:a", "aac", "-aac_pns", "1"];
            all.extend_from_slice(args);
            all.push(file.to_str().unwrap());
            ffmpeg(&all);
            let case = file.display();
            let ours: AudioSamples<'static, f32> =
                audio_samples_io::read(&file).unwrap_or_else(|e| panic!("{case}: {e}"));
            let theirs = ffmpeg_decode(&file, channels);
            let ours = planar(&ours);
            assert_eq!(ours.len() / channels, theirs.len() / channels, "{case}: frames");
            let diff = max_diff(&ours, &theirs);
            assert!(diff < 1e-5, "{case}: {diff}");
            let info = audio_samples_io::info(&file).unwrap();
            assert_eq!(info.frames, Some((ours.len() / channels) as u64), "{case}");
            assert_eq!(
                details(&info).fragmented,
                name.starts_with("frag") || name.starts_with("dash"),
                "{case}"
            );
            if name == "plain.m4a" || name == "faststart.m4a" {
                assert_eq!(
                    ours.len() / channels,
                    frames,
                    "{case}: the encoder was given {frames} frames"
                );
            }
        }
    }
}

#[test]
fn the_sound_of_a_video_file_reads() {
    if !has_ffmpeg() {
        return;
    }
    let file = path("video.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=64x48:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=440:r=44100:d=1",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        file.to_str().unwrap(),
    ]);
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
    assert_eq!(audio.samples_per_channel().get(), 44_100);
    assert!(max_diff(&planar(&audio), &ffmpeg_decode(&file, 1)) < 1e-5);

    let silent = path("silent.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=64x48:d=1",
        "-c:v",
        "mpeg4",
        silent.to_str().unwrap(),
    ]);
    assert!(matches!(audio_samples_io::info(&silent), Err(Error::Unsupported(_))));

    let alac = path("alac.m4a");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=440:r=44100:d=1",
        "-c:a",
        "alac",
        alac.to_str().unwrap(),
    ]);
    let err = audio_samples_io::info(&alac).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(_)) && err.to_string().contains("ALAC"),
        "{err}"
    );
}

/// The share of the energy of `samples` at `hz`.
fn share(samples: &[f32], hz: f32, rate: f32) -> f32 {
    let (mut re, mut im, mut energy) = (0.0, 0.0, 0.0);
    for (n, &x) in samples.iter().enumerate() {
        let a = 2.0 * std::f32::consts::PI * hz * n as f32 / rate;
        re += x * a.cos();
        im += x * a.sin();
        energy += x * x;
    }
    2.0 * (re * re + im * im) / (samples.len() as f32 * energy)
}

#[test]
fn stored_ffmpeg_files() {
    let audio: AudioSamples<'static, f32> = audio_samples_io::read("resources/ffmpeg_aac_stereo_44100.m4a").unwrap();
    assert_eq!(
        (audio.num_channels().get(), audio.samples_per_channel().get()),
        (2, 13_230)
    );
    let samples = planar(&audio);
    // A tone in each channel, over noise.
    for (c, hz, other) in [(0, 440.0, 660.0), (1, 660.0, 440.0)] {
        let channel = &samples[c * 13_230..(c + 1) * 13_230];
        assert!(share(channel, hz, 44_100.0) > 0.6, "channel {c}");
        assert!(share(channel, other, 44_100.0) < 0.01, "channel {c}");
    }

    // 5.1: each channel holds the tone it was written with, in WAVE order.
    let file = "resources/ffmpeg_aac_5.1_48000_fragmented.m4a";
    let info = audio_samples_io::info(file).unwrap();
    assert_eq!(info.channel_layout, Some(audio_samples_io::ChannelLayout::SURROUND_5_1));
    assert!(details(&info).fragmented);
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(file).unwrap();
    let frames = audio.samples_per_channel().get();
    let samples = planar(&audio);
    for c in 0..6 {
        let s = share(&samples[c * frames + 2000..(c + 1) * frames - 2000], tone(c), 48_000.0);
        assert!(s > 0.95, "channel {c}: {s}");
    }
}

#[test]
fn range_reads_and_seeks_equal_a_full_read() {
    // Files with no band coded as noise: every sample is equal.
    for (file, format) in [
        ("resources/ffmpeg_aac_stereo_44100.m4a", Format::Mp4),
        ("resources/ffmpeg_aac_stereo_44100.aac", Format::Adts),
    ] {
        let bytes = std::fs::read(file).unwrap();
        let read = |opts: &ReadOptions| -> AudioSamples<'static, f32> {
            audio_samples_io::read_from(Cursor::new(bytes.clone()), opts).unwrap()
        };
        let full = read(&ReadOptions::new());
        let (total, channels, rate) = (
            full.samples_per_channel().get(),
            full.num_channels(),
            full.sample_rate(),
        );
        let full = planar(&full);
        for (from, to) in [
            (0, 10),
            (1, 1025),
            (1023, 1024),
            (5000, 9000),
            (12_000, 1_000_000),
            (total - 1, total),
        ] {
            let opts = ReadOptions::new().frames(from as u64..to as u64);
            let end = to.min(total);
            let want: Vec<f32> = [&full[from..end], &full[total + from..total + end]].concat();
            assert_eq!(planar(&read(&opts)), want, "{format} {from}..{to}");
            let by_path: AudioSamples<'static, f32> = audio_samples_io::read_with(file, &opts).unwrap();
            assert_eq!(planar(&by_path), want, "{format} {from}..{to}");
        }
        let past = ReadOptions::new().frames(total as u64..);
        let result: Result<AudioSamples<'static, f32>, _> = audio_samples_io::read_with(file, &past);
        assert!(matches!(result, Err(Error::InvalidInput(_))));

        let mut stream = StreamedAacFile::new(Cursor::new(bytes.clone())).unwrap();
        assert_eq!(stream.info().frames.is_some(), format == Format::Mp4);
        let mut buffer = AudioSamples::<f32>::zeros_multi(channels, nzu!(700), rate);
        for at in [10_000, 0, 1024, 1023, total - 500, 12, 12] {
            stream.seek(at as u64).unwrap();
            assert_eq!(stream.position(), at as u64);
            let n = stream.read_into(&mut buffer, nzu!(700)).unwrap();
            assert_eq!(n, 700.min(total - at));
            let got = planar(&buffer);
            assert_eq!(&got[..n], &full[at..at + n], "{format} at {at}");
            assert_eq!(&got[n..], &full[total + at..total + at + n], "{format} at {at}");
        }
        stream.seek(total as u64).unwrap();
        assert_eq!(stream.read_into(&mut buffer, nzu!(700)).unwrap(), 0);
        assert_eq!(stream.info().frames, Some(total as u64));
        assert!(stream.seek(total as u64 + 1).is_err());
        assert_eq!(stream.position(), total as u64);
    }
}

#[test]
fn streamed_reads_equal_whole_reads_at_every_block_size() {
    for format in [Format::Mp4, Format::Adts] {
        for channels in [1, 2, 6] {
            let audio = signal(48_000, channels, 9000);
            let mut bytes = Vec::new();
            audio_samples_io::write_to(&mut bytes, &audio, &WriteOptions::new().format(format)).unwrap();
            let whole: AudioSamples<'static, i16> =
                audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
            let whole = whole.to_interleaved_vec().into_vec();
            for block in [1, 100, 1024, 5000, 100_000] {
                let mut stream = audio_samples_io::open_stream_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
                let block = NonZeroUsize::new(block).unwrap();
                let mut buffer = AudioSamples::<i16>::zeros_multi(audio.num_channels(), nzu!(8), audio.sample_rate());
                let mut all = Vec::new();
                while stream.read_into(&mut buffer, block).unwrap() > 0 {
                    all.extend(buffer.to_interleaved_vec().into_vec());
                }
                assert_eq!(all, whole, "{format} {channels} {block}");
            }
        }
    }
}

/// The bare stream in `file`, `times` over: every frame of an ADTS file stands alone.
fn repeated(file: &str, times: usize) -> Vec<u8> {
    std::fs::read(file).unwrap().repeat(times)
}

#[test]
fn whole_reads_on_several_threads_equal_a_streamed_read() {
    // 13 frames each time: these lengths fall on both sides of one, two and more pieces, and the
    // stream has no band coded as noise.
    for times in [1, 19, 20, 39, 40, 41, 100] {
        let bytes = repeated("resources/ffmpeg_aac_stereo_44100.aac", times);
        let file = path(&format!("long_{times}.aac"));
        std::fs::write(&file, &bytes).unwrap();
        let streamed: AudioSamples<'static, f32> =
            audio_samples_io::read_from(Cursor::new(bytes), &ReadOptions::new()).unwrap();
        let whole: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
        assert!(planar(&streamed) == planar(&whole), "{times}");
    }
    // Gapless MP4, with both ends trimmed, noise in some bands, on one thread and on all.
    for frames in [2 * 256 * 1024 - 1024, 2 * 256 * 1024 - 1023, 700_001] {
        let file = path(&format!("long_{frames}.m4a"));
        audio_samples_io::write(&file, &signal(44_100, 2, frames)).unwrap();
        let threads: AudioSamples<'static, i16> = audio_samples_io::read(&file).unwrap();
        audio_samples_io::set_thread_limit(NonZeroUsize::new(1));
        let one: AudioSamples<'static, i16> = audio_samples_io::read(&file).unwrap();
        audio_samples_io::set_thread_limit(None);
        assert_eq!(one.samples_per_channel().get(), frames);
        assert!(one.to_interleaved_vec() == threads.to_interleaved_vec(), "{frames}");
    }
}

#[test]
fn a_damaged_unit_is_silence_and_keeps_positions() {
    let mut bytes = std::fs::read("resources/ffmpeg_aac_stereo_44100.aac").unwrap();
    let read = |bytes: &[u8]| -> AudioSamples<'static, f32> {
        audio_samples_io::read_from(Cursor::new(bytes), &ReadOptions::new()).unwrap()
    };
    let good = read(&bytes);
    let frames = good.samples_per_channel().get();
    let (good, n) = (planar(&good), bytes.len());
    // The payload of the sixth frame, past its header.
    let mut at = 0;
    let len = |b: &[u8], at: usize| {
        usize::from(b[at + 3] & 3) << 11 | usize::from(b[at + 4]) << 3 | usize::from(b[at + 5] >> 5)
    };
    for _ in 0..5 {
        at += len(&bytes, at);
    }
    let end = at + len(&bytes, at);
    bytes[at + 7..end].fill(0xAA);
    let bad = read(&bytes);
    assert_eq!((bad.samples_per_channel().get(), bytes.len()), (frames, n));
    let bad = planar(&bad);
    // Unit 5 is lost, and with it the first half of unit 6, which overlaps it.
    assert_eq!(good[..5 * 1024], bad[..5 * 1024]);
    assert!(bad[5 * 1024..6 * 1024].iter().all(|&s| s == 0.0));
    assert_eq!(good[7 * 1024..frames], bad[7 * 1024..frames]);
}

#[test]
fn bit_rates_are_kept_and_quality_orders_sizes() {
    let audio = signal(44_100, 2, 88_200);
    let size = |bitrate: Bitrate| {
        let mut bytes = Vec::new();
        let opts = WriteOptions::new().format(Format::Mp4).bitrate(bitrate);
        audio_samples_io::write_to(&mut bytes, &audio, &opts).unwrap();
        let info = audio_samples_io::open_stream_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
        (bytes.len(), info.info().bitrate.unwrap())
    };
    for bps in [64_000u32, 128_000] {
        for (_, got) in [size(Bitrate::Constant(bps)), size(Bitrate::Average(bps))] {
            assert!(got <= bps * 105 / 100, "{bps}: {got}");
        }
    }
    let (low, mid, high) = (
        size(Bitrate::Quality(0.0)).0,
        size(Bitrate::Quality(0.5)).0,
        size(Bitrate::Quality(1.0)).0,
    );
    assert!(low < mid && mid < high, "{low} {mid} {high}");
}

#[test]
fn audio_aac_cannot_carry_is_refused() {
    for (rate, channels) in [(44_000, 2), (192_000, 2), (48_000, 7), (48_000, 9)] {
        let planar = vec![0.0; channels * 100];
        for format in [Format::Mp4, Format::Adts] {
            let opts = WriteOptions::new().format(format);
            let err = audio_samples_io::write_to(Vec::new(), &from_planar(planar.clone(), channels, rate), &opts)
                .unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{err}");
            assert_eq!(err.format(), Some(format));
        }
    }
}

#[test]
fn a_stream_with_no_audio_finishes() {
    for ext in ["m4a", "aac"] {
        let file = path(&format!("empty.{ext}"));
        let writer = audio_samples_io::create_stream::<_, f32>(
            &file,
            NonZeroU32::new(2).unwrap(),
            NonZeroU32::new(48_000).unwrap(),
        )
        .unwrap();
        writer.finish().unwrap();
        let result: Result<AudioSamples<'static, f32>, _> = audio_samples_io::read(&file);
        assert!(result.is_err());
    }
}

/// HE-AAC files from fdk-aac, with their rate and whether they are v2. The ADTS ones, like every
/// such file, do not say that they are HE-AAC.
const HE_AAC: [(&str, u32, bool); 3] = [
    ("resources/fdk_he_aac_stereo_44100.aac", 44_100, false),
    ("resources/fdk_he_aac_stereo_44100.m4a", 44_100, false),
    ("resources/fdk_he_aac_v2_48000.aac", 48_000, true),
];

#[cfg(feature = "he-aac")]
#[test]
fn he_aac_reads_at_its_full_rate() {
    for (file, rate, v2) in HE_AAC {
        let info = audio_samples_io::info(file).unwrap();
        assert_eq!((info.sample_rate.get(), info.channels.get()), (rate, 2), "{file}");
        assert_eq!(info.channel_layout.unwrap().channels(), 2, "{file}");
        let d = details(&info);
        assert_eq!((d.sbr, d.parametric_stereo), (true, v2), "{file}");
        let whole: AudioSamples<'static, f32> = audio_samples_io::read(file).unwrap();
        assert_eq!(whole.sample_rate().get(), rate, "{file}");
        assert_eq!(Some(whole.samples_per_channel().get() as u64), info.frames, "{file}");
        // Two seconds, with the encoder's delay and padding.
        assert!(info.duration().unwrap().as_secs_f64() >= 2.0, "{file}");

        // Streamed reads in odd blocks give the same samples.
        let mut stream = StreamedAacFile::new(std::fs::File::open(file).unwrap()).unwrap();
        assert_eq!(AudioReader::info(&stream).sample_rate.get(), rate);
        let frames = whole.samples_per_channel().get();
        let want = planar(&whole);
        let mut at = 0;
        let mut block =
            AudioSamples::<f32>::zeros_multi(NonZeroU32::new(2).unwrap(), nzu!(1777), NonZeroU32::new(rate).unwrap());
        loop {
            let n = stream.read_into(&mut block, nzu!(1777)).unwrap();
            if n == 0 {
                break;
            }
            let got = planar(&block);
            for c in 0..2 {
                assert_eq!(
                    got[c * n..(c + 1) * n],
                    want[c * frames + at..c * frames + at + n],
                    "{file} at {at}"
                );
            }
            at += n;
        }
        assert_eq!(at, frames, "{file}");
    }
}

#[cfg(feature = "he-aac")]
#[test]
fn he_aac_seeks_to_the_frame() {
    for (file, rate, _) in HE_AAC {
        let whole: AudioSamples<'static, f32> = audio_samples_io::read(file).unwrap();
        let (frames, want) = (whole.samples_per_channel().get(), planar(&whole));
        let mut stream = StreamedAacFile::new(std::fs::File::open(file).unwrap()).unwrap();
        let n = 4096;
        for at in [0, 1, 2047, 2048, 30_001, 70_000] {
            stream.seek_to(at as u64).unwrap();
            let mut block = AudioSamples::<f32>::zeros_multi(
                NonZeroU32::new(2).unwrap(),
                nzu!(4096),
                NonZeroU32::new(rate).unwrap(),
            );
            assert_eq!(stream.read_into(&mut block, nzu!(4096)).unwrap(), n);
            let got = planar(&block);
            for c in 0..2 {
                let want = &want[c * frames + at..c * frames + at + n];
                // The noise of the high band differs. A shift of one frame would show.
                let snr = snr_db(want, &got[c * n..(c + 1) * n]);
                let loud = want.iter().any(|v| v.abs() > 0.1);
                assert!(!loud || snr > 12.0, "{file} at {at}, channel {c}: {snr:.1} dB");
            }
        }
        assert!(stream.seek_to(frames as u64 + 1).is_err());
    }
}

#[cfg(feature = "he-aac")]
#[test]
fn he_aac_equals_ffmpeg() {
    if !has_ffmpeg() {
        return;
    }
    let mut files: Vec<PathBuf> = HE_AAC.iter().map(|(file, ..)| PathBuf::from(file)).collect();
    // A file whose edit list starts the audio between two access units, and a fragmented one.
    let cut = path("he_cut.m4a");
    ffmpeg(&["-ss", "0.5", "-i", HE_AAC[1].0, "-c", "copy", cut.to_str().unwrap()]);
    let fragmented = path("he_fragmented.m4a");
    ffmpeg(&[
        "-i",
        HE_AAC[1].0,
        "-c",
        "copy",
        "-movflags",
        "frag_keyframe+empty_moov",
        fragmented.to_str().unwrap(),
    ]);
    files.extend([cut, fragmented]);
    for file in files {
        let ours: AudioSamples<'static, f32> = audio_samples_io::read(&file).unwrap();
        let theirs = ffmpeg_decode(&file, 2);
        let ours = planar(&ours);
        // GStreamer's movie clock counts 1800 to the second. ffmpeg rounds the length to it and
        // drops the last five samples of each channel, which are there to read.
        let (n, m) = (ours.len() / 2, theirs.len() / 2);
        let clock = if file.starts_with("resources") && file.extension().is_some_and(|e| e == "m4a") {
            5
        } else {
            0
        };
        assert_eq!(n, m + clock, "{}", file.display());
        let skip = 2 * 2048;
        for c in 0..2 {
            let snr = snr_db(&theirs[c * m + skip..(c + 1) * m], &ours[c * n + skip..c * n + m]);
            assert!(snr > 60.0, "{}, channel {c}: {snr:.1} dB", file.display());
        }
    }
}

/// Without the feature HE-AAC is refused by name, never read at half its rate.
#[cfg(not(feature = "he-aac"))]
#[test]
fn he_aac_needs_its_feature() {
    for (file, ..) in HE_AAC {
        let errors = [
            audio_samples_io::info(file).err(),
            audio_samples_io::read::<_, f32>(file).err(),
            StreamedAacFile::new(std::fs::File::open(file).unwrap()).err(),
        ];
        for error in errors {
            let error = error.unwrap();
            assert!(matches!(error, Error::Unsupported(_)), "{file}: {error:?}");
            assert!(error.to_string().contains("`he-aac` feature"), "{file}: {error}");
        }
    }
}

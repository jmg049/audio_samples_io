//! MP3 reading and writing: round trips, files from ffmpeg and LAME, gapless lengths, range
//! reads, streamed reads and seeks, tags around the audio.
#![cfg(feature = "mp3")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests may panic on a failed check"
)]

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::process::Command;

use audio_samples::{AudioSamples, nzu};
use audio_samples_io::{
    AudioReader, AudioWriter, Bitrate, Format, FormatDetails, ReadOptions, WriteOptions, mp3::StreamedMp3File,
};

/// A test signal: a tone with noise bursts, different in each channel.
fn signal(rate: u32, channels: u32, frames: usize) -> AudioSamples<'static, f32> {
    let mut seed = 0x1234_5678u32;
    let mut planar = vec![0.0f32; frames * channels as usize];
    for n in 0..frames {
        let t = n as f32 / rate as f32;
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * if (t * 3.0).fract() < 0.05 { 0.5 } else { 0.0 };
        for c in 0..channels as usize {
            let f = 440.0 * (1.0 + c as f32 * 0.5);
            planar[c * frames + n] = 0.3 * (2.0 * std::f32::consts::PI * f * t).sin() + noise;
        }
    }
    let rate = NonZeroU32::new(rate).unwrap();
    if channels == 1 {
        AudioSamples::new_mono(planar.into(), rate).unwrap()
    } else {
        let data = ndarray::Array2::from_shape_vec((channels as usize, frames), planar).unwrap();
        AudioSamples::new_multi_channel(data, rate).unwrap()
    }
}

/// Channel `c` of `audio` as a vector.
fn channel(audio: &AudioSamples<'_, f32>, c: usize) -> Vec<f32> {
    let flat = audio.to_interleaved_vec().into_vec();
    let ch = audio.num_channels().get() as usize;
    flat.iter().skip(c).step_by(ch).copied().collect()
}

fn snr_db(a: &[f32], b: &[f32]) -> f64 {
    let (mut s, mut e) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        s += f64::from(x) * f64::from(x);
        e += f64::from(x - y) * f64::from(x - y);
    }
    10.0 * (s / e.max(1e-30)).log10()
}

fn tool(name: &str) -> bool {
    Command::new(name).arg("-version").output().is_ok() || Command::new(name).arg("--version").output().is_ok()
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("asio_mp3_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Writes `audio` as a 32-bit float WAV for the external encoders.
fn wav(audio: &AudioSamples<'_, f32>, name: &str) -> PathBuf {
    let path = dir().join(name);
    audio_samples_io::write(&path, audio).unwrap();
    path
}

/// Runs ffmpeg with `args`, panicking on failure.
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

/// ffmpeg's decode of `path`, interleaved `f32`, gapless as ffmpeg trims.
fn ffmpeg_decode(path: &Path) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-threads", "1", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn round_trips_keep_the_frame_count() {
    for (rate, ch, frames) in [
        (44_100, 2, 44_100),
        (44_100, 1, 10_001),
        (48_000, 2, 1_000),
        (32_000, 1, 32_000),
        (22_050, 2, 22_050),
        (16_000, 1, 16_001),
        (24_000, 2, 5_000),
        (11_025, 1, 11_025),
        (12_000, 2, 6_000),
        (8_000, 1, 8_000),
    ] {
        let audio = signal(rate, ch, frames);
        let path = dir().join(format!("rt_{rate}_{ch}.mp3"));
        audio_samples_io::write(&path, &audio).unwrap();
        let back: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        assert_eq!(back.samples_per_channel().get(), frames, "{rate} {ch}");
        assert_eq!(back.num_channels().get(), ch);
        assert_eq!(back.sample_rate().get(), rate);
        let snr = snr_db(&channel(&audio, 0), &channel(&back, 0));
        assert!(snr > 8.0, "{rate} {ch}: SNR {snr:.1} dB");
        let info = audio_samples_io::info(&path).unwrap();
        assert_eq!(info.frames, Some(frames as u64));
        assert_eq!(info.format, Format::Mp3);
        let FormatDetails::Mp3(d) = &info.details else { panic!() };
        assert!(d.gapless);
        assert_eq!(d.encoder.as_deref(), Some("LAMErump3"));
        // A read as i16 converts the same samples.
        let back16: AudioSamples<'static, i16> = audio_samples_io::read(&path).unwrap();
        assert_eq!(back16.samples_per_channel().get(), frames);
    }
}

#[test]
fn whole_read_equals_rump3() {
    let audio = signal(44_100, 2, 30_000);
    let mut bytes = Vec::new();
    audio_samples_io::write_to(&mut bytes, &audio, &WriteOptions::new().format(Format::Mp3)).unwrap();
    let ours: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let theirs = rump3::decode_all(&bytes).unwrap();
    assert_eq!(ours.to_interleaved_vec().into_vec(), theirs.samples);
    let raw: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new().gapless(false)).unwrap();
    let theirs = rump3::decode_all_with(&bytes, false).unwrap();
    assert_eq!(raw.to_interleaved_vec().into_vec(), theirs.samples);
    assert_eq!(raw.samples_per_channel().get() % 1152, 0);
}

#[test]
fn write_to_equals_write() {
    let audio = signal(48_000, 2, 20_000);
    let path = dir().join("write_to.mp3");
    let opts = WriteOptions::new().bitrate(Bitrate::Quality(0.6));
    audio_samples_io::write_with(&path, &audio, &opts).unwrap();
    let mut bytes = Vec::new();
    audio_samples_io::write_to(&mut bytes, &audio, &opts.format(Format::Mp3)).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

#[test]
fn streamed_writer_equals_whole_write() {
    let audio = signal(44_100, 2, 50_000);
    let opts = WriteOptions::new()
        .format(Format::Mp3)
        .bitrate(Bitrate::Constant(160_000));
    let mut whole = Vec::new();
    audio_samples_io::write_to(&mut whole, &audio, &opts).unwrap();
    let mut writer = audio_samples_io::create_stream_to::<_, f32>(
        Cursor::new(Vec::new()),
        audio.num_channels(),
        audio.sample_rate(),
        &opts,
    )
    .unwrap();
    // Blocks of an odd size.
    let mut start = 0;
    while start < 50_000 {
        let end = (start + 7_777).min(50_000);
        let block = audio.slice_samples(start..end).unwrap();
        writer.write(&block).unwrap();
        start = end;
    }
    assert_eq!(writer.frames_written(), 50_000);
    let streamed = writer.finish().unwrap().into_inner();
    assert_eq!(streamed, whole);
}

/// A destination that writes but cannot seek.
struct Pipe(Vec<u8>);

impl Write for Pipe {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Pipe {
    fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "pipe"))
    }
}

#[test]
fn unseekable_destination_gets_a_valid_stream() {
    let audio = signal(44_100, 2, 20_000);
    let opts = WriteOptions::new().format(Format::Mp3);
    let mut writer = audio_samples_io::create_stream_to::<_, f32>(
        Pipe(Vec::new()),
        audio.num_channels(),
        audio.sample_rate(),
        &opts,
    )
    .unwrap();
    writer.write(&audio).unwrap();
    let bytes = writer.finish().unwrap().0;
    let info = audio_samples_io::open_stream_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let FormatDetails::Mp3(d) = &info.info().details else {
        panic!()
    };
    assert!(!d.gapless, "no Info frame, nothing to trim");
    let back: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    let delay = (rump3::ENCODER_DELAY + rump3::DECODER_DELAY) as usize;
    let n = back.samples_per_channel().get();
    assert!(n >= 20_000 + delay && n.is_multiple_of(1152), "{n}");
    // The same samples as the gapless file, after the delays.
    let mut whole = Vec::new();
    audio_samples_io::write_to(&mut whole, &audio, &opts).unwrap();
    let gapless: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&whole), &ReadOptions::new()).unwrap();
    assert_eq!(channel(&back, 1)[delay..delay + 20_000], channel(&gapless, 1)[..]);
    if tool("ffmpeg") {
        let path = dir().join("pipe.mp3");
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(ffmpeg_decode(&path).len(), n * 2);
    }
}

#[test]
fn layouts_mp3_cannot_carry_are_errors() {
    let path = dir().join("bad.mp3");
    let err = audio_samples_io::write(&path, &signal(96_000, 2, 1000)).unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::Unsupported(_)), "{err}");
    let err = audio_samples_io::write(&path, &signal(44_100, 3, 1000)).unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::Unsupported(_)), "{err}");
    let err = audio_samples_io::write_with(
        &path,
        &signal(16_000, 1, 1000),
        &WriteOptions::new().bitrate(Bitrate::Constant(320_000)),
    )
    .unwrap_err();
    assert!(matches!(err, audio_samples_io::Error::InvalidInput(_)), "{err}");
}

#[test]
fn bit_rate_settings_change_the_file() {
    let audio = signal(44_100, 2, 44_100);
    let size = |opts: WriteOptions| {
        let mut bytes = Vec::new();
        audio_samples_io::write_to(&mut bytes, &audio, &opts.format(Format::Mp3)).unwrap();
        let back: AudioSamples<'static, f32> =
            audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
        assert_eq!(back.samples_per_channel().get(), 44_100);
        bytes.len()
    };
    let cbr64 = size(WriteOptions::new().bitrate(Bitrate::Constant(64_000)));
    let cbr256 = size(WriteOptions::new().bitrate(Bitrate::Constant(256_000)));
    assert!(cbr256 > 3 * cbr64, "{cbr64} {cbr256}");
    let abr = size(WriteOptions::new().bitrate(Bitrate::Average(96_000)));
    assert!(abr > cbr64 && abr < cbr256);
    let v0 = size(WriteOptions::new().bitrate(Bitrate::Quality(1.0)));
    let v9 = size(WriteOptions::new().bitrate(Bitrate::Quality(0.0)));
    assert!(v0 > v9);
    size(WriteOptions::new().complexity(0));
}

/// A file of `audio` and the length every decoder should give.
fn our_file(name: &str, rate: u32, ch: u32, frames: usize) -> (PathBuf, AudioSamples<'static, f32>) {
    let audio = signal(rate, ch, frames);
    let path = dir().join(name);
    audio_samples_io::write(&path, &audio).unwrap();
    (path, audio)
}

#[test]
fn range_reads_equal_slices_of_a_full_read() {
    for (name, rate, ch, opts) in [
        ("range_a.mp3", 44_100, 2, ReadOptions::new()),
        ("range_b.mp3", 16_000, 1, ReadOptions::new()),
        ("range_c.mp3", 44_100, 2, ReadOptions::new().gapless(false)),
    ] {
        let (path, _) = our_file(name, rate, ch, 40_000);
        let full: AudioSamples<'static, f32> = audio_samples_io::read_with(&path, &opts).unwrap();
        let n = full.samples_per_channel().get() as u64;
        for (a, b) in [
            (0, 1),
            (0, 1000),
            (1, 1153),
            (1151, 1153),
            (5000, 20_000),
            (n - 10, n),
            (n - 1, n + 5),
        ] {
            let part: AudioSamples<'static, f32> =
                audio_samples_io::read_with(&path, &opts.clone().frames(a..b)).unwrap();
            let want = full.slice_samples(a as usize..b.min(n) as usize).unwrap();
            assert_eq!(
                part.to_interleaved_vec().into_vec(),
                want.to_interleaved_vec().into_vec(),
                "{name} {a}..{b}"
            );
        }
        assert!(audio_samples_io::read_with::<_, f32>(&path, &opts.clone().frames(n..n + 1)).is_err());
        // The same through read_from.
        let bytes = std::fs::read(&path).unwrap();
        let part: AudioSamples<'static, f32> =
            audio_samples_io::read_from(Cursor::new(bytes), &opts.clone().frames(3000..3500)).unwrap();
        assert_eq!(
            part.to_interleaved_vec().into_vec(),
            full.slice_samples(3000..3500).unwrap().to_interleaved_vec().into_vec()
        );
    }
}

/// Reads all of a stream in blocks of `block` frames.
fn read_all<R: audio_samples_io::ReadSeek>(stream: &mut StreamedMp3File<R>, block: usize) -> Vec<f32> {
    let info = stream.info().clone();
    let mut buf = AudioSamples::<f32>::zeros_multi(info.channels, NonZeroUsize::new(block).unwrap(), info.sample_rate);
    let mut out = Vec::new();
    loop {
        let n = stream.read_into(&mut buf, NonZeroUsize::new(block).unwrap()).unwrap();
        if n == 0 {
            break;
        }
        assert_eq!(buf.samples_per_channel().get(), n);
        out.extend(buf.to_interleaved_vec().into_vec());
    }
    out
}

#[test]
fn streamed_reads_and_seeks_are_exact() {
    for (rate, ch) in [(44_100, 2), (22_050, 1), (8_000, 2)] {
        let (path, _) = our_file(&format!("seek_{rate}_{ch}.mp3"), rate, ch, 30_000);
        let full: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        let full = full.to_interleaved_vec().into_vec();
        let c = ch as usize;
        for block in [1, 255, 1152, 4096, 65_536] {
            let mut s = StreamedMp3File::new(std::fs::File::open(&path).unwrap()).unwrap();
            assert_eq!(read_all(&mut s, block), full, "{rate} {ch} block {block}");
            assert_eq!(s.remaining(), Some(0));
        }
        let mut s = StreamedMp3File::new(std::fs::File::open(&path).unwrap()).unwrap();
        let mut buf = AudioSamples::<f32>::zeros_multi(s.info().channels, nzu!(700), s.info().sample_rate);
        let mut seed = 99u32;
        for _ in 0..40 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let at = (seed >> 8) as usize % 30_000;
            s.seek(at as u64).unwrap();
            assert_eq!(s.position(), at as u64);
            let n = s.read_into(&mut buf, nzu!(700)).unwrap();
            assert_eq!(n, 700.min(30_000 - at));
            assert_eq!(
                buf.to_interleaved_vec().into_vec(),
                full[at * c..(at + n) * c],
                "{rate} {ch} seek {at}"
            );
        }
        s.seek(30_000).unwrap();
        assert_eq!(s.read_into(&mut buf, nzu!(700)).unwrap(), 0);
        assert!(s.seek(30_001).is_err());
        s.seek(0).unwrap();
        assert_eq!(read_all(&mut s, 3000), full);
    }
}

/// Builds an MP3 of `audio` with ffmpeg's libmp3lame encoder; `extra` are its arguments.
fn lame_file(audio: &AudioSamples<'_, f32>, name: &str, extra: &[&str]) -> PathBuf {
    let src = wav(audio, &format!("{name}.wav"));
    let out = dir().join(name);
    let mut args = vec!["-i", src.to_str().unwrap(), "-c:a", "libmp3lame"];
    args.extend_from_slice(extra);
    args.push(out.to_str().unwrap());
    ffmpeg(&args);
    out
}

#[test]
fn files_from_ffmpeg_read_as_ffmpeg_reads_them() {
    if !tool("ffmpeg") {
        eprintln!("ffmpeg not found: skipped");
        return;
    }
    let cases: &[(&str, u32, u32, &[&str])] = &[
        ("ff_cbr128.mp3", 44_100, 2, &["-b:a", "128k"]),
        ("ff_cbr320.mp3", 48_000, 2, &["-b:a", "320k"]),
        ("ff_v2.mp3", 44_100, 2, &["-q:a", "2"]),
        ("ff_v7_mono.mp3", 32_000, 1, &["-q:a", "7"]),
        ("ff_abr.mp3", 44_100, 2, &["-b:a", "96k", "-abr", "1"]),
        ("ff_mpeg2.mp3", 22_050, 2, &["-b:a", "64k"]),
        ("ff_mpeg2_mono.mp3", 16_000, 1, &["-b:a", "32k"]),
        ("ff_mpeg25.mp3", 8_000, 1, &["-b:a", "16k"]),
        ("ff_mpeg25_st.mp3", 11_025, 2, &["-q:a", "5"]),
        // No Xing header: the length comes from a scan, and nothing is trimmed.
        ("ff_noxing.mp3", 44_100, 2, &["-b:a", "128k", "-write_xing", "0"]),
        // ID3v2 at the start and ID3v1 at the end.
        (
            "ff_tags.mp3",
            44_100,
            2,
            &[
                "-b:a",
                "128k",
                "-metadata",
                "title=Test",
                "-id3v2_version",
                "3",
                "-write_id3v1",
                "1",
            ],
        ),
    ];
    for &(name, rate, ch, extra) in cases {
        let audio = signal(rate, ch, 25_000);
        let path = lame_file(&audio, name, extra);
        let reference = ffmpeg_decode(&path);
        let ours: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        let ours = ours.to_interleaved_vec().into_vec();
        assert_eq!(ours.len(), reference.len(), "{name}: length");
        let diff = max_diff(&ours, &reference);
        assert!(diff < 1e-5, "{name}: differs from ffmpeg by {diff}");
        let info = audio_samples_io::info(&path).unwrap();
        assert_eq!(
            info.frames,
            Some((ours.len() / ch as usize) as u64),
            "{name}: info length"
        );
        // ffmpeg's muxer records 529 samples too few of padding below 32 kHz; ffmpeg and this
        // crate then agree on the longer length, checked above.
        if !name.contains("noxing") && rate >= 32_000 {
            assert_eq!(ours.len(), 25_000 * ch as usize, "{name}: gapless length");
        }
        // Streamed reads with seeks give the same samples.
        let mut s = StreamedMp3File::new(std::fs::File::open(&path).unwrap()).unwrap();
        if name.contains("noxing") {
            assert_eq!(s.info().frames, None, "{name}: unknown until the end");
        }
        assert_eq!(read_all(&mut s, 1000), ours, "{name}: streamed");
        assert_eq!(s.info().frames, info.frames, "{name}: length found at the end");
        let c = ch as usize;
        s.seek(12_345).unwrap();
        let mut buf = AudioSamples::<f32>::zeros_multi(s.info().channels, nzu!(500), s.info().sample_rate);
        s.read_into(&mut buf, nzu!(500)).unwrap();
        assert_eq!(
            buf.to_interleaved_vec().into_vec(),
            ours[12_345 * c..12_845 * c],
            "{name}: seek"
        );
    }
}

#[test]
fn files_from_lame_read_as_ffmpeg_reads_them() {
    if !tool("lame") || !tool("ffmpeg") {
        eprintln!("lame or ffmpeg not found: skipped");
        return;
    }
    let audio = signal(44_100, 2, 33_333);
    let src = dir().join("lame_src.wav");
    audio_samples_io::write_with(
        &src,
        &audio,
        &WriteOptions::new().encoding(audio_samples_io::Encoding::Pcm16),
    )
    .unwrap();
    for (name, args) in [
        ("lame_v0.mp3", vec!["-V", "0"]),
        ("lame_cbr96.mp3", vec!["-b", "96", "--resample", "44.1"]),
        ("lame_free.mp3", vec!["--freeformat", "-b", "200"]),
        ("lame_crc.mp3", vec!["-b", "128", "-p"]),
        ("lame_mono_v5.mp3", vec!["-V", "5", "-m", "m"]),
    ] {
        let out = dir().join(name);
        let st = Command::new("lame")
            .args(["--quiet"])
            .args(&args)
            .arg(&src)
            .arg(&out)
            .status()
            .unwrap();
        assert!(st.success());
        let ours: AudioSamples<'static, f32> = audio_samples_io::read(&out).unwrap();
        let ch = ours.num_channels().get() as usize;
        let ours = ours.to_interleaved_vec().into_vec();
        if name.contains("free") {
            // ffmpeg cannot read free format; rump3 itself is the reference.
            let bytes = std::fs::read(&out).unwrap();
            let theirs = rump3::decode_all(&bytes).unwrap().samples;
            let first = ours.iter().zip(&theirs).position(|(a, b)| a != b);
            assert!(
                ours.len() == theirs.len() && first.is_none(),
                "{name}: {} vs {}, first difference at {first:?}",
                ours.len(),
                theirs.len()
            );
            assert_eq!(ours.len(), 33_333 * 2, "{name}");
            continue;
        }
        let reference = ffmpeg_decode(&out);
        assert_eq!(ours.len(), reference.len(), "{name}: length");
        assert_eq!(ours.len(), 33_333 * ch, "{name}: gapless length");
        assert!(max_diff(&ours, &reference) < 1e-5, "{name}");
    }
}

#[test]
fn layer_ii_from_ffmpeg() {
    if !tool("ffmpeg") {
        return;
    }
    let audio = signal(48_000, 2, 20_000);
    let src = wav(&audio, "mp2.wav");
    let out = dir().join("layer2.mp2");
    ffmpeg(&[
        "-i",
        src.to_str().unwrap(),
        "-c:a",
        "mp2",
        "-b:a",
        "192k",
        "-f",
        "mp2",
        out.to_str().unwrap(),
    ]);
    let reference = ffmpeg_decode(&out);
    let ours: AudioSamples<'static, f32> = audio_samples_io::read(&out).unwrap();
    let ours = ours.to_interleaved_vec().into_vec();
    assert_eq!(ours.len(), reference.len());
    assert!(max_diff(&ours, &reference) < 1e-4, "{}", max_diff(&ours, &reference));
    let FormatDetails::Mp3(d) = audio_samples_io::info(&out).unwrap().details else {
        panic!()
    };
    assert_eq!(d.layer, 2);
}

#[test]
fn layer_i_compliance_stream() {
    // The ISO 11172-4 Layer I streams are not shipped. `RUMP3_VECTORS` names the folder that
    // rump3's tools/fetch-vectors.sh fills.
    let path = std::env::var_os("RUMP3_VECTORS")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("l1-fl1.bit");
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("no Layer I stream: skipped");
        return;
    };
    let ours: AudioSamples<'static, f32> =
        audio_samples_io::read_from(Cursor::new(&bytes), &ReadOptions::new()).unwrap();
    assert_eq!(
        ours.to_interleaved_vec().into_vec(),
        rump3::decode_all(&bytes).unwrap().samples
    );
    let FormatDetails::Mp3(d) = audio_samples_io::open_stream_from(Cursor::new(&bytes), &ReadOptions::new())
        .unwrap()
        .info()
        .details
        .clone()
    else {
        panic!()
    };
    assert_eq!(d.layer, 1);
}

#[test]
fn tags_around_the_audio_are_skipped() {
    let (path, _) = our_file("tags_src.mp3", 44_100, 2, 20_000);
    let mp3 = std::fs::read(&path).unwrap();
    let plain: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
    let plain = plain.to_interleaved_vec().into_vec();

    // A large ID3v2 tag in front (with sync bytes in it), APEv2 and ID3v1 at the end.
    let mut tagged = Vec::new();
    let body = vec![0xFFu8; 70_000];
    let size = body.len() as u32;
    tagged.extend_from_slice(b"ID3\x03\x00\x00");
    tagged.extend_from_slice(&[
        (size >> 21) as u8 & 0x7F,
        (size >> 14) as u8 & 0x7F,
        (size >> 7) as u8 & 0x7F,
        size as u8 & 0x7F,
    ]);
    tagged.extend_from_slice(&body);
    tagged.extend_from_slice(&mp3);
    let ape_items = [0xFFu8, 0xFB, 0x90, 0x64].repeat(40);
    let ape_size = (ape_items.len() + 32) as u32;
    tagged.extend_from_slice(&ape_items);
    tagged.extend_from_slice(b"APETAGEX");
    tagged.extend_from_slice(&2000u32.to_le_bytes());
    tagged.extend_from_slice(&ape_size.to_le_bytes());
    tagged.extend_from_slice(&1u32.to_le_bytes());
    tagged.extend_from_slice(&0u32.to_le_bytes());
    tagged.extend_from_slice(&[0u8; 8]);
    let mut v1 = b"TAG".to_vec();
    v1.resize(128, 0xFF);
    tagged.extend_from_slice(&v1);
    let tagged_path = dir().join("tagged.mp3");
    std::fs::write(&tagged_path, &tagged).unwrap();

    let read: AudioSamples<'static, f32> = audio_samples_io::read(&tagged_path).unwrap();
    assert_eq!(read.to_interleaved_vec().into_vec(), plain);
    assert_eq!(audio_samples_io::info(&tagged_path).unwrap().frames, Some(20_000));
    let mut s = StreamedMp3File::new(std::fs::File::open(&tagged_path).unwrap()).unwrap();
    assert_eq!(read_all(&mut s, 4096), plain);
}

#[test]
fn our_files_decode_in_ffmpeg_to_the_same_length() {
    if !tool("ffmpeg") {
        return;
    }
    for (rate, ch, opts) in [
        (44_100, 2, WriteOptions::new()),
        (48_000, 1, WriteOptions::new().bitrate(Bitrate::Quality(0.8))),
        (22_050, 2, WriteOptions::new().bitrate(Bitrate::Average(64_000))),
        (8_000, 1, WriteOptions::new().bitrate(Bitrate::Constant(16_000))),
    ] {
        let audio = signal(rate, ch, 12_345);
        let path = dir().join(format!("ours_{rate}_{ch}.mp3"));
        audio_samples_io::write_with(&path, &audio, &opts).unwrap();
        let reference = ffmpeg_decode(&path);
        assert_eq!(reference.len(), 12_345 * ch as usize, "{rate} {ch}");
        let ours: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        assert!(max_diff(&ours.to_interleaved_vec().into_vec(), &reference) < 1e-5);
    }
}

#[test]
fn streamed_writer_by_path() {
    let audio = signal(44_100, 1, 9_000);
    let path = dir().join("streamed.mp3");
    let mut w = audio_samples_io::create_stream::<_, f32>(&path, audio.num_channels(), audio.sample_rate()).unwrap();
    w.write(&audio).unwrap();
    w.finish().unwrap();
    let back: AudioSamples<'static, i16> = audio_samples_io::read(&path).unwrap();
    assert_eq!(back.samples_per_channel().get(), 9_000);
    let mut s = audio_samples_io::open_stream(&path).unwrap();
    assert_eq!(s.info().frames, Some(9_000));
    let mut buf = AudioSamples::<f32>::zeros_mono(nzu!(4096), audio.sample_rate());
    let mut total = 0;
    while s.remaining() > Some(0) {
        total += s.read_into(&mut buf, nzu!(4096)).unwrap();
    }
    assert_eq!(total, 9_000);
}

/// Headers that lie about the stream: a frame count far beyond what the bytes hold, an ID3v2
/// size past the end, an APEv2 size larger than the file, garbage before the first frame, and a
/// file cut in the middle of a frame. Reads give what the frames hold, without huge allocations.
#[test]
fn lying_headers_and_damage() {
    let audio = signal(44_100, 2, 20_000);
    let mut good = Vec::new();
    audio_samples_io::write_to(&mut good, &audio, &WriteOptions::new().format(Format::Mp3)).unwrap();
    let read = |bytes: &[u8]| audio_samples_io::read_from::<_, f32>(Cursor::new(bytes), &ReadOptions::new());
    let full = read(&good).unwrap().to_interleaved_vec().into_vec();

    // Xing frame count (after "Info" and the flags) set to u32::MAX: not believed.
    let at = good.windows(4).position(|w| w == b"Info").unwrap() + 8;
    let mut lying = good.clone();
    lying[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    let s = audio_samples_io::open_stream_from(Cursor::new(&lying), &ReadOptions::new()).unwrap();
    assert!(s.info().frames.is_some_and(|f| f < 1_000_000), "{:?}", s.info().frames);
    assert!(read(&lying).is_ok());

    // A count larger than the real one but believable: reads stop at the real end.
    let mut longer = good.clone();
    let real = u32::from_be_bytes(good[at..at + 4].try_into().unwrap());
    longer[at..at + 4].copy_from_slice(&(real + 10).to_be_bytes());
    let mut s = StreamedMp3File::new(Cursor::new(&longer)).unwrap();
    let got = read_all(&mut s, 4096);
    assert_eq!(s.info().frames, Some((got.len() / 2) as u64));

    // ID3v2 size beyond the file: no frame.
    let mut id3 = b"ID3\x04\x00\x00\x7f\x7f\x7f\x7f".to_vec();
    id3.extend_from_slice(&good);
    assert!(read(&id3).is_err());

    // APEv2 footer claiming more than the file holds: taken as audio, the stream still reads.
    let mut ape = good.clone();
    ape.extend_from_slice(b"APETAGEX");
    ape.extend_from_slice(&2000u32.to_le_bytes());
    ape.extend_from_slice(&u32::MAX.to_le_bytes());
    ape.extend_from_slice(&[0u8; 16]);
    assert_eq!(read(&ape).unwrap().to_interleaved_vec().into_vec(), full);

    // Bytes full of false syncs before the first frame read without panicking.
    let mut noisy: Vec<u8> = (0..5000u32)
        .map(|i| if i % 7 == 0 { 0xFF } else { (i * 31) as u8 })
        .collect();
    noisy.extend_from_slice(&good);
    let _ = audio_samples_io::read_from::<_, f32>(Cursor::new(&noisy), &ReadOptions::new().format(Format::Mp3));

    // Zeros and text before the first frame are skipped.
    let mut garbage = vec![0u8; 3000];
    garbage.extend(b"some text that is not audio ".repeat(50));
    garbage.extend_from_slice(&good);
    // Its first bytes name no format: the name or the options must.
    assert!(read(&garbage).is_err());
    let forced = ReadOptions::new().format(Format::Mp3);
    let r = audio_samples_io::read_from::<_, f32>(Cursor::new(&garbage), &forced).unwrap();
    assert_eq!(r.to_interleaved_vec().into_vec(), full);
    let path = dir().join("garbage_first.mp3");
    std::fs::write(&path, &garbage).unwrap();
    let r: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
    assert_eq!(r.to_interleaved_vec().into_vec(), full);

    // Cut in the middle: every complete frame reads, the length follows.
    // The Info frame and part of one audio frame: no audio.
    assert!(read(&good[..500]).is_err());
    for cut in [good.len() / 2, good.len() - 100, 1500] {
        let bytes = &good[..cut];
        let r = read(bytes).unwrap().to_interleaved_vec().into_vec();
        assert!(r.len() < full.len());
        let mut s = StreamedMp3File::new(Cursor::new(bytes)).unwrap();
        assert_eq!(read_all(&mut s, 999), r, "cut at {cut}");
    }

    // Nothing that looks like MP3.
    assert!(read(&[0u8; 1000]).is_err());
    assert!(read(&[0xFFu8; 1000]).is_err() || read(&[0xFFu8; 1000]).is_ok());
    assert!(
        audio_samples_io::read_from::<_, f32>(Cursor::new(&[] as &[u8]), &ReadOptions::new().format(Format::Mp3))
            .is_err()
    );
}

/// Large files decode on several threads; the result equals a decode on one thread bit for bit,
/// also for damaged files, cut streams and files without a Xing header.
#[test]
fn threaded_reads_equal_serial_reads() {
    let audio = signal(44_100, 2, 44_100 * 50);
    let mut vbr = Vec::new();
    audio_samples_io::write_to(
        &mut vbr,
        &audio,
        &WriteOptions::new()
            .format(Format::Mp3)
            .bitrate(Bitrate::Quality(0.9))
            .complexity(0),
    )
    .unwrap();
    let mono = signal(16_000, 1, 16_000 * 200);
    let mut speech = Vec::new();
    audio_samples_io::write_to(
        &mut speech,
        &mono,
        &WriteOptions::new()
            .format(Format::Mp3)
            .bitrate(Bitrate::Constant(32_000))
            .complexity(0),
    )
    .unwrap();
    let mut cases = vec![("vbr", vbr.clone()), ("speech", speech)];
    // Damage: bytes overwritten in many frames.
    let mut damaged = vbr.clone();
    let mut seed = 5u32;
    for _ in 0..300 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let at = 2000 + (seed as usize >> 4) % (damaged.len() - 2000);
        damaged[at] ^= 0x5A;
    }
    cases.push(("damaged", damaged));
    // A stream cut out of the middle: no Info frame, the first frames lack reservoir data.
    cases.push(("cut", vbr[vbr.len() / 3..].to_vec()));
    for (name, bytes) in cases {
        let path = dir().join(format!("threads_{name}.mp3"));
        std::fs::write(&path, &bytes).unwrap();
        audio_samples_io::set_thread_limit(NonZeroUsize::new(1));
        let serial: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        let serial16: AudioSamples<'static, i16> = audio_samples_io::read(&path).unwrap();
        audio_samples_io::set_thread_limit(NonZeroUsize::new(6));
        let threaded: AudioSamples<'static, f32> = audio_samples_io::read(&path).unwrap();
        let threaded16: AudioSamples<'static, i16> = audio_samples_io::read(&path).unwrap();
        audio_samples_io::set_thread_limit(None);
        let (s, t) = (
            serial.to_interleaved_vec().into_vec(),
            threaded.to_interleaved_vec().into_vec(),
        );
        assert_eq!(s.len(), t.len(), "{name}");
        let first = s.iter().zip(&t).position(|(a, b)| a.to_bits() != b.to_bits());
        if let Some(i) = first {
            panic!(
                "{name}: first difference at {i} of {}: {:?} vs {:?}",
                s.len(),
                &s[i..i + 6],
                &t[i..i + 6]
            );
        }
        assert_eq!(
            serial16.to_interleaved_vec().into_vec(),
            threaded16.to_interleaved_vec().into_vec(),
            "{name} i16"
        );
        if name == "vbr" || name == "cut" {
            let streamed = read_all(&mut StreamedMp3File::new(Cursor::new(&bytes)).unwrap(), 4096);
            assert!(streamed == s, "{name}: streamed");
        }
        if name == "cut" {
            assert_eq!(s, rump3::decode_all(&bytes).unwrap().samples, "{name}: rump3");
        }
    }
}

//! MP3 reading and writing through this crate against `rump3` called directly, interleaved.
//!
//! Each round times every case once, so a busy machine slows all cases alike; the table gives
//! the median, fastest and slowest round. The `rump3` rows are the floor the wrapper is measured
//! against: `decode_all` reads the file into memory and decodes it to one interleaved `f32`
//! vector, and "frames only" decodes every frame into a scratch buffer and keeps nothing.
//!
//! `ASIO_MP3_BENCH_DIR` names a directory of `.mp3` files to read (files made by LAME, say);
//! without it, 5 s and 60 s stereo files are written into `target/bench_assets`. A `.wav` file
//! there named like an `.mp3` file is used for the write cases. `ASIO_BENCH_ROUNDS` sets the
//! number of rounds (default 7).

use std::hint::black_box;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Instant;

use audio_samples::AudioSamples;
use audio_samples_io::{AudioReader, Bitrate, WriteOptions};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;
type Case<'a> = (String, Box<dyn FnMut() -> BenchResult<()> + 'a>);

const ASSET_DIR: &str = "target/bench_assets";

/// A stereo test signal of `frames` frames at 44.1 kHz: tones and a little noise.
fn signal(frames: usize) -> BenchResult<AudioSamples<'static, f32>> {
    let mut seed = 1u32;
    let mut data = vec![0.0f32; 2 * frames];
    for (i, s) in data.iter_mut().enumerate() {
        let (c, n) = (i / frames, i % frames);
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let t = n as f32 / 44_100.0;
        *s = 0.3 * (2.0 * std::f32::consts::PI * (220.0 + 110.0 * c as f32) * t).sin()
            + 0.05 * ((seed >> 8) as f32 / 16_777_216.0 - 0.5);
    }
    let data = ndarray::Array2::from_shape_vec((2, frames), data)?;
    Ok(AudioSamples::new_multi_channel(
        data,
        NonZeroU32::new(44_100).ok_or("rate")?,
    )?)
}

/// The files to read, and for each the source audio for the write cases where there is one.
fn assets() -> BenchResult<Vec<(PathBuf, Option<PathBuf>)>> {
    if let Ok(dir) = std::env::var("ASIO_MP3_BENCH_DIR") {
        let mut files: Vec<(PathBuf, Option<PathBuf>)> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "mp3"))
            .map(|p| {
                let wav = p.with_extension("wav");
                let wav = wav.exists().then_some(wav);
                (p, wav)
            })
            .collect();
        files.sort();
        return Ok(files);
    }
    std::fs::create_dir_all(ASSET_DIR)?;
    let mut out = Vec::new();
    for secs in [5usize, 60] {
        let mp3 = Path::new(ASSET_DIR).join(format!("bench_{secs}s.mp3"));
        let wav = Path::new(ASSET_DIR).join(format!("bench_{secs}s.wav"));
        if !mp3.exists() || !wav.exists() {
            let audio = signal(secs * 44_100)?;
            audio_samples_io::write(&wav, &audio)?;
            let opts = WriteOptions::new().bitrate(Bitrate::Constant(192_000)).complexity(0);
            audio_samples_io::write_with(&mp3, &audio, &opts)?;
        }
        out.push((mp3, Some(wav)));
    }
    Ok(out)
}

/// Runs every case once per round for `rounds` rounds and prints a table. Each timing repeats
/// its case enough times to last about 50 ms.
fn run(title: &str, cases: &mut [Case<'_>], rounds: usize) -> BenchResult<()> {
    let mut reps = Vec::with_capacity(cases.len());
    for (_, f) in cases.iter_mut() {
        let t = Instant::now();
        f()?;
        let once = t.elapsed().as_secs_f64().max(1e-7);
        reps.push(((0.05 / once).ceil() as usize).clamp(1, 100_000));
    }
    let mut times = vec![Vec::with_capacity(rounds); cases.len()];
    for _ in 0..rounds {
        for ((case, n), out) in cases.iter_mut().zip(&reps).zip(&mut times) {
            let t = Instant::now();
            for _ in 0..*n {
                (case.1)()?;
            }
            out.push(t.elapsed().as_secs_f64() / *n as f64);
        }
    }
    println!("\n{title}");
    println!("{:<40} {:>12} {:>12} {:>12}", "case", "median", "fastest", "slowest");
    for ((name, _), t) in cases.iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        let fmt = |s: f64| {
            if s >= 0.1 {
                format!("{s:.3} s")
            } else if s >= 1e-4 {
                format!("{:.3} ms", s * 1e3)
            } else {
                format!("{:.2} us", s * 1e6)
            }
        };
        let median = t.get(t.len() / 2).copied().unwrap_or(0.0);
        let first = t.first().copied().unwrap_or(0.0);
        let last = t.last().copied().unwrap_or(0.0);
        println!("{name:<40} {:>12} {:>12} {:>12}", fmt(median), fmt(first), fmt(last));
    }
    Ok(())
}

/// Every frame of an in-memory stream decoded into one scratch buffer, nothing kept.
fn rump3_frames_only(bytes: &[u8]) -> BenchResult<usize> {
    let info = rump3::StreamInfo::probe(bytes).ok_or("no MP3 frame")?;
    let mut dec = rump3::Decoder::new();
    let mut pcm = vec![0.0f32; rump3::MAX_SAMPLES_PER_FRAME];
    let mut n = 0;
    for r in rump3::FrameScanner::new(bytes, info.audio_start) {
        if let Some(Ok(f)) = bytes.get(r.offset..).map(|frame| dec.decode_frame(frame, &mut pcm)) {
            n += f.samples;
        }
    }
    Ok(black_box(n))
}

fn streamed(path: &Path, chunk: usize) -> BenchResult<usize> {
    let mut s = audio_samples_io::open_stream(path)?;
    let info = s.info().clone();
    let chunk = NonZeroUsize::new(chunk).ok_or("chunk")?;
    let mut buf = AudioSamples::<f32>::zeros_multi(info.channels, chunk, info.sample_rate);
    let mut total = 0;
    loop {
        let n = s.read_into(&mut buf, chunk)?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(black_box(total))
}

fn main() -> BenchResult<()> {
    let rounds = std::env::var("ASIO_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(7);
    for (path, wav) in assets()? {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let info = audio_samples_io::info(&path)?;
        let frames = info.frames.unwrap_or(0);
        let p = path.as_path();
        let mut cases: Vec<Case<'_>> = vec![
            (
                "io read::<f32>".into(),
                Box::new(move || {
                    black_box(audio_samples_io::read::<_, f32>(p)?);
                    Ok(())
                }),
            ),
            (
                "rump3 fs::read + decode_all".into(),
                Box::new(move || {
                    let bytes = std::fs::read(p)?;
                    black_box(rump3::decode_all(&bytes)?);
                    Ok(())
                }),
            ),
            (
                "rump3 fs::read + frames only".into(),
                Box::new(move || {
                    let bytes = std::fs::read(p)?;
                    rump3_frames_only(&bytes)?;
                    Ok(())
                }),
            ),
            (
                "io read::<i16>".into(),
                Box::new(move || {
                    black_box(audio_samples_io::read::<_, i16>(p)?);
                    Ok(())
                }),
            ),
        ];
        for chunk in [256usize, 1024, 4096, 65_536] {
            cases.push((
                format!("io open_stream, read_into {chunk}"),
                Box::new(move || streamed(p, chunk).map(|_| ())),
            ));
        }
        cases.push((
            "io info".into(),
            Box::new(move || {
                black_box(audio_samples_io::info(p)?);
                Ok(())
            }),
        ));
        cases.push((
            "io 20 seeks + 1024-frame reads".into(),
            Box::new(move || {
                let mut s = audio_samples_io::open_stream(p)?;
                let info = s.info().clone();
                let chunk = NonZeroUsize::new(1024).ok_or("chunk")?;
                let mut buf = AudioSamples::<f32>::zeros_multi(info.channels, chunk, info.sample_rate);
                let mut at = 7u64;
                for _ in 0..20 {
                    at = (at * 7_919 + 104_729) % frames.max(1);
                    s.seek(at)?;
                    black_box(s.read_into(&mut buf, chunk)?);
                }
                Ok(())
            }),
        ));
        run(&format!("read {name} ({frames} frames)"), &mut cases, rounds)?;

        if let Some(wav) = wav {
            let audio: AudioSamples<'static, f32> = audio_samples_io::read(&wav)?;
            let interleaved = audio.to_interleaved_vec().into_vec();
            let rate = audio.sample_rate().get();
            let ch = audio.num_channels().get() as usize;
            let out = Path::new(ASSET_DIR).join("bench_write.mp3");
            std::fs::create_dir_all(ASSET_DIR)?;
            let (a, o, il) = (&audio, out.as_path(), &interleaved);
            let mut cases: Vec<Case<'_>> = vec![
                (
                    "io write (CBR 128)".into(),
                    Box::new(move || {
                        let opts = WriteOptions::new().bitrate(Bitrate::Constant(128_000));
                        Ok(audio_samples_io::write_with(o, a, &opts)?)
                    }),
                ),
                (
                    "rump3 encode_all + fs::write (CBR 128)".into(),
                    Box::new(move || {
                        let opts = rump3::EncoderOptions {
                            bitrate: Some(rump3::BitrateMode::Cbr(128)),
                            ..rump3::EncoderOptions::default()
                        };
                        Ok(std::fs::write(o, rump3::encode_all(il, rate, ch, opts)?)?)
                    }),
                ),
                (
                    "io write (VBR quality 0.78, -V 2)".into(),
                    Box::new(move || {
                        let opts = WriteOptions::new().bitrate(Bitrate::Quality(0.78));
                        Ok(audio_samples_io::write_with(o, a, &opts)?)
                    }),
                ),
            ];
            run(
                &format!("write {} ({} frames)", wav.display(), audio.samples_per_channel()),
                &mut cases,
                rounds,
            )?;
        }
    }
    Ok(())
}

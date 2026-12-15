//! AAC reading and writing through this crate against `ruaac` called directly, interleaved.
//!
//! Each round times every case once, so a busy machine slows all cases alike; the table gives the
//! median, fastest and slowest round. The `ruaac` rows are the floor the wrapper is measured
//! against: every access unit decoded into one scratch buffer with nothing kept, and every block of
//! input encoded with the access units dropped.
//!
//! `ASIO_AAC_BENCH_DIR` names a directory of `.m4a` files to read; without it, 5 s and 60 s stereo
//! files are written into `target/bench_assets`. `ASIO_BENCH_ROUNDS` sets the number of rounds
//! (default 7).

use std::hint::black_box;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Instant;

use audio_samples::AudioSamples;
use audio_samples_io::{AudioReader, Bitrate, Format, WriteOptions};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;
type Case<'a> = (&'static str, Box<dyn FnMut() -> BenchResult<()> + 'a>);

const ASSET_DIR: &str = "target/bench_assets";

/// A stereo test signal at 44.1 kHz: tones and a little noise.
fn signal(frames: usize) -> BenchResult<AudioSamples<'static, f32>> {
    let mut seed = 1u32;
    let mut data = Vec::with_capacity(2 * frames);
    for c in 0..2u8 {
        for n in 0..frames {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let t = n as f32 / 44_100.0;
            let tone = (2.0 * std::f32::consts::PI * (220.0 + 110.0 * f32::from(c)) * t).sin();
            data.push(0.3 * tone + 0.05 * ((seed >> 8) as f32 / 16_777_216.0 - 0.5));
        }
    }
    let data = ndarray::Array2::from_shape_vec((2, frames), data)?;
    Ok(AudioSamples::new_multi_channel(
        data,
        NonZeroU32::new(44_100).ok_or("rate")?,
    )?)
}

fn options() -> WriteOptions {
    WriteOptions::new()
        .format(Format::Mp4)
        .bitrate(Bitrate::Constant(128_000))
}

fn assets() -> BenchResult<Vec<PathBuf>> {
    if let Ok(dir) = std::env::var("ASIO_AAC_BENCH_DIR") {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "m4a"))
            .collect();
        files.sort();
        return Ok(files);
    }
    std::fs::create_dir_all(ASSET_DIR)?;
    let mut out = Vec::new();
    for secs in [5usize, 60] {
        let file = Path::new(ASSET_DIR).join(format!("bench_{secs}s.m4a"));
        if !file.exists() {
            audio_samples_io::write_with(&file, &signal(secs * 44_100)?, &options())?;
        }
        out.push(file);
    }
    Ok(out)
}

/// Runs every case once per round and prints a table. Each timing repeats its case for about 50 ms.
fn run(title: &str, cases: &mut [Case<'_>]) -> BenchResult<()> {
    let rounds = std::env::var("ASIO_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(7);
    let mut reps = Vec::with_capacity(cases.len());
    for (_, f) in cases.iter_mut() {
        let t = Instant::now();
        f()?;
        reps.push(((0.05 / t.elapsed().as_secs_f64().max(1e-7)).ceil() as u32).clamp(1, 100_000));
    }
    let mut times = vec![Vec::with_capacity(rounds); cases.len()];
    for _ in 0..rounds {
        for ((case, &n), out) in cases.iter_mut().zip(&reps).zip(&mut times) {
            let t = Instant::now();
            for _ in 0..n {
                (case.1)()?;
            }
            out.push(t.elapsed().as_secs_f64() * 1e3 / f64::from(n));
        }
    }
    println!("\n{title}");
    println!(
        "{:<36} {:>12} {:>12} {:>12}",
        "case (ms)", "median", "fastest", "slowest"
    );
    for ((name, _), t) in cases.iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        let at = |i: usize| t.get(i).copied().unwrap_or_default();
        println!(
            "{name:<36} {:>12.3} {:>12.3} {:>12.3}",
            at(t.len() / 2),
            at(0),
            at(t.len() - 1)
        );
    }
    Ok(())
}

/// The access units of `file` as ADTS payloads, with their configuration.
fn access_units(file: &Path) -> BenchResult<(ruaac::AudioSpecificConfig, Vec<Vec<u8>>)> {
    // The encoder's own stream, so that the floor decodes what the crate's reader decodes.
    let audio: AudioSamples<'static, f32> = audio_samples_io::read(file)?;
    let mut units = Vec::new();
    let mut encoder = encoder()?;
    encode(&mut encoder, &audio, |unit| units.push(unit.to_vec()))?;
    Ok((encoder.config().clone(), units))
}

fn encoder() -> BenchResult<ruaac::AacEncoder> {
    Ok(ruaac::AacEncoder::new(
        &ruaac::EncoderOptions::new(44_100, 2).bitrate(128_000),
    )?)
}

fn encode(
    encoder: &mut ruaac::AacEncoder,
    audio: &AudioSamples<'_, f32>,
    mut sink: impl FnMut(&[u8]),
) -> BenchResult<()> {
    let samples = audio.as_slice().ok_or("planar audio")?;
    let (left, right) = samples.split_at(samples.len() / 2);
    let mut block = Vec::with_capacity(2048);
    let mut unit = Vec::new();
    for (l, r) in left.chunks(1024).zip(right.chunks(1024)) {
        block.clear();
        block.extend_from_slice(l);
        block.extend_from_slice(r);
        if encoder.encode(&block, &mut unit)? {
            sink(&unit);
        }
    }
    while encoder.finish(&mut unit)? {
        sink(&unit);
    }
    Ok(())
}

fn streamed(file: &Path, chunk: usize) -> BenchResult<()> {
    let mut stream = audio_samples_io::open_stream(file)?;
    let info = stream.info().clone();
    let chunk = NonZeroUsize::new(chunk).ok_or("chunk")?;
    let mut buffer = AudioSamples::<f32>::zeros_multi(info.channels, chunk, info.sample_rate);
    while stream.read_into(&mut buffer, chunk)? > 0 {
        black_box(&buffer);
    }
    Ok(())
}

fn main() -> BenchResult<()> {
    for file in &assets()? {
        let info = audio_samples_io::info(file)?;
        let (config, units) = access_units(file)?;
        let mut cases: Vec<Case<'_>> = vec![
            (
                "io read::<f32>",
                Box::new(|| {
                    black_box(audio_samples_io::read::<_, f32>(file)?);
                    Ok(())
                }),
            ),
            (
                "io read::<i16>",
                Box::new(|| {
                    black_box(audio_samples_io::read::<_, i16>(file)?);
                    Ok(())
                }),
            ),
            ("io stream, 1024 frames", Box::new(|| streamed(file, 1024))),
            ("io stream, 4096 frames", Box::new(|| streamed(file, 4096))),
            (
                "ruaac decode, nothing kept",
                Box::new(|| {
                    let mut decoder = ruaac::AacDecoder::new(&config)?;
                    let mut pcm = vec![0.0f32; decoder.channels() * decoder.frame_length()];
                    for unit in &units {
                        black_box(decoder.decode(unit, &mut pcm)?);
                    }
                    Ok(())
                }),
            ),
            (
                "io info",
                Box::new(|| {
                    black_box(audio_samples_io::info(file)?);
                    Ok(())
                }),
            ),
        ];
        run(&format!("{}: {info}", file.display()), &mut cases)?;
    }
    let audio = signal(60 * 44_100)?;
    let out = Path::new(ASSET_DIR).join("bench_write.m4a");
    std::fs::create_dir_all(ASSET_DIR)?;
    let mut cases: Vec<Case<'_>> = vec![
        (
            "io write",
            Box::new(|| Ok(audio_samples_io::write_with(&out, &audio, &options())?)),
        ),
        (
            "ruaac encode, nothing kept",
            Box::new(|| {
                encode(&mut encoder()?, &audio, |unit| {
                    black_box(unit);
                })
            }),
        ),
    ];
    run("write 60 s of stereo at 128 kb/s", &mut cases)
}

//! Streamed reads of WAV, AIFF and FLAC, and of Ogg Opus with the `opus` feature, from a path
//! and from memory, at several chunk sizes.
//!
//! Each case reads a whole stereo file with `read_frames_into` into one reused `f32` buffer.
//! `cargo bench --bench streamed_read -- --test` runs every case once without timing it.

use std::{
    fs::File,
    hint::black_box,
    io::{BufReader, Cursor},
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    time::Duration,
};

use audio_samples::{AudioSamples, AudioTypeConversion, channels};
use audio_samples_io::{
    aiff::StreamedAiffFile,
    open_streamed, open_streamed_flac,
    traits::{AudioStreamRead, AudioStreamReader},
    wav::StreamedWavFile,
    write,
};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

const CHUNK_FRAMES: &[usize] = &[64, 256, 1024, 4096];
const FRAMES: usize = 480_000;
const SAMPLE_RATE: u32 = 48_000;
const ASSET_DIR: &str = "target/bench_assets";

/// One test file: its path, its bytes, and a label for the benchmark names.
struct Asset {
    label: &'static str,
    path: PathBuf,
    bytes: Vec<u8>,
}

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

fn signal() -> BenchResult<AudioSamples<'static, f32>> {
    let data: Vec<f32> = (0..2 * FRAMES).map(|i| ((i as f32) * 0.000_37).sin() * 0.5).collect();
    let data = ndarray::Array2::from_shape_vec((2, FRAMES), data)?;
    let rate = NonZeroU32::new(SAMPLE_RATE).ok_or("sample rate is 0")?;
    Ok(AudioSamples::new_multi_channel(data, rate)?)
}

fn assets() -> BenchResult<Vec<Asset>> {
    std::fs::create_dir_all(ASSET_DIR)?;
    let audio = signal()?;
    let audio_i16 = audio.to_format::<i16>();
    let mut out = Vec::new();
    let mut cases = vec![
        ("wav_i16", "wav", false),
        ("wav_f32", "wav", true),
        ("aiff_i16", "aiff", false),
        ("flac_i16", "flac", false),
    ];
    if cfg!(feature = "opus") {
        cases.push(("opus_f32", "opus", true));
    }
    for (label, ext, is_float) in cases {
        let path = Path::new(ASSET_DIR).join(format!("streamed_{label}.{ext}"));
        if is_float {
            write(&path, &audio)?;
        } else {
            write(&path, &audio_i16)?;
        }
        let bytes = std::fs::read(&path)?;
        out.push(Asset { label, path, bytes });
    }
    Ok(out)
}

/// Read the whole stream `chunk` frames at a time; returns the frames read.
fn drain<S: AudioStreamRead>(stream: &mut S, chunk: NonZeroUsize) -> BenchResult<usize> {
    let rate = NonZeroU32::new(AudioStreamReader::sample_rate(stream)).ok_or("sample rate is 0")?;
    let mut buffer = AudioSamples::<f32>::zeros_multi(channels!(2), chunk, rate);
    let mut total = 0;
    loop {
        let n = stream.read_frames_into(&mut buffer, chunk)?;
        if n == 0 {
            break;
        }
        black_box(&buffer);
        total += n;
    }
    if total != FRAMES {
        return Err(format!("read {total} frames, expected {FRAMES}").into());
    }
    Ok(total)
}

fn read_path(asset: &Asset, chunk: NonZeroUsize) -> BenchResult<usize> {
    match asset.path.extension().and_then(|e| e.to_str()) {
        Some("wav") => drain(&mut open_streamed(&asset.path)?, chunk),
        Some("flac") => drain(&mut open_streamed_flac(&asset.path)?, chunk),
        #[cfg(feature = "opus")]
        Some("opus") => drain(&mut audio_samples_io::open_streamed_opus(&asset.path)?, chunk),
        _ => {
            let reader = BufReader::new(File::open(&asset.path)?);
            drain(&mut StreamedAiffFile::new_with_path(reader, asset.path.clone())?, chunk)
        },
    }
}

fn read_memory(asset: &Asset, chunk: NonZeroUsize) -> BenchResult<usize> {
    let cursor = Cursor::new(asset.bytes.as_slice());
    match asset.path.extension().and_then(|e| e.to_str()) {
        Some("wav") => drain(&mut StreamedWavFile::new(cursor)?, chunk),
        Some("flac") => drain(&mut audio_samples_io::flac::StreamedFlacFile::new(cursor)?, chunk),
        #[cfg(feature = "opus")]
        Some("opus") => drain(&mut audio_samples_io::StreamedOpusFile::new(cursor)?, chunk),
        _ => drain(&mut StreamedAiffFile::new(cursor)?, chunk),
    }
}

fn bench_streamed_read(c: &mut Criterion) {
    let assets = match assets() {
        Ok(assets) => assets,
        Err(e) => {
            eprintln!("cannot make the test files: {e}; skipping streamed_read");
            return;
        },
    };
    for (source, read) in [
        ("path", read_path as fn(&Asset, NonZeroUsize) -> BenchResult<usize>),
        ("memory", read_memory),
    ] {
        let mut group = c.benchmark_group(format!("streamed_read_{source}"));
        group.sample_size(20);
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        for asset in &assets {
            group.throughput(Throughput::Elements(FRAMES as u64));
            for &chunk in CHUNK_FRAMES {
                let Some(n) = NonZeroUsize::new(chunk) else {
                    continue;
                };
                // Read once first, so a failing case is skipped instead of timed.
                if let Err(e) = read(asset, n) {
                    eprintln!("cannot read {} ({source}, {chunk} frames): {e}; skipping", asset.label);
                    continue;
                }
                group.bench_with_input(BenchmarkId::new(asset.label, chunk), &n, |b, &n| {
                    b.iter(|| black_box(read(asset, n)));
                });
            }
        }
        group.finish();
    }
}

criterion_group!(streamed_benches, bench_streamed_read);
criterion_main!(streamed_benches);

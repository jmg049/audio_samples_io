use std::{any::TypeId, fs, hint::black_box, io::Cursor, num::NonZeroU32, path::PathBuf, sync::Arc, time::Duration};

use audio_samples::{
    AudioSample, AudioSamples, ConvertTo, I24, chirp, cosine_wave, sawtooth_wave, sine_wave, square_wave,
    traits::{ConvertFrom, StandardSample},
};
use audio_samples_io::{
    traits::{AudioFile, AudioFileRead},
    types::OpenOptions,
    wav::wav_file::WavFile,
};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use hound::{Sample, SampleFormat, WavReader, WavSpec};
use ndarray::Array2;
use non_empty_slice::NonEmptyVec;

const SAMPLE_RATES: &[u32] = &[44_100, 96_000];
const CHANNEL_OPTIONS: &[usize] = &[1, 2, 6];
const ASSET_DIR: &str = "target/bench_assets";
const SIGNAL_DURATION_MS: u64 = 250;

#[derive(Clone)]
struct ReadScenario {
    path: PathBuf,
    bytes: u64,
}

fn bench_wav_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("wav_read");
    configure_group(&mut group);

    for &sample_rate in SAMPLE_RATES {
        for &channels in CHANNEL_OPTIONS {
            bench_read_case_with_hound::<i16>(&mut group, sample_rate, channels);
            bench_read_case_audio_only::<I24>(&mut group, sample_rate, channels);
            bench_read_case_with_hound::<i32>(&mut group, sample_rate, channels);
            bench_read_case_with_hound::<f32>(&mut group, sample_rate, channels);
            bench_read_case_audio_only::<f64>(&mut group, sample_rate, channels);
        }
    }

    group.finish();
}

fn bench_wav_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("wav_write");
    configure_group(&mut group);

    for &sample_rate in SAMPLE_RATES {
        for &channels in CHANNEL_OPTIONS {
            bench_write_case_with_hound::<i16>(&mut group, sample_rate, channels);
            bench_write_case_audio_only::<I24>(&mut group, sample_rate, channels);
            bench_write_case_with_hound::<i32>(&mut group, sample_rate, channels);
            bench_write_case_with_hound::<f32>(&mut group, sample_rate, channels);
            bench_write_case_audio_only::<f64>(&mut group, sample_rate, channels);
        }
    }

    group.finish();
}

fn bench_read_case_with_hound<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    sample_rate: u32,
    channels: usize,
) where
    T: StandardSample + Sample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let Ok(scenario) = prepare_read_scenario::<T>(sample_rate, channels) else {
        eprintln!("cannot prepare asset: skipping {sample_rate} Hz, {channels} channels");
        return;
    };
    let label = case_label(sample_rate, channels);

    bench_audio_samples_io_read::<T>(group, &scenario, &label);
    if channels <= 2 {
        bench_hound_read_impl::<T>(group, &scenario, &label);
    }
}

fn bench_read_case_audio_only<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    sample_rate: u32,
    channels: usize,
) where
    T: StandardSample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let Ok(scenario) = prepare_read_scenario::<T>(sample_rate, channels) else {
        eprintln!("cannot prepare asset: skipping {sample_rate} Hz, {channels} channels");
        return;
    };
    let label = case_label(sample_rate, channels);
    bench_audio_samples_io_read::<T>(group, &scenario, &label);
}

fn bench_write_case_with_hound<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    sample_rate: u32,
    channels: usize,
) where
    T: StandardSample + Sample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let Ok(audio) = generate_audio::<T>(sample_rate, channels).map(Arc::new) else {
        eprintln!("cannot generate audio: skipping {sample_rate} Hz, {channels} channels");
        return;
    };
    let payload_bytes = data_payload_bytes(audio.as_ref());
    let label = case_label(sample_rate, channels);

    bench_audio_samples_io_write(group, Arc::clone(&audio), payload_bytes, &label);
    if channels <= 2 {
        let interleaved = Arc::new(audio.to_interleaved_vec());
        bench_hound_write_impl::<T>(group, interleaved, payload_bytes, sample_rate, channels, &label);
    }
}

fn bench_write_case_audio_only<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    sample_rate: u32,
    channels: usize,
) where
    T: StandardSample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let Ok(audio) = generate_audio::<T>(sample_rate, channels).map(Arc::new) else {
        eprintln!("cannot generate audio: skipping {sample_rate} Hz, {channels} channels");
        return;
    };
    let payload_bytes = data_payload_bytes(audio.as_ref());
    let label = case_label(sample_rate, channels);
    bench_audio_samples_io_write(group, audio, payload_bytes, &label);
}

fn configure_group(group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>) {
    group.sample_size(30);
    group.warm_up_time(Duration::from_secs(3));
    group.measurement_time(Duration::from_secs(8));
}

fn prepare_read_scenario<T>(sample_rate: u32, channels: usize) -> Result<ReadScenario, Box<dyn std::error::Error>>
where
    T: StandardSample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let audio = generate_audio::<T>(sample_rate, channels)?;
    let path = asset_path::<T>(sample_rate, channels)?;
    audio_samples_io::write(&path, &audio)?;
    let bytes = fs::metadata(&path)?.len();
    Ok(ReadScenario { path, bytes })
}

fn bench_audio_samples_io_read<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    scenario: &ReadScenario,
    case_label: &str,
) where
    T: StandardSample + 'static,
{
    let bench_id = BenchmarkId::new(format!("audio-{}", T::LABEL), case_label.to_string());
    let path = scenario.path.clone();
    // Read once first, so a failing case is skipped instead of timed.
    if let Err(e) = WavFile::open_with_options(&path, OpenOptions::default()).and_then(|f| f.read::<T>().map(drop)) {
        eprintln!("cannot read {}: {e}; skipping {case_label}", path.display());
        return;
    }

    group.throughput(Throughput::Bytes(scenario.bytes));
    group.bench_function(bench_id, move |b| {
        b.iter_batched(
            || WavFile::open_with_options(&path, OpenOptions::default()),
            |wav_file| {
                if let Ok(file) = wav_file {
                    let _ = black_box(file.read::<T>());
                }
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_hound_read_impl<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    scenario: &ReadScenario,
    case_label: &str,
) where
    T: AudioSample + Sample,
{
    let bench_id = BenchmarkId::new(format!("hound-{}", T::LABEL), case_label.to_string());
    let path = scenario.path.clone();
    let read_all = |reader: hound::Result<WavReader<_>>| -> hound::Result<Vec<T>> { reader?.samples::<T>().collect() };
    // Read once first, so a failing case is skipped instead of timed.
    if let Err(e) = read_all(WavReader::open(&path)) {
        eprintln!("hound cannot read {}: {e}; skipping {case_label}", path.display());
        return;
    }

    group.throughput(Throughput::Bytes(scenario.bytes));
    group.bench_function(bench_id, move |b| {
        b.iter_batched(
            || WavReader::open(&path),
            |reader| black_box(read_all(reader)),
            BatchSize::SmallInput,
        );
    });
}

fn bench_audio_samples_io_write<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    audio: Arc<AudioSamples<'static, T>>,
    payload_bytes: u64,
    case_label: &str,
) where
    T: StandardSample + 'static,
{
    let bench_id = BenchmarkId::new(format!("audio-{}", T::LABEL), case_label.to_string());
    let capacity = buffer_capacity(payload_bytes);

    group.throughput(Throughput::Bytes(payload_bytes));
    group.bench_function(bench_id, move |b| {
        let samples = Arc::clone(&audio);
        b.iter_batched(
            || Cursor::new(Vec::with_capacity(capacity)),
            move |writer| {
                black_box(audio_samples_io::write_with(
                    writer,
                    samples.as_ref(),
                    audio_samples_io::types::FileType::WAV,
                ))
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_hound_write_impl<T>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    samples: Arc<NonEmptyVec<T>>,
    payload_bytes: u64,
    sample_rate: u32,
    channels: usize,
    case_label: &str,
) where
    T: StandardSample + Sample + 'static,
{
    let bench_id = BenchmarkId::new(format!("hound-{}", T::LABEL), case_label.to_string());
    let capacity = buffer_capacity(payload_bytes);
    let spec = WavSpec {
        channels: channels as u16,
        sample_rate,
        bits_per_sample: T::BITS as u16,
        sample_format: sample_format_for::<T>(),
    };

    group.throughput(Throughput::Bytes(payload_bytes));
    group.bench_function(bench_id, move |b| {
        let signal = Arc::clone(&samples);
        b.iter_batched(
            || Cursor::new(Vec::with_capacity(capacity)),
            move |writer| {
                let write_all = || -> hound::Result<()> {
                    let mut wav_writer = hound::WavWriter::new(writer, spec)?;
                    for sample in signal.iter() {
                        wav_writer.write_sample(*sample)?;
                    }
                    wav_writer.finalize()
                };
                black_box(write_all())
            },
            BatchSize::SmallInput,
        );
    });
}

fn sample_format_for<T: 'static>() -> SampleFormat {
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        SampleFormat::Float
    } else {
        SampleFormat::Int
    }
}

fn generate_audio<T>(sample_rate: u32, channels: usize) -> Result<AudioSamples<'static, T>, Box<dyn std::error::Error>>
where
    T: StandardSample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let duration = Duration::from_millis(SIGNAL_DURATION_MS);
    let mut planar = Vec::new();
    let mut frames_per_channel = None;

    for channel_idx in 0..channels {
        let mono = channel_signal::<T>(channel_idx, duration, sample_rate)?;
        let arr = mono.into_array1().ok_or("generated tone should be mono")?;
        let len = arr.len();
        if let Some(expected) = frames_per_channel {
            if len != expected {
                return Err(format!("generator length mismatch: {len} frames, expected {expected}").into());
            }
        } else {
            frames_per_channel = Some(len);
            planar.reserve(len * channels);
        }
        planar.extend(arr);
    }

    let frames = frames_per_channel.ok_or("at least one channel")?;
    let data = Array2::from_shape_vec((channels, frames), planar)?;
    Ok(AudioSamples::new_multi_channel(
        data,
        NonZeroU32::new(sample_rate).ok_or("sample rate must be non-zero")?,
    )?)
}

fn channel_signal<T>(
    channel_idx: usize,
    duration: Duration,
    sample_rate: u32,
) -> Result<AudioSamples<'static, T>, Box<dyn std::error::Error>>
where
    T: StandardSample + 'static,
    f64: ConvertTo<T> + ConvertFrom<T>,
{
    let base_freq = 110.0 + 55.0 * channel_idx as f64;
    let amplitude = 0.35 + 0.1 * (channel_idx % 4) as f64;
    let sample_rate = NonZeroU32::new(sample_rate).ok_or("sample rate must be non-zero")?;

    let signal = match channel_idx % 5 {
        0 => sine_wave::<T>(base_freq, duration, sample_rate, amplitude)?,
        1 => cosine_wave::<T>(base_freq * 1.5, duration, sample_rate, amplitude * 0.9)?,
        2 => square_wave::<T>(base_freq * 0.75, duration, sample_rate, amplitude * 0.8)?,
        3 => sawtooth_wave::<T>(base_freq * 1.2, duration, sample_rate, amplitude * 0.7)?,
        _ => chirp::<T>(base_freq, base_freq * 3.0, duration, sample_rate, amplitude * 0.85)?,
    };
    Ok(signal)
}

fn asset_path<T: AudioSample>(sample_rate: u32, channels: usize) -> std::io::Result<PathBuf> {
    let mut dir = assets_dir()?;
    dir.push(format!("{}_{}hz_{}ch.wav", T::LABEL, sample_rate, channels));
    Ok(dir)
}

fn assets_dir() -> std::io::Result<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(ASSET_DIR);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn case_label(sample_rate: u32, channels: usize) -> String {
    format!("{sample_rate}hz_{channels}ch")
}

fn data_payload_bytes<T>(audio: &AudioSamples<T>) -> u64
where
    T: StandardSample,
{
    let frames = audio.samples_per_channel().get() as u64;
    let channels = audio.num_channels().get() as u64;
    frames * channels * bytes_per_sample::<T>()
}

fn bytes_per_sample<T>() -> u64
where
    T: StandardSample,
{
    T::BYTES as u64
}

fn buffer_capacity(payload: u64) -> usize {
    payload as usize + 1024
}

criterion_group!(
    name = wav_benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(8))
        .configure_from_args();
    targets =  bench_wav_read, bench_wav_write
);
criterion_main!(wav_benches);

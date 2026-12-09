//! Integration tests for the streaming FLAC writer (`create_stream` /
//! `StreamedFlacWriter`).
//!
//! These mirror the structure of `tests/wav_write.rs`: round-trip through the public API
//! and check stream structure (sample rate, channels, sample count). Exact sample values
//! are checked in `tests/flac_encode_lossless.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;
use std::time::Duration;

use std::num::NonZeroU32;

use audio_samples::{AudioSamples, channels, nzu, sample_rate, sine_wave};
use audio_samples_io::flac::StreamedFlacWriter;
use audio_samples_io::traits::AudioWriter;
use audio_samples_io::{create_stream, info, read};

/// A streamed writer to `path` with `channels` channels at `rate` Hz, storing `T`.
fn create<T: audio_samples::traits::StandardSample + 'static>(
    path: &std::path::Path,
    channels: u32,
    rate: u32,
) -> audio_samples_io::StreamedAudioWriter<std::io::BufWriter<std::fs::File>> {
    let channels = NonZeroU32::new(channels).expect("channels");
    let rate = NonZeroU32::new(rate).expect("rate");
    create_stream::<_, T>(path, channels, rate).expect("create streaming FLAC writer")
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(name)
}

/// A single chunk written and finalized round-trips with the right structure.
#[test]
fn stream_write_single_chunk_roundtrips() {
    let sr = sample_rate!(44100);
    let audio = sine_wave::<i16>(440.0, Duration::from_secs_f64(0.1), sr, 0.5).expect("generate signal");
    let expected = audio.samples_per_channel().get();

    let path = tmp("aio_flac_stream_single.flac");
    {
        let mut writer = create::<i16>(&path, 1, 44100);
        writer.write(&audio).expect("write");
        assert_eq!(writer.frames_written(), expected as u64);
        writer.finish().expect("finish");
    }

    let back = read::<_, i16>(&path).expect("read back streamed FLAC");
    assert_eq!(back.sample_rate(), sr);
    assert_eq!(back.num_channels().get(), 1);
    assert_eq!(back.samples_per_channel().get(), expected);

    std::fs::remove_file(&path).ok();
}

/// Many chunks spanning multiple full blocks plus a trailing partial block accumulate
/// correctly across `write` calls.
#[test]
fn stream_write_multi_chunk_accumulates() {
    let sr = sample_rate!(44100);
    // Default level uses a 1152-sample block, so these chunks exercise several full
    // blocks (4000) and a final partial block (4000 + 4000 + 2000 = 10000 samples).
    let chunk_a = sine_wave::<i16>(330.0, Duration::from_secs_f64(4000.0 / 44100.0), sr, 0.4).expect("generate signal");
    let chunk_b = sine_wave::<i16>(440.0, Duration::from_secs_f64(4000.0 / 44100.0), sr, 0.4).expect("generate signal");
    let chunk_c = sine_wave::<i16>(550.0, Duration::from_secs_f64(2000.0 / 44100.0), sr, 0.4).expect("generate signal");
    let expected =
        chunk_a.samples_per_channel().get() + chunk_b.samples_per_channel().get() + chunk_c.samples_per_channel().get();

    let path = tmp("aio_flac_stream_multi.flac");
    {
        let mut writer = create::<i16>(&path, 1, 44100);
        writer.write(&chunk_a).expect("write a");
        writer.write(&chunk_b).expect("write b");
        writer.write(&chunk_c).expect("write c");
        assert_eq!(writer.frames_written(), expected as u64);
        writer.finish().expect("finish");
    }

    let meta = info(&path).expect("info on streamed FLAC");
    assert_eq!(meta.channels.get(), 1);
    assert_eq!(meta.sample_rate.get(), 44100);

    let back = read::<_, i16>(&path).expect("read back");
    assert_eq!(back.samples_per_channel().get(), expected);

    std::fs::remove_file(&path).ok();
}

/// Stereo silence round-trips through the streaming writer.
#[test]
fn stream_write_stereo_roundtrips() {
    let sr = sample_rate!(48000);
    let audio = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(5000), sr);

    let path = tmp("aio_flac_stream_stereo.flac");
    {
        let mut writer = create::<i16>(&path, 2, 48000);
        writer.write(&audio).expect("write stereo");
        writer.finish().expect("finish");
    }

    let meta = info(&path).expect("info");
    assert_eq!(meta.channels.get(), 2);
    assert_eq!(meta.sample_rate.get(), 48000);

    let back = read::<_, i16>(&path).expect("read back stereo");
    assert_eq!(back.num_channels().get(), 2);
    assert_eq!(back.samples_per_channel().get(), 5000);

    std::fs::remove_file(&path).ok();
}

/// The 24-bit path (f32 input) round-trips structurally.
#[test]
fn stream_write_f32_24bit_roundtrips() {
    let sr = sample_rate!(44100);
    let audio = sine_wave::<f32>(440.0, Duration::from_secs_f64(0.05), sr, 0.5).expect("generate signal");
    let expected = audio.samples_per_channel().get();

    let path = tmp("aio_flac_stream_f32.flac");
    {
        let mut writer = create::<f32>(&path, 1, 44100);
        writer.write(&audio).expect("write f32");
        writer.finish().expect("finish");
    }

    let back = read::<_, f32>(&path).expect("read back f32");
    assert_eq!(back.sample_rate(), sr);
    assert_eq!(back.samples_per_channel().get(), expected);

    std::fs::remove_file(&path).ok();
}

/// Streaming to an in-memory `Cursor` produces a file the decoder accepts.
#[test]
fn stream_write_in_memory_cursor() {
    let sr = sample_rate!(22050);
    let audio = sine_wave::<i16>(880.0, Duration::from_secs_f64(0.05), sr, 0.6).expect("generate signal");
    let expected = audio.samples_per_channel().get();

    let mut buffer = Vec::new();
    {
        let cursor = Cursor::new(&mut buffer);
        let mut writer = StreamedFlacWriter::new_i16(cursor, 1, 22050).expect("create cursor writer");
        writer.write(&audio).expect("write");
        writer.finish().expect("finish");
    }

    assert_eq!(&buffer[0..4], b"fLaC", "stream should start with the FLAC marker");

    let path = tmp("aio_flac_stream_cursor.flac");
    std::fs::write(&path, &buffer).expect("write buffer to temp file");
    let back = read::<_, i16>(&path).expect("read back from buffer");
    assert_eq!(back.sample_rate(), sr);
    assert_eq!(back.samples_per_channel().get(), expected);
    std::fs::remove_file(&path).ok();
}

/// A channel-count mismatch between the writer config and the supplied frames errors.
#[test]
fn stream_write_channel_mismatch_errors() {
    let sr = sample_rate!(44100);
    let mono = sine_wave::<i16>(440.0, Duration::from_secs_f64(0.02), sr, 0.5).expect("generate signal");

    let path = tmp("aio_flac_stream_mismatch.flac");
    let mut writer = create::<i16>(&path, 2, 44100);
    let result = writer.write(&mono);
    assert!(
        result.is_err(),
        "writing mono frames to a 2-channel writer should error"
    );
    // Finish so the file is complete, then clean up.
    writer.finish().ok();
    std::fs::remove_file(&path).ok();
}

/// The format-agnostic [`create_stream`] dispatches on the file extension and round-trips
/// for both WAV and FLAC through one code path.
#[test]
fn unified_create_stream_dispatches_by_extension() {
    let sr = sample_rate!(44100);
    let audio = sine_wave::<i16>(440.0, Duration::from_secs_f64(0.05), sr, 0.5).expect("generate signal");
    let expected = audio.samples_per_channel().get();

    for ext in ["wav", "flac"] {
        let path = tmp(&format!("aio_unified_stream.{ext}"));
        {
            let mut writer = create::<i16>(&path, 1, 44100);
            writer.write(&audio).expect("write");
            writer.finish().expect("finish");
        }
        let back = read::<_, i16>(&path).expect("read back");
        assert_eq!(back.sample_rate(), sr, "sample rate for .{ext}");
        assert_eq!(back.samples_per_channel().get(), expected, "sample count for .{ext}");
        std::fs::remove_file(&path).ok();
    }
}

/// [`create_stream_to`](audio_samples_io::create_stream_to) writes either format to an
/// in-memory cursor given an explicit [`Format`](audio_samples_io::Format).
#[test]
fn unified_create_stream_to_explicit_format() {
    use audio_samples_io::{Format, WriteOptions, create_stream_to};

    let sr = sample_rate!(44100);
    let audio = sine_wave::<i16>(440.0, Duration::from_secs_f64(0.03), sr, 0.5).expect("generate signal");
    let expected = audio.samples_per_channel().get();

    for (format, ext, magic) in [
        (Format::Wav, "wav", &b"RIFF"[..]),
        (Format::Flac, "flac", &b"fLaC"[..]),
    ] {
        let mut buf = Vec::new();
        {
            let cursor = Cursor::new(&mut buf);
            let opts = WriteOptions::new().format(format);
            let mut writer =
                create_stream_to::<_, i16>(cursor, channels!(1), sr, &opts).expect("create_stream_to");
            writer.write(&audio).expect("write");
            writer.finish().expect("finish");
        }
        assert_eq!(&buf[0..4], magic, "magic bytes for {format:?}");

        let path = tmp(&format!("aio_unified_with.{ext}"));
        std::fs::write(&path, &buf).expect("write temp");
        let back = read::<_, i16>(&path).expect("read back");
        assert_eq!(back.samples_per_channel().get(), expected, "{format:?}");
        std::fs::remove_file(&path).ok();
    }
}

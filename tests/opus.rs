//! Ogg Opus reading and writing.
#![cfg(feature = "opus")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::{io::Cursor, num::NonZeroU32};

use audio_samples::{AudioSamples, channels, nzu, sample_rate};
use audio_samples_io::{
    AudioFileMetadata, AudioStreamReader, FileType, OpusFile, StreamedAudioReader, StreamedAudioWriter,
    opus::{DEFAULT_BITRATE, OpusReadOptions, StreamedOpusFile, StreamedOpusWriter, write_opus},
    traits::{AudioFile, AudioFileRead, AudioStreamRead, AudioStreamWrite, AudioStreamWriter},
};

/// A tone of `frames` frames at `rate`, the same in every channel but scaled per channel.
fn tone(rate: u32, channels: u32, frames: usize) -> AudioSamples<'static, f32> {
    let rate = NonZeroU32::new(rate).expect("rate");
    let samples: Vec<f32> = (0..frames)
        .map(|n| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * n as f64 / f64::from(rate.get())).sin() as f32)
        .collect();
    if channels == 1 {
        return AudioSamples::new_mono(samples.into(), rate).expect("audio");
    }
    let planar: Vec<f32> = (0..channels)
        .flat_map(|c| samples.iter().map(move |s| s * (1.0 - 0.3 * c as f32)))
        .collect();
    let data = ndarray::Array2::from_shape_vec((channels as usize, frames), planar).expect("shape");
    AudioSamples::new_multi_channel(data, rate).expect("audio")
}

fn encode(audio: &AudioSamples<'_, f32>) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_opus(&mut bytes, audio, DEFAULT_BITRATE).expect("encode");
    bytes
}

fn temp_path(dir: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
    dir.path().join(name)
}

/// Planar samples of `audio` (all of channel 0, then channel 1, ...).
fn planar(audio: &AudioSamples<'_, f32>) -> Vec<f32> {
    audio.as_slice().expect("contiguous").to_vec()
}

/// Signal-to-noise ratio of `decoded` against `reference`, in dB.
fn snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    let signal: f64 = reference.iter().map(|&s| f64::from(s).powi(2)).sum();
    let noise: f64 = reference
        .iter()
        .zip(decoded)
        .map(|(&r, &d)| (f64::from(r) - f64::from(d)).powi(2))
        .sum();
    10.0 * (signal / noise).log10()
}

/// The share of `samples`' energy at `freq` Hz, for samples at `rate`, between 0 and 1.
fn tone_share(samples: &[f32], freq: f64, rate: u32) -> f64 {
    let (mut re, mut im, mut energy) = (0.0f64, 0.0f64, 0.0f64);
    for (n, &s) in samples.iter().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * freq * n as f64 / f64::from(rate);
        re += f64::from(s) * phase.cos();
        im += f64::from(s) * phase.sin();
        energy += f64::from(s).powi(2);
    }
    2.0 * (re * re + im * im) / (samples.len() as f64 * energy)
}

#[test]
fn round_trip_keeps_length_channels_and_signal() {
    for channels in [1u32, 2] {
        for frames in [1usize, 959, 960, 48_000, 48_123] {
            let audio = tone(48_000, channels, frames);
            let bytes = encode(&audio);
            let file = OpusFile::from_bytes(bytes, "mem.opus".into()).expect("parse");
            assert_eq!(
                file.samples_per_channel().expect("frames"),
                frames,
                "{channels} ch, {frames} frames"
            );
            assert_eq!(file.num_channels(), channels as u16);
            let decoded = file.read::<f32>().expect("decode");
            assert_eq!(decoded.samples_per_channel().get(), frames);
            assert_eq!(decoded.num_channels().get(), channels);
            assert_eq!(decoded.sample_rate().get(), 48_000);
            if frames >= 48_000 {
                let snr = snr_db(&planar(&audio), &planar(&decoded));
                assert!(snr > 15.0, "{channels} ch: SNR {snr:.1} dB");
            }
        }
    }
}

#[test]
fn reads_convert_to_the_requested_type() {
    let audio = tone(48_000, 2, 9_600);
    let file = OpusFile::from_bytes(encode(&audio), "mem.opus".into()).expect("parse");
    let as_f32 = file.read::<f32>().expect("f32");
    let as_i16 = file.read::<i16>().expect("i16");
    let as_f64 = file.read::<f64>().expect("f64");
    for ((&f, &i), &d) in planar(&as_f32)
        .iter()
        .zip(as_i16.as_slice().expect("i16"))
        .zip(as_f64.as_slice().expect("f64"))
    {
        let expected: i16 = audio_samples::ConvertTo::convert_to(f);
        assert_eq!(i, expected);
        assert!((d - f64::from(f)).abs() < 1e-6);
    }
}

#[test]
fn files_go_through_the_format_independent_functions() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = temp_path(&dir, "tone.opus");
    let audio = tone(48_000, 2, 24_000);
    audio_samples_io::write(&path, &audio).expect("write");

    assert_eq!(FileType::detect(&path), FileType::Opus);
    let info = audio_samples_io::info(&path).expect("info");
    assert_eq!(info.file_type, FileType::Opus);
    assert_eq!(info.sample_rate.get(), 48_000);
    assert_eq!(info.channels, 2);
    assert_eq!(info.total_samples, 48_000);
    assert_eq!(
        audio_samples_io::peek_native_type(&path).expect("peek"),
        audio_samples_io::ValidatedSampleType::F32
    );

    let read: AudioSamples<'static, f32> = audio_samples_io::read(&path).expect("read");
    assert_eq!(read.samples_per_channel().get(), 24_000);
    let opened = audio_samples_io::open(&path).expect("open");
    assert_eq!(opened.len(), std::fs::metadata(&path).expect("metadata").len());

    // Content decides the format, so an Opus file named .ogg still reads.
    let renamed = temp_path(&dir, "tone.ogg");
    std::fs::copy(&path, &renamed).expect("copy");
    let again: AudioSamples<'static, f32> = audio_samples_io::read(&renamed).expect("read .ogg");
    assert_eq!(planar(&again), planar(&read));

    // write_with to memory gives the same bytes as the file.
    let mut bytes = Vec::new();
    audio_samples_io::write_with(&mut bytes, &audio, FileType::Opus).expect("write_with");
    assert_eq!(bytes, std::fs::read(&path).expect("file bytes"));
}

#[test]
fn streamed_read_equals_whole_read() {
    let audio = tone(48_000, 2, 30_001);
    let bytes = encode(&audio);
    let file = OpusFile::from_bytes(bytes.clone(), "mem.opus".into()).expect("parse");
    let whole = file.read::<f32>().expect("decode");

    let mut stream = audio_samples_io::open_streamed_opus_reader(Cursor::new(bytes)).expect("open");
    assert_eq!(AudioStreamReader::total_frames(&stream), 30_001);
    assert_eq!(AudioStreamReader::sample_rate(&stream), 48_000);
    let mut buffer = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(1000), sample_rate!(48_000));
    let mut left = Vec::new();
    let mut right = Vec::new();
    loop {
        let n = stream.read_frames_into(&mut buffer, nzu!(1000)).expect("read");
        if n == 0 {
            break;
        }
        let block = buffer.as_slice().expect("block");
        left.extend_from_slice(&block[..n]);
        right.extend_from_slice(&block[n..2 * n]);
    }
    assert_eq!(AudioStreamReader::remaining_frames(&stream), 0);
    left.extend(right);
    assert_eq!(left, planar(&whole));
}

#[test]
fn seeks_land_on_the_exact_frame() {
    let audio = tone(48_000, 1, 96_000);
    let bytes = encode(&audio);
    let whole = planar(
        &OpusFile::from_bytes(bytes.clone(), "mem.opus".into())
            .expect("parse")
            .read::<f32>()
            .expect("decode"),
    );
    let mut stream = audio_samples_io::open_streamed_opus_reader(Cursor::new(bytes)).expect("open");
    let mut buffer = AudioSamples::<f32>::zeros_mono(nzu!(2000), sample_rate!(48_000));
    for target in [50_000usize, 10, 0, 95_000, 30_000] {
        stream.seek_to_frame(target).expect("seek");
        assert_eq!(AudioStreamReader::current_frame(&stream), target);
        let n = stream.read_frames_into(&mut buffer, nzu!(2000)).expect("read");
        assert_eq!(n, 2000.min(96_000 - target));
        assert_eq!(AudioStreamReader::current_frame(&stream), target + n);
        // The decoder restarts before the target, so the samples are close but not always equal.
        let got = &buffer.as_slice().expect("block")[..n];
        let snr = snr_db(&whole[target..target + n], got);
        assert!(
            snr > 40.0,
            "seek to {target}: SNR {snr:.1} dB against a read from the start"
        );
    }

    stream.seek_to_frame(96_000).expect("seek to the end");
    assert_eq!(
        stream.read_frames_into(&mut buffer, nzu!(2000)).expect("read at end"),
        0
    );
    assert!(stream.seek_to_frame(96_001).is_err());
    stream.reset().expect("reset");
    assert_eq!(AudioStreamReader::current_frame(&stream), 0);
}

#[test]
fn streamed_writer_matches_whole_file_writer() {
    let audio = tone(48_000, 2, 20_000);
    let expected = encode(&audio);

    // Blocks of uneven size give the same file as one write.
    let mut bytes = Vec::new();
    {
        let mut writer = StreamedOpusWriter::new(&mut bytes, 2, 48_000).expect("writer");
        let mut start = 0;
        for size in [1usize, 959, 3000, 7777].iter().cycle() {
            if start == 20_000 {
                break;
            }
            let end = (start + size).min(20_000);
            let block = audio.slice_samples(start..end).expect("block");
            assert_eq!(writer.write_frames(&block).expect("write"), end - start);
            start = end;
        }
        assert_eq!(writer.frames_written(), 20_000);
        writer.finalize().expect("finalize");
        writer.finalize().expect("finalize twice");
        assert!(writer.is_finalized());
        assert!(writer.write_frames(&audio).is_err(), "write after finalize");
    }
    assert_eq!(bytes, expected);
}

/// A writer that holds what is written until `flush` moves it to `flushed`.
struct HoldUntilFlush {
    held: Vec<u8>,
    flushed: std::rc::Rc<std::cell::RefCell<Vec<u8>>>,
}

impl std::io::Write for HoldUntilFlush {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.held.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flushed.borrow_mut().append(&mut self.held);
        Ok(())
    }
}

/// `flush` reaches the writer, and the finished file is the same as one written without
/// flushes.
#[test]
fn streamed_writer_flush_reaches_the_writer() {
    let audio = tone(48_000, 1, 10_000);
    let flushed = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = HoldUntilFlush {
        held: Vec::new(),
        flushed: flushed.clone(),
    };
    let mut writer = StreamedOpusWriter::new(sink, 1, 48_000).expect("writer");
    writer.write_frames(&audio).expect("write");
    assert!(flushed.borrow().is_empty());
    writer.flush().expect("flush");
    assert!(flushed.borrow().starts_with(b"OggS"), "the headers reached the writer");
    writer.finalize().expect("finalize");
    writer.flush().expect("flush after finalize does nothing");
    drop(writer);
    assert_eq!(*flushed.borrow(), encode(&audio));
}

#[test]
fn format_independent_streaming_handles_opus() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = temp_path(&dir, "streamed.opus");
    let audio = tone(48_000, 1, 12_345);

    let mut writer = audio_samples_io::create_streamed::<_, i16>(&path, 1, 48_000).expect("create");
    assert!(matches!(writer, StreamedAudioWriter::Opus(_)));
    writer.write_frames(&audio).expect("write");
    writer.finalize().expect("finalize");
    drop(writer);
    assert_eq!(std::fs::read(&path).expect("file"), encode(&audio));

    let mut cursor = Cursor::new(Vec::new());
    let mut writer =
        audio_samples_io::create_streamed_with::<_, f32>(&mut cursor, 1, 48_000, FileType::Opus).expect("create_with");
    writer.write_frames(&audio).expect("write");
    writer.finalize().expect("finalize");
    drop(writer);
    assert_eq!(cursor.into_inner(), encode(&audio));

    let mut reader = audio_samples_io::open_streamed_any(&path).expect("open any");
    assert!(matches!(reader, StreamedAudioReader::Opus(_)));
    assert_eq!(reader.file_type(), FileType::Opus);
    assert_eq!(AudioStreamReader::total_frames(&reader), 12_345);
    let mut buffer = AudioSamples::<f32>::zeros_mono(nzu!(12_345), sample_rate!(48_000));
    assert_eq!(
        reader.read_frames_into(&mut buffer, nzu!(12_345)).expect("read"),
        12_345
    );
    let dyn_reader = audio_samples_io::open_streamed_dyn(&path).expect("open dyn");
    assert_eq!(dyn_reader.total_frames(), 12_345);
}

/// The rates the encoder codes at without resampling.
const RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// A file reads back at the rate it was written at, with exactly the frames written.
#[test]
fn round_trips_at_every_input_rate() {
    for rate in RATES {
        for channels in [1u32, 2] {
            // 20 ms frames at this rate hold rate / 50 samples.
            let frame = (rate / 50) as usize;
            for frames in [1, rate as usize / 10, frame * 7 + 3, rate as usize] {
                let audio = tone(rate, channels, frames);
                let file = OpusFile::from_bytes(encode(&audio), "mem.opus".into()).expect("parse");
                let case = format!("{rate} Hz, {channels} ch, {frames} frames");

                assert_eq!(file.opus_info().input_sample_rate, rate, "{case}");
                assert_eq!(file.sample_rate(), rate, "{case}");
                assert_eq!(file.samples_per_channel().expect("frames"), frames, "{case}");
                let info = file.base_info().expect("info");
                assert_eq!(info.sample_rate.get(), rate, "{case}");
                assert_eq!(info.total_samples, frames * channels as usize, "{case}");
                let seconds = frames as f64 / f64::from(rate);
                assert!((info.duration.as_secs_f64() - seconds).abs() < 1e-9, "{case}");

                let decoded = file.read::<f32>().expect("decode");
                assert_eq!(decoded.sample_rate().get(), rate, "{case}");
                assert_eq!(decoded.num_channels().get(), channels, "{case}");
                assert_eq!(decoded.samples_per_channel().get(), frames, "{case}");
            }
        }
    }
}

#[test]
fn low_rate_tone_survives_the_round_trip() {
    for rate in RATES {
        let audio = tone(rate, 1, rate as usize);
        let file = OpusFile::from_bytes(encode(&audio), "mem.opus".into()).expect("parse");
        let decoded = file.read::<f32>().expect("decode");
        let samples = planar(&decoded);
        // Skip the encoder's start-up (100 ms); a 440 Hz tone lies below every rate's bandwidth.
        let skip = rate as usize / 10;
        let share = tone_share(&samples[skip..samples.len() - skip], 440.0, rate);
        assert!(share > 0.9, "{rate} Hz: 440 Hz holds {share} of the energy");
    }
}

#[test]
fn streamed_writer_matches_whole_file_writer_at_every_rate() {
    for rate in RATES {
        for channels in [1u32, 2] {
            let total = rate as usize * 2 / 5 + 17;
            let audio = tone(rate, channels, total);
            let expected = encode(&audio);

            let mut bytes = Vec::new();
            let mut writer = StreamedOpusWriter::new(&mut bytes, channels as u16, rate).expect("writer");
            assert_eq!(AudioStreamWriter::sample_rate(&writer), rate);
            let mut start = 0;
            for size in [1usize, 319, 1000, 777].iter().cycle() {
                if start == total {
                    break;
                }
                let end = (start + size).min(total);
                let block = audio.slice_samples(start..end).expect("block");
                writer.write_frames(&block).expect("write");
                start = end;
            }
            writer.finalize().expect("finalize");
            drop(writer);
            assert_eq!(bytes, expected, "{rate} Hz, {channels} ch");
        }
    }
}

#[test]
fn create_streamed_writes_every_input_rate() {
    let dir = tempfile::tempdir().expect("temp dir");
    for rate in RATES {
        let audio = tone(rate, 2, rate as usize / 2);
        let path = temp_path(&dir, &format!("tone{rate}.opus"));
        let mut writer = audio_samples_io::create_streamed::<_, f32>(&path, 2, rate).expect("create");
        assert_eq!(AudioStreamWriter::sample_rate(&writer), rate);
        writer.write_frames(&audio).expect("write");
        writer.finalize().expect("finalize");
        drop(writer);
        assert_eq!(std::fs::read(&path).expect("file"), encode(&audio), "{rate} Hz");
        let info = audio_samples_io::info(&path).expect("info");
        assert_eq!(info.sample_rate.get(), rate);
        assert_eq!(info.total_samples, rate as usize / 2 * 2);
        let read: AudioSamples<'static, f32> = audio_samples_io::read(&path).expect("read");
        assert_eq!(read.sample_rate().get(), rate);
        assert_eq!(read.samples_per_channel().get(), rate as usize / 2);

        let mut direct = Vec::new();
        audio_samples_io::write_with(&mut direct, &audio, FileType::Opus).expect("write_with");
        assert_eq!(direct, encode(&audio));
    }
    let path = temp_path(&dir, "bad.opus");
    assert!(audio_samples_io::create_streamed::<_, f32>(&path, 2, 44_100).is_err());
}

/// ffmpeg decodes each file to the written duration, at 48 kHz.
#[test]
fn ffmpeg_decodes_every_rate_to_the_written_duration() {
    if std::process::Command::new("ffprobe").arg("-version").output().is_err() {
        eprintln!("ffprobe not installed; skipping");
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    for rate in RATES {
        let path = temp_path(&dir, &format!("tone{rate}.opus"));
        audio_samples_io::write(&path, &tone(rate, 2, rate as usize * 3 / 2)).expect("write");
        let out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
            ])
            .arg(&path)
            .output()
            .expect("ffprobe");
        let text = String::from_utf8_lossy(&out.stdout);
        let seconds: f64 = text
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("ffprobe at {rate} Hz: {text}"));
        assert!((seconds - 1.5).abs() < 0.01, "{rate} Hz: ffprobe says {seconds} s");

        let decoded = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "f32le", "-"])
            .output()
            .expect("ffmpeg");
        assert!(
            decoded.status.success(),
            "{rate} Hz: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        // 48 kHz, two channels, four bytes a sample.
        let frames = decoded.stdout.len() / 8;
        assert!(
            frames.abs_diff(72_000) <= 480,
            "{rate} Hz: ffmpeg decoded {frames} frames"
        );
    }
}

#[test]
fn writing_other_rates_and_layouts_is_an_error() {
    for rate in [1u32, 11_025, 22_050, 32_000, 44_100, 96_000] {
        let audio = tone(rate, 1, 1_000);
        let err = write_opus(&mut Vec::new(), &audio, DEFAULT_BITRATE).expect_err("unsupported rate");
        let message = err.to_string();
        for named in ["8000", "12000", "16000", "24000", "48000", "resample"] {
            assert!(message.contains(named), "{message}");
        }
        assert!(StreamedOpusWriter::new(Vec::new(), 1, rate).is_err());
    }
    let three = tone(48_000, 3, 1_000);
    assert!(write_opus(&mut Vec::new(), &three, DEFAULT_BITRATE).is_err());
    assert!(StreamedOpusWriter::new(Vec::new(), 3, 48_000).is_err());

    // A block whose rate or channel count differs from the writer's is refused.
    let mut writer = StreamedOpusWriter::new(Vec::new(), 1, 48_000).expect("writer");
    assert!(writer.write_frames(&tone(44_100, 1, 100)).is_err());
    assert!(writer.write_frames(&tone(16_000, 1, 100)).is_err());
    assert!(writer.write_frames(&tone(48_000, 2, 100)).is_err());
    assert_eq!(writer.frames_written(), 0);
}

#[test]
fn reads_refuse_buffers_of_another_rate_or_layout() {
    let bytes = encode(&tone(48_000, 2, 4_800));
    let mut stream = audio_samples_io::open_streamed_opus_reader(Cursor::new(bytes)).expect("open");
    let mut wrong_rate = AudioSamples::<f32>::zeros_multi(channels!(2), nzu!(100), sample_rate!(44_100));
    assert!(stream.read_frames_into(&mut wrong_rate, nzu!(100)).is_err());
    let mut wrong_channels = AudioSamples::<f32>::zeros_mono(nzu!(100), sample_rate!(48_000));
    assert!(stream.read_frames_into(&mut wrong_channels, nzu!(100)).is_err());
    assert_eq!(AudioStreamReader::current_frame(&stream), 0);
}

#[test]
fn damaged_input_is_an_error() {
    assert!(OpusFile::from_bytes(b"OggS not really".to_vec(), "bad.opus".into()).is_err());
    assert!(audio_samples_io::open_streamed_opus_reader(Cursor::new(Vec::<u8>::new())).is_err());
    let mut bytes = encode(&tone(48_000, 1, 48_000));
    let mid = bytes.len() / 2;
    bytes.truncate(mid);
    let read = OpusFile::from_bytes(bytes, "cut.opus".into()).and_then(|f| f.read::<f32>().map(|a| a.into_owned()));
    if let Ok(audio) = read {
        // A file cut between pages is a shorter, valid file.
        assert!(audio.samples_per_channel().get() < 48_000);
    }
}

/// Files made by ffmpeg with libopus: a stereo 440 Hz tone (from 44.1 kHz input, which ffmpeg
/// resampled before encoding) and a mono 1 kHz tone. Their headers record 48 kHz. ffmpeg decodes
/// them to 48 000 and 24 000 frames.
#[test]
fn decodes_files_from_libopus() {
    let stereo = OpusFile::open("resources/libopus_stereo.opus").expect("open stereo");
    assert_eq!(stereo.num_channels(), 2);
    assert_eq!(stereo.samples_per_channel().expect("frames"), 48_000);
    assert_eq!(stereo.opus_info().pre_skip, 312);
    assert!(stereo.opus_info().comments.iter().any(|c| c == "title=ffmpeg tone"));
    let audio = stereo.read::<f32>().expect("decode stereo");
    assert_eq!(audio.sample_rate().get(), 48_000, "the header records 48 kHz");
    let samples = planar(&audio);
    for channel in samples.chunks_exact(48_000) {
        let share = tone_share(&channel[4_800..], 440.0, 48_000);
        assert!(share > 0.95, "440 Hz share {share:.3}");
    }

    let mono = OpusFile::open("resources/libopus_mono_48000.opus").expect("open mono");
    let audio = mono.read::<f32>().expect("decode mono");
    assert_eq!(audio.samples_per_channel().get(), 24_000);
    let share = tone_share(&planar(&audio)[2_400..], 1_000.0, 48_000);
    assert!(share > 0.95, "1 kHz share {share:.3}");
}

/// A libopus file (made by ffmpeg) whose header records 44.1 kHz, as other encoders write for
/// 44.1 kHz input. ffmpeg stores 48 kHz there, so the field was set to 44 100 afterwards and the
/// page checksum fixed. Opus cannot decode at 44.1 kHz, so the file reads at 48 kHz, to the
/// 48 000 frames ffmpeg decodes it to.
#[test]
fn header_rate_opus_cannot_decode_at_reads_at_48_khz() {
    let path = "resources/libopus_stereo_44100_header.opus";
    let file = OpusFile::open(path).expect("open");
    assert_eq!(file.opus_info().input_sample_rate, 44_100);
    assert_eq!(file.sample_rate(), 48_000);
    assert_eq!(file.samples_per_channel().expect("frames"), 48_000);
    let audio = file.read::<f32>().expect("decode");
    assert_eq!(audio.sample_rate().get(), 48_000);
    assert_eq!(audio.samples_per_channel().get(), 48_000);
    for channel in planar(&audio).chunks_exact(48_000) {
        let share = tone_share(&channel[4_800..], 440.0, 48_000);
        assert!(share > 0.95, "440 Hz share {share:.3}");
    }

    let info = audio_samples_io::info(path).expect("info");
    assert_eq!(info.sample_rate.get(), 48_000);
    assert_eq!(info.total_samples, 96_000);
    let stream = audio_samples_io::open_streamed_opus(path).expect("open streamed");
    assert_eq!(AudioStreamReader::sample_rate(&stream), 48_000);
    assert_eq!(AudioStreamReader::total_frames(&stream), 48_000);
}

/// Reads `stream` to the end in blocks of `block` frames and returns planar samples.
fn read_all<R: audio_samples_io::ReadSeek>(stream: &mut StreamedOpusFile<R>, block: usize) -> Vec<f32> {
    let channels = AudioStreamReader::num_channels(stream) as usize;
    let rate = NonZeroU32::new(stream.sample_rate()).expect("rate");
    let block = std::num::NonZeroUsize::new(block).expect("block");
    let mut buffer = if channels == 1 {
        AudioSamples::<f32>::zeros_mono(block, rate)
    } else {
        AudioSamples::<f32>::zeros_multi(NonZeroU32::new(channels as u32).expect("channels"), block, rate)
    };
    let mut per_channel = vec![Vec::new(); channels];
    loop {
        let n = stream.read_frames_into(&mut buffer, block).expect("read");
        if n == 0 {
            break;
        }
        let samples = buffer.as_slice().expect("block");
        for (c, out) in per_channel.iter_mut().enumerate() {
            out.extend_from_slice(&samples[c * n..(c + 1) * n]);
        }
    }
    per_channel.concat()
}

#[test]
fn streamed_read_equals_whole_read_at_every_rate() {
    for rate in RATES {
        for channels in [1u32, 2] {
            let frames = rate as usize * 3 / 5 + 11;
            let bytes = encode(&tone(rate, channels, frames));
            let file = OpusFile::from_bytes(bytes.clone(), "mem.opus".into()).expect("parse");
            let whole = file.read::<f32>().expect("decode");
            let mut stream = audio_samples_io::open_streamed_opus_reader(Cursor::new(bytes)).expect("open");
            let case = format!("{rate} Hz, {channels} ch");
            assert_eq!(AudioStreamReader::sample_rate(&stream), rate, "{case}");
            assert_eq!(AudioStreamReader::total_frames(&stream), frames, "{case}");
            let base = stream.base_info().expect("info");
            assert_eq!(base.sample_rate.get(), rate, "{case}");
            assert_eq!(read_all(&mut stream, 777), planar(&whole), "{case}");
            assert_eq!(AudioStreamReader::current_frame(&stream), frames, "{case}");
        }
    }
}

/// Positions and seeks count frames at the decode rate.
#[test]
fn seeks_count_frames_at_the_decode_rate() {
    let rate = 16_000;
    let total = 32_000usize;
    let bytes = encode(&tone(rate, 1, total));
    let whole = planar(
        &OpusFile::from_bytes(bytes.clone(), "mem.opus".into())
            .expect("parse")
            .read::<f32>()
            .expect("decode"),
    );
    assert_eq!(whole.len(), total);
    let mut stream = audio_samples_io::open_streamed_opus_reader(Cursor::new(bytes)).expect("open");
    let mut buffer = AudioSamples::<f32>::zeros_mono(nzu!(800), sample_rate!(16_000));
    for target in [16_000usize, 5, 0, 31_500, 9_999] {
        stream.seek_to_frame(target).expect("seek");
        assert_eq!(AudioStreamReader::current_frame(&stream), target);
        let n = stream.read_frames_into(&mut buffer, nzu!(800)).expect("read");
        assert_eq!(n, 800.min(total - target));
        assert_eq!(AudioStreamReader::current_frame(&stream), target + n);
        let got = &buffer.as_slice().expect("block")[..n];
        let snr = snr_db(&whole[target..target + n], got);
        assert!(
            snr > 30.0,
            "seek to {target}: SNR {snr:.1} dB against a read from the start"
        );
    }
    stream.seek_to_frame(total).expect("seek to the end");
    assert_eq!(stream.read_frames_into(&mut buffer, nzu!(800)).expect("read at end"), 0);
    assert!(stream.seek_to_frame(total + 1).is_err());

    // A 48 kHz buffer does not fit a 16 kHz stream; the position stays.
    stream.seek_to_frame(100).expect("seek");
    let mut wrong = AudioSamples::<f32>::zeros_mono(nzu!(800), sample_rate!(48_000));
    assert!(stream.read_frames_into(&mut wrong, nzu!(800)).is_err());
    assert_eq!(AudioStreamReader::current_frame(&stream), 100);
}

/// `sample_rate: Some(48_000)` reads at 48 kHz whatever the file was written at, with the
/// written duration in 48 kHz frames.
#[test]
fn the_48_khz_option_reads_every_file_at_48_khz() {
    let options = OpusReadOptions {
        sample_rate: Some(48_000),
    };
    let dir = tempfile::tempdir().expect("temp dir");
    for rate in RATES {
        let frames = rate as usize / 2 + 7;
        let scale = (48_000 / rate) as usize;
        let audio = tone(rate, 2, frames);
        let bytes = encode(&audio);
        let case = format!("{rate} Hz");

        let file = OpusFile::from_bytes_with_options(bytes.clone(), "mem.opus".into(), options).expect("parse");
        assert_eq!(file.opus_info().input_sample_rate, rate, "{case}");
        assert_eq!(file.samples_per_channel().expect("frames"), frames * scale, "{case}");
        let whole = file.read::<f32>().expect("decode");
        assert_eq!(whole.sample_rate().get(), 48_000, "{case}");
        assert_eq!(whole.samples_per_channel().get(), frames * scale, "{case}");

        let mut stream = audio_samples_io::open_streamed_opus_reader_with_options(Cursor::new(bytes.clone()), options)
            .expect("open");
        assert_eq!(AudioStreamReader::sample_rate(&stream), 48_000, "{case}");
        assert_eq!(AudioStreamReader::total_frames(&stream), frames * scale, "{case}");
        assert_eq!(read_all(&mut stream, 1000), planar(&whole), "{case}");

        let path = temp_path(&dir, &format!("tone{rate}.opus"));
        std::fs::write(&path, &bytes).expect("write");
        let opened = OpusFile::open_with_read_options(&path, options).expect("open path");
        assert_eq!(opened.sample_rate(), 48_000, "{case}");
        let streamed = audio_samples_io::open_streamed_opus_with_options(&path, options).expect("open streamed");
        assert_eq!(streamed.sample_rate(), 48_000, "{case}");
        assert_eq!(AudioStreamReader::total_frames(&streamed), frames * scale, "{case}");
    }
}

/// Any Opus rate can be picked, whatever the header says; other rates are an error.
#[test]
fn read_options_pick_any_opus_rate() {
    let audio = tone(48_000, 1, 48_000);
    let bytes = encode(&audio);
    for rate in RATES {
        let options = OpusReadOptions {
            sample_rate: Some(rate),
        };
        let file = OpusFile::from_bytes_with_options(bytes.clone(), "mem.opus".into(), options).expect("parse");
        let decoded = file.read::<f32>().expect("decode");
        assert_eq!(decoded.sample_rate().get(), rate);
        assert_eq!(decoded.samples_per_channel().get(), rate as usize);
        let stream = audio_samples_io::open_streamed_opus_reader_with_options(Cursor::new(bytes.clone()), options)
            .expect("open");
        assert_eq!(AudioStreamReader::total_frames(&stream), rate as usize);
    }
    for rate in [0u32, 11_025, 44_100, 96_000] {
        let options = OpusReadOptions {
            sample_rate: Some(rate),
        };
        let err = OpusFile::from_bytes_with_options(bytes.clone(), "mem.opus".into(), options).expect_err("bad rate");
        assert!(err.to_string().contains("48000"), "{err}");
        assert!(audio_samples_io::open_streamed_opus_reader_with_options(Cursor::new(bytes.clone()), options).is_err());
    }
}

/// `read_into` takes a buffer at the decode rate and refuses a 48 kHz one for a 16 kHz file.
#[test]
fn read_into_uses_the_decode_rate() {
    let file = OpusFile::from_bytes(encode(&tone(16_000, 1, 1_600)), "mem.opus".into()).expect("parse");
    let mut buffer = AudioSamples::<f32>::zeros_mono(nzu!(1_600), sample_rate!(16_000));
    file.read_into(&mut buffer).expect("read into");
    assert_eq!(planar(&buffer), planar(&file.read::<f32>().expect("decode")));
    let mut wrong = AudioSamples::<f32>::zeros_mono(nzu!(4_800), sample_rate!(48_000));
    assert!(file.read_into(&mut wrong).is_err());
}

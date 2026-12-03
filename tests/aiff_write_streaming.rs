//! `StreamedAiffWriter`: block-by-block AIFF writes.

#![cfg(feature = "aiff")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;

use audio_samples::{AudioSamples, AudioTypeConversion, I24, StandardSample, nzu, sample_rate};
use audio_samples_io::aiff::{StreamedAiffWriter, write_aiff};
use audio_samples_io::traits::{AudioStreamWrite, AudioStreamWriter};
use audio_samples_io::{FileType, create_streamed_aiff_writer, read};

fn ramp(channels: usize, frames: usize) -> AudioSamples<'static, f64> {
    let data: Vec<f64> = (0..channels * frames)
        .map(|i| ((i * 7919) % 2001) as f64 / 1000.0 - 1.0)
        .collect();
    if channels == 1 {
        AudioSamples::new_mono(ndarray::Array1::from_vec(data), sample_rate!(48000)).expect("mono")
    } else {
        let data = ndarray::Array2::from_shape_vec((channels, frames), data).expect("shape");
        AudioSamples::new_multi_channel(data, sample_rate!(48000)).expect("multi")
    }
}

/// Streams `audio` as `T` in blocks of `block` frames and checks the bytes equal `write_aiff`'s.
fn streamed_matches_whole_write<T>(channels: usize, frames: usize, block: usize)
where
    T: StandardSample + 'static,
    f64: audio_samples::ConvertTo<T> + audio_samples::ConvertFrom<T>,
{
    let audio = ramp(channels, frames).to_format::<T>();
    let mut whole = Vec::new();
    write_aiff(&mut whole, &audio).expect("whole write");

    let mut streamed = Vec::new();
    let mut writer =
        create_streamed_aiff_writer::<_, T>(Cursor::new(&mut streamed), channels as u16, 48000).expect("create writer");
    let mut start = 0;
    while start < frames {
        let len = block.min(frames - start);
        let part = audio.slice_samples(start..start + len).expect("slice").into_owned();
        assert_eq!(writer.write_frames(&part).expect("write"), len);
        start += len;
    }
    assert_eq!(writer.frames_written(), frames);
    writer.finalize().expect("finalize");
    writer.finalize().expect("finalize twice");
    drop(writer);

    assert!(
        streamed == whole,
        "{} channels {channels} frames {frames} block {block}",
        std::any::type_name::<T>()
    );
}

#[test]
fn every_sample_type_writes_the_same_bytes_as_a_whole_file_write() {
    for (channels, frames, block) in [(1, 1001, 64), (2, 1000, 333), (3, 17, 4096)] {
        streamed_matches_whole_write::<u8>(channels, frames, block);
        streamed_matches_whole_write::<i16>(channels, frames, block);
        streamed_matches_whole_write::<I24>(channels, frames, block);
        streamed_matches_whole_write::<i32>(channels, frames, block);
        streamed_matches_whole_write::<f32>(channels, frames, block);
        streamed_matches_whole_write::<f64>(channels, frames, block);
    }
}

#[test]
fn create_streamed_writes_aiff_from_the_extension() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("out.aiff");
    let audio = ramp(2, 5000).to_format::<i16>();

    let mut writer = audio_samples_io::create_streamed::<_, i16>(&path, 2, 48000).expect("create");
    assert!(matches!(writer, audio_samples_io::StreamedAudioWriter::Aiff(_)));
    writer.write_frames(&audio).expect("write");
    writer.finalize().expect("finalize");
    drop(writer);

    let back = read::<_, i16>(&path).expect("read back");
    assert_eq!(back.to_interleaved_vec(), audio.to_interleaved_vec());
    assert_eq!(FileType::from_path(&path), FileType::AIFF);
}

#[test]
fn bad_input_is_refused() {
    assert!(StreamedAiffWriter::new_i16(Cursor::new(Vec::new()), 0, 48000).is_err());
    assert!(StreamedAiffWriter::new_i16(Cursor::new(Vec::new()), 1, 0).is_err());

    let mut writer = StreamedAiffWriter::new_f32(Cursor::new(Vec::new()), 2, 48000).expect("create");
    let mono = AudioSamples::<f32>::zeros_mono(nzu!(16), sample_rate!(48000));
    assert!(writer.write_frames(&mono).is_err(), "channel count must match");
    writer.finalize().expect("finalize");
    let stereo = AudioSamples::<f32>::zeros_multi(audio_samples::channels!(2), nzu!(16), sample_rate!(48000));
    assert!(writer.write_frames(&stereo).is_err(), "no writes after finalize");
}

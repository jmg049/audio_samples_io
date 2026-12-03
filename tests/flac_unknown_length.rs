//! FLAC files whose STREAMINFO gives a total sample count of 0, which the format allows for a
//! stream whose length was not known when the header was written.

#![cfg(feature = "flac")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;

use audio_samples::{AudioSamples, channels, nzu, sample_rate};
use audio_samples_io::flac::{CompressionLevel, FlacFile, StreamedFlacFile, write_flac};
use audio_samples_io::traits::{AudioFile, AudioFileMetadata, AudioFileRead, AudioStreamReader};

const FRAMES: usize = 10_000;
const RATE: u32 = 44_100;

/// Stereo `i16` audio whose length is not a multiple of the block size.
fn audio() -> AudioSamples<'static, i16> {
    let data = ndarray::Array2::from_shape_fn((2, FRAMES), |(ch, i)| {
        (((i * (ch + 3)) % 2000) as i32 * 16 - 16_000) as i16
    });
    AudioSamples::new_multi_channel(data, sample_rate!(44100)).expect("audio")
}

/// The FLAC bytes of `audio()`, and the same bytes with the STREAMINFO length set to 0.
/// The MD5 signature is left as written: it covers the samples, not the header.
fn fixtures() -> (Vec<u8>, Vec<u8>) {
    let mut bytes = Vec::new();
    write_flac(&mut bytes, &audio(), CompressionLevel::DEFAULT).expect("write FLAC");
    let mut unknown = bytes.clone();
    // Marker (4) and block header (4), then STREAMINFO. Its 36-bit sample count is the low
    // nibble of body byte 13 and body bytes 14 to 17.
    assert_eq!(unknown[4] & 0x7F, 0, "first block is STREAMINFO");
    let body = 8;
    assert_ne!(
        unknown[body + 13] & 0x0F | unknown[body + 14..body + 18].iter().fold(0, |a, b| a | b),
        0
    );
    unknown[body + 13] &= 0xF0;
    unknown[body + 14..body + 18].fill(0);
    assert_eq!(
        bytes[body + 18..body + 34],
        unknown[body + 18..body + 34],
        "MD5 unchanged"
    );
    (bytes, unknown)
}

fn planar(audio: &AudioSamples<'_, i16>) -> Vec<i16> {
    audio.as_slice().expect("contiguous").to_vec()
}

#[test]
fn streamed_reader_reads_to_the_end_of_the_frames() {
    let (_, unknown) = fixtures();
    let mut s = StreamedFlacFile::new(Cursor::new(unknown)).expect("open");
    assert_eq!(s.total_frames(), usize::MAX, "unknown length before the end is reached");

    let mut buffer = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(4096), sample_rate!(44100));
    let mut got: Vec<Vec<i16>> = vec![Vec::new(), Vec::new()];
    loop {
        let n = s.read_frames_into(&mut buffer, nzu!(4096)).expect("read");
        if n == 0 {
            break;
        }
        let slice = buffer.as_slice().expect("contiguous");
        let per = slice.len() / 2;
        for (ch, out) in got.iter_mut().enumerate() {
            out.extend_from_slice(&slice[ch * per..ch * per + n]);
        }
    }
    let expected = planar(&audio());
    assert_eq!(got.concat(), expected);
    assert_eq!(s.total_frames(), FRAMES, "length known once the end is reached");
    assert_eq!(s.remaining_frames(), 0);
}

#[test]
fn streamed_reader_seeks_by_scanning() {
    let (_, unknown) = fixtures();
    let mut s = StreamedFlacFile::new(Cursor::new(unknown)).expect("open");
    s.seek_to_frame(7_000).expect("seek inside the stream");
    let mut buffer = AudioSamples::<i16>::zeros_multi(channels!(2), nzu!(100), sample_rate!(44100));
    assert_eq!(s.read_frames_into(&mut buffer, nzu!(100)).expect("read"), 100);
    let expected = planar(&audio());
    let slice = buffer.as_slice().expect("contiguous");
    assert_eq!(slice[..100], expected[7_000..7_100]);
    assert_eq!(slice[100..], expected[FRAMES + 7_000..FRAMES + 7_100]);

    s.seek_to_frame(0).expect("seek back");
    assert_eq!(s.current_frame(), 0);

    let err = s.seek_to_frame(FRAMES + 1).expect_err("seek past the end");
    assert!(err.to_string().contains("beyond"), "{err}");
    assert_eq!(s.current_frame(), FRAMES);
    assert_eq!(s.total_frames(), FRAMES);
    s.seek_to_frame(FRAMES).expect("seek to the end");
}

#[test]
fn streamed_reader_info_reports_unknown_length() {
    let (_, unknown) = fixtures();
    let s = StreamedFlacFile::new(Cursor::new(unknown)).expect("open");
    let info = s.base_info().expect("info");
    assert_eq!(info.total_samples, usize::MAX);
    assert_eq!(s.total_samples(), usize::MAX);
}

#[test]
fn whole_file_reader_and_info_find_the_length() {
    let (known, unknown) = fixtures();
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).expect("temp dir");
    let path = dir.path().join("unknown_length.flac");
    std::fs::write(&path, &unknown).expect("write fixture");
    let known_path = dir.path().join("known_length.flac");
    std::fs::write(&known_path, &known).expect("write fixture");

    let expected_info = audio_samples_io::info(&known_path).expect("info");
    let info = audio_samples_io::info(&path).expect("info");
    assert_eq!(info.total_samples, 2 * FRAMES);
    assert_eq!(info.duration, expected_info.duration);

    let file = FlacFile::open(&path).expect("open");
    assert_eq!(file.samples_per_channel().expect("frames"), FRAMES);
    let read = file.read::<i16>().expect("read");
    assert_eq!(planar(&read), planar(&audio()));

    let read = audio_samples_io::read::<_, i16>(&path).expect("read");
    assert_eq!(planar(&read), planar(&audio()));
    assert_eq!(read.sample_rate().get(), RATE);
}

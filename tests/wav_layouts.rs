//! Every layout of every sample type writes the same interleaved little-endian bytes.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;

use audio_samples::{AudioData, AudioSamples, I24, sample_rate, traits::StandardSample};
use audio_samples_io::{Format, WriteOptions, create_stream_to, traits::AudioWriter, write_to};
use ndarray::{Array1, Array2, ShapeBuilder, s};

/// A value for channel `c`, frame `f` that differs across channels, frames and bytes.
fn value(c: usize, f: usize) -> i64 {
    let x = (f as i64 * 2654435761 + c as i64 * 40503) & 0xFF_FFFF;
    x - 0x80_0000
}

fn expected_data<T: StandardSample>(audio: &Array2<T>) -> Vec<u8> {
    let (channels, frames) = audio.dim();
    let mut out = Vec::new();
    for f in 0..frames {
        for c in 0..channels {
            out.extend_from_slice(audio[[c, f]].to_le_bytes().as_ref());
        }
    }
    out
}

fn data_chunk(file: &[u8]) -> &[u8] {
    let mut pos = 12;
    loop {
        let size = u32::from_le_bytes(file[pos + 4..pos + 8].try_into().expect("chunk size")) as usize;
        if &file[pos..pos + 4] == b"data" {
            return &file[pos + 8..pos + 8 + size];
        }
        pos += 8 + size + (size & 1);
    }
}

fn check_layouts<T: StandardSample + 'static>(make: impl Fn(i64) -> T) {
    // 20_011 frames: more than one 8 KiB tile, and an odd count for the pad byte.
    for channels in [1usize, 2, 3, 6] {
        let frames = 20_011usize;
        let sr = sample_rate!(44100);
        let c_order = Array2::from_shape_fn((channels, frames), |(c, f)| make(value(c, f)));
        let f_order = Array2::from_shape_fn((channels, frames).f(), |(c, f)| make(value(c, f)));
        let doubled = Array2::from_shape_fn((channels, frames * 2), |(c, f)| make(value(c, f / 2)));
        let expected = expected_data(&c_order);

        let bulk = |audio: AudioSamples<'_, T>, what: &str| {
            let mut out = Vec::new();
            write_to(
                Cursor::new(&mut out),
                &audio,
                &audio_samples_io::WriteOptions::new().format(audio_samples_io::Format::Wav),
            )
            .expect("write");
            assert!(
                data_chunk(&out) == expected.as_slice(),
                "bulk {what}, {channels} channels"
            );

            let mut out = Vec::new();
            let channels = std::num::NonZeroU32::new(channels as u32).expect("channels");
            let opts = WriteOptions::new().format(Format::Wav);
            let mut w = create_stream_to::<_, T>(Cursor::new(&mut out), channels, sr, &opts).expect("create");
            w.write(&audio).expect("write");
            w.finish().expect("finish");
            assert!(
                data_chunk(&out) == expected.as_slice(),
                "streamed {what}, {channels} channels"
            );
        };

        if channels == 1 {
            bulk(
                AudioSamples::new_mono(Array1::from_iter(c_order.iter().copied()), sr).expect("valid audio"),
                "mono",
            );
            let strided = Array1::from_iter(doubled.iter().copied());
            let view = strided.slice(s![..;2]).to_owned();
            bulk(AudioSamples::new_mono(view, sr).expect("valid audio"), "mono copy");
        } else {
            bulk(
                AudioSamples::new_multi_channel(c_order, sr).expect("valid audio"),
                "C order",
            );
            bulk(
                AudioSamples::new_multi_channel(f_order, sr).expect("valid audio"),
                "F order",
            );
            let strided = doubled.slice(s![.., ..;2]);
            bulk(
                AudioSamples::new(AudioData::from_borrowed_array2(strided).expect("valid audio"), sr),
                "strided",
            );
        }
    }
}

/// However large, the file is plain: samples at byte 44 for up to two channels of 16-bit audio.
#[test]
fn large_payload_stays_at_the_plain_offset() {
    let frames = 1024 * 1024;
    let values = Array2::from_shape_fn((2, frames), |(c, f)| (value(c, f) >> 8) as i16);
    let audio = AudioSamples::new_multi_channel(values.clone(), sample_rate!(44100)).unwrap();
    let mut out = Vec::new();
    write_to(
        Cursor::new(&mut out),
        &audio,
        &audio_samples_io::WriteOptions::new().format(audio_samples_io::Format::Wav),
    )
    .unwrap();
    assert_eq!(&out[36..40], b"data");
    assert!(data_chunk(&out) == expected_data(&values).as_slice());
}

#[test]
fn u8_layouts() {
    check_layouts(|v| (v & 0xFF) as u8);
}

#[test]
fn i16_layouts() {
    check_layouts(|v| (v >> 8) as i16);
}

#[test]
fn i24_layouts() {
    check_layouts(|v| I24::wrapping_from_i32(v as i32));
}

#[test]
fn i32_layouts() {
    check_layouts(|v| (v << 8) as i32);
}

#[test]
fn f32_layouts() {
    check_layouts(|v| v as f32 / 8388608.0);
}

#[test]
fn f64_layouts() {
    check_layouts(|v| v as f64 / 8388608.0);
}

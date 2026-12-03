//! `read_frames_into` writes into the buffer's own memory. A full read, a short last read and
//! another full read all leave the buffer's samples where they were, in every format, and give
//! the same samples as a whole-file read.

#![cfg(any(feature = "wav", feature = "flac", feature = "aiff", feature = "opus"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;

use audio_samples::{AudioSamples, nzu};
use audio_samples_io::traits::{AudioStreamRead, AudioStreamReader};

const RATE: u32 = 48_000;
/// Two full blocks and a short one.
const FRAMES: usize = 2_500;
const BLOCK: NonZeroUsize = nzu!(1024);

/// A tone with `channels` channels, each scaled differently so that a channel mix-up shows.
fn tone(channels: usize) -> AudioSamples<'static, f32> {
    let rate = NonZeroU32::new(RATE).expect("rate");
    let data = ndarray::Array2::from_shape_fn((channels, FRAMES), |(c, n)| {
        (0.5 - 0.2 * c as f64) as f32 * (2.0 * std::f64::consts::PI * 440.0 * n as f64 / f64::from(RATE)).sin() as f32
    });
    if channels == 1 {
        AudioSamples::new_mono(data.row(0).to_owned(), rate).expect("audio")
    } else {
        AudioSamples::new_multi_channel(data, rate).expect("audio")
    }
}

fn data_ptr(buffer: &AudioSamples<'_, f32>) -> *const f32 {
    buffer.as_slice().expect("contiguous").as_ptr()
}

fn check(path: &Path, channels: usize) {
    audio_samples_io::write(path, &tone(channels)).expect("write");
    let whole: AudioSamples<'static, f32> = audio_samples_io::read(path).expect("read");
    let len = whole.samples_per_channel().get();
    let mut stream = audio_samples_io::open_streamed_any(path).expect("open");
    let rate = NonZeroU32::new(AudioStreamReader::sample_rate(&stream)).expect("rate");
    let mut buffer = if channels == 1 {
        AudioSamples::<f32>::zeros_mono(BLOCK, rate)
    } else {
        AudioSamples::<f32>::zeros_multi(NonZeroU32::new(channels as u32).expect("channels"), BLOCK, rate)
    };
    let before = data_ptr(&buffer);
    let name = path.display();

    // Full, full, short: the samples stay in place and match the whole-file read.
    let mut start = 0;
    while start < len {
        let n = stream.read_frames_into(&mut buffer, BLOCK).expect("read");
        assert_eq!(n, BLOCK.get().min(len - start), "{name}");
        assert_eq!(buffer.samples_per_channel().get(), n, "{name}");
        assert_eq!(
            data_ptr(&buffer),
            before,
            "{name}: read at frame {start} moved the samples"
        );
        let whole_block = whole.slice_samples(start..start + n).expect("block");
        assert_eq!(
            buffer.to_interleaved_vec(),
            whole_block.to_interleaved_vec(),
            "{name}: frame {start}"
        );
        start += n;
    }
    assert!(!len.is_multiple_of(BLOCK.get()), "the last read is short");

    // Back to a full read after the short one.
    stream.seek_to_frame(0).expect("seek");
    assert_eq!(stream.read_frames_into(&mut buffer, BLOCK).expect("read"), BLOCK.get());
    assert_eq!(buffer.samples_per_channel(), BLOCK);
    assert_eq!(
        data_ptr(&buffer),
        before,
        "{name}: full read after the short one moved the samples"
    );
}

fn run(extension: &str) {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).expect("temp dir");
    for channels in [1, 2] {
        check(&dir.path().join(format!("tone{channels}.{extension}")), channels);
    }
}

#[cfg(feature = "wav")]
#[test]
fn wav_reads_keep_the_buffer_memory() {
    run("wav");
}

#[cfg(feature = "flac")]
#[test]
fn flac_reads_keep_the_buffer_memory() {
    run("flac");
}

#[cfg(feature = "aiff")]
#[test]
fn aiff_reads_keep_the_buffer_memory() {
    run("aiff");
}

#[cfg(feature = "opus")]
#[test]
fn opus_reads_keep_the_buffer_memory() {
    run("opus");
}

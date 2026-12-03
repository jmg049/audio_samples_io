//! Streamed readers over sources that return fewer bytes than asked, are interrupted, or fail.

#![cfg(any(feature = "wav", feature = "flac", feature = "aiff"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::num::{NonZeroU32, NonZeroUsize};

#[cfg(any(feature = "wav", feature = "aiff"))]
use audio_samples::traits::ConvertFrom;
use audio_samples::{AudioSamples, I24, nzu, sample_rate, traits::StandardSample};

const FRAMES: usize = 5000;

/// Returns at most `most` bytes per read. Every third read is interrupted, and the read numbered
/// `fail_on` (from 1) fails.
struct Short {
    inner: Cursor<Vec<u8>>,
    most: usize,
    reads: usize,
    fail_on: usize,
}

impl Short {
    fn new(bytes: &[u8], most: usize) -> Self {
        Self {
            inner: Cursor::new(bytes.to_vec()),
            most,
            reads: 0,
            fail_on: 0,
        }
    }

    fn failing(bytes: &[u8], most: usize, fail_on: usize) -> Self {
        Self {
            fail_on,
            ..Self::new(bytes, most)
        }
    }
}

impl Read for Short {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reads += 1;
        if self.reads == self.fail_on {
            return Err(io::Error::other("the source failed"));
        }
        if self.reads.is_multiple_of(3) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let n = buf.len().min(self.most);
        self.inner.read(&mut buf[..n])
    }
}

impl Seek for Short {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.inner.seek(to)
    }
}

/// `Short` without `Seek`.
#[cfg(any(feature = "wav", feature = "aiff"))]
struct Forward(Short);

#[cfg(any(feature = "wav", feature = "aiff"))]
impl Read for Forward {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

/// A different value for every channel of every frame, interleaved.
fn values(channels: usize) -> Vec<i16> {
    (0..FRAMES * channels)
        .map(|i| ((i * 7919) % 65_536) as i32 as i16)
        .collect()
}

fn zeros<T: StandardSample>(channels: usize, frames: usize) -> AudioSamples<'static, T> {
    let frames = NonZeroUsize::new(frames).expect("frames");
    if channels == 1 {
        AudioSamples::zeros_mono(frames, sample_rate!(44100))
    } else {
        let channels = NonZeroU32::new(channels as u32).expect("channels");
        AudioSamples::zeros_multi(channels, frames, sample_rate!(44100))
    }
}

fn signal<T: StandardSample>(channels: usize) -> AudioSamples<'static, T> {
    let samples: Vec<T> = values(channels).into_iter().map(T::convert_from).collect();
    let planar = ndarray::Array2::from_shape_fn((channels, FRAMES), |(c, f)| samples[f * channels + c]);
    if channels == 1 {
        AudioSamples::new_mono(planar.row(0).to_owned(), sample_rate!(44100)).expect("mono")
    } else {
        AudioSamples::new_multi_channel(planar, sample_rate!(44100)).expect("multi")
    }
}

fn encode<T>(format: &str, channels: usize) -> Vec<u8>
where
    T: StandardSample + 'static,
{
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join(format!("audio.{format}"));
    audio_samples_io::write(&path, &signal::<T>(channels)).expect("write");
    std::fs::read(path).expect("read back")
}

fn interleaved<T: StandardSample>(buffer: &AudioSamples<'_, T>, frames: usize, channels: usize) -> Vec<T> {
    buffer
        .to_interleaved_vec()
        .into_iter()
        .take(frames * channels)
        .collect()
}

/// Read to the end in chunks; `$stream` is any streamed reader.
macro_rules! read_all {
    ($stream:expr, $t:ty, $channels:expr, $chunk:expr) => {{
        let mut buffer = zeros::<$t>($channels, $chunk);
        let mut out: Vec<$t> = Vec::new();
        loop {
            let before = $stream.current_frame();
            let n = $stream
                .read_frames_into(&mut buffer, NonZeroUsize::new($chunk).expect("chunk"))
                .expect("read");
            assert_eq!($stream.current_frame(), before + n);
            if n == 0 {
                break;
            }
            assert_eq!(n, $chunk.min(FRAMES - before), "chunk at {before} is short");
            out.extend(interleaved(&buffer, n, $channels));
        }
        out
    }};
}

#[cfg(any(feature = "wav", feature = "aiff"))]
const CHUNKS: [usize; 5] = [1, 255, 256, 1024, 20_000];

#[cfg(feature = "wav")]
mod wav {
    use super::*;
    use audio_samples_io::wav::StreamedWavFile;

    fn check<T>(channels: usize)
    where
        T: StandardSample + 'static,
    {
        let bytes = encode::<T>("wav", channels);
        let expected: Vec<T> = values(channels).into_iter().map(T::convert_from).collect();
        for most in [1, 7, 4099] {
            for chunk in CHUNKS {
                let mut s = StreamedWavFile::new(Short::new(&bytes, most)).expect("open");
                assert!(
                    read_all!(s, T, channels, chunk) == expected,
                    "{most} bytes, chunk {chunk}"
                );
                let mut s = StreamedWavFile::new_forward_only(Forward(Short::new(&bytes, most))).expect("open");
                assert!(
                    read_all!(s, T, channels, chunk) == expected,
                    "forward, {most} bytes, chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn every_type_and_layout() {
        for channels in [1, 2] {
            check::<i16>(channels);
            check::<I24>(channels);
            check::<f32>(channels);
        }
    }

    #[test]
    fn file_by_path() {
        for channels in [1, 2] {
            let dir = tempfile::tempdir().expect("dir");
            let path = dir.path().join("audio.wav");
            std::fs::write(&path, encode::<f32>("wav", channels)).expect("write");
            let expected: Vec<f32> = values(channels).into_iter().map(f32::convert_from).collect();
            for chunk in CHUNKS {
                let mut s = audio_samples_io::open_streamed(&path).expect("open");
                assert!(read_all!(s, f32, channels, chunk) == expected, "chunk {chunk}");
            }
        }
    }

    #[test]
    fn iterators() {
        let bytes = encode::<I24>("wav", 2);
        let expected: Vec<I24> = values(2).into_iter().map(I24::convert_from).collect();
        let open = || StreamedWavFile::new(Short::new(&bytes, 1)).expect("open");

        let samples: Vec<I24> = open().samples::<I24>().map(|s| s.expect("sample")).collect();
        assert!(samples == expected);
        let frames: Vec<I24> = open()
            .frames::<I24>()
            .flat_map(|f| interleaved(&f.expect("frame"), 1, 2))
            .collect();
        assert!(frames == expected);
        let mut s = open();
        for (i, window) in s.windows::<I24>(nzu!(500), nzu!(250)).take(19).enumerate() {
            let window = interleaved(&window.expect("window"), 500, 2);
            assert!(window == expected[i * 500..i * 500 + 1000], "window {i}");
        }
    }

    #[test]
    fn interleaved_reads() {
        let bytes = encode::<f32>("wav", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        let as_i16: Vec<i16> = expected.iter().map(|&v| i16::convert_from(v)).collect();
        let mut s = StreamedWavFile::new(Short::new(&bytes, 7)).expect("open");
        let mut out = vec![0f32; FRAMES * 2];
        assert_eq!(s.read_interleaved_into(&mut out).expect("read"), FRAMES);
        assert!(out == expected);
        s.seek_to_frame(0).expect("seek");
        let mut out = vec![0i16; FRAMES * 2];
        assert_eq!(s.read_interleaved_into(&mut out).expect("read"), FRAMES);
        assert!(out == as_i16);
    }

    #[test]
    fn seek_after_a_short_read() {
        let bytes = encode::<f32>("wav", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        let mut s = StreamedWavFile::new(Short::new(&bytes, 7)).expect("open");
        let mut buffer = zeros::<f32>(2, 100);
        for start in [0, 1234, 17, FRAMES - 100] {
            s.seek_to_frame(start).expect("seek");
            assert_eq!(s.read_frames_into(&mut buffer, nzu!(100)).expect("read"), 100);
            assert!(interleaved(&buffer, 100, 2) == expected[start * 2..start * 2 + 200]);
        }
    }

    /// A failed read changes neither the buffer nor the position, and reading goes on from there.
    #[test]
    fn a_failed_read_can_be_repeated() {
        let bytes = encode::<f32>("wav", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        for fail_on in [40, 100, 1000] {
            for forward in [false, true] {
                let source = Short::failing(&bytes, 7, fail_on);
                let mut s = if forward {
                    StreamedWavFile::new_forward_only(source).expect("open")
                } else {
                    StreamedWavFile::new(source).expect("open")
                };
                let mut buffer = zeros::<f32>(2, 1024);
                let mut out: Vec<f32> = Vec::new();
                let mut errors = 0;
                loop {
                    let before = s.current_frame();
                    match s.read_frames_into(&mut buffer, nzu!(1024)) {
                        Ok(0) => break,
                        Ok(n) => out.extend(interleaved(&buffer, n, 2)),
                        Err(_) => {
                            errors += 1;
                            assert_eq!(s.current_frame(), before);
                        },
                    }
                }
                assert_eq!(errors, 1);
                assert!(out == expected);
            }
        }
    }

    /// The frames before a failure are in `out` and counted, and reading goes on after them.
    #[test]
    fn a_failed_interleaved_read_keeps_its_place() {
        fn check<T: StandardSample + 'static>(bytes: &[u8], expected: &[T]) {
            for fail_on in [40, 100, 1000] {
                let mut s = StreamedWavFile::new(Short::failing(bytes, 7, fail_on)).expect("open");
                let mut out = vec![T::default(); FRAMES * 2];
                assert!(s.read_interleaved_into(&mut out).is_err());
                let done = s.current_frame();
                assert!(done > 0 && done < FRAMES);
                assert_eq!(
                    s.read_interleaved_into(&mut out[done * 2..]).expect("read"),
                    FRAMES - done
                );
                assert!(out.as_slice() == expected, "failed on read {fail_on}");
            }
        }
        let bytes = encode::<f32>("wav", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        let as_i16: Vec<i16> = expected.iter().map(|&v| i16::convert_from(v)).collect();
        let as_f64: Vec<f64> = expected.iter().map(|&v| f64::convert_from(v)).collect();
        check::<f32>(&bytes, &expected);
        check::<i16>(&bytes, &as_i16);
        check::<f64>(&bytes, &as_f64);
    }

    #[test]
    fn a_failed_window_can_be_repeated() {
        let bytes = encode::<f32>("wav", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        let mut s = StreamedWavFile::new(Short::failing(&bytes, 7, 2500)).expect("open");
        let mut errors = 0;
        let mut good = 0;
        for window in s.windows::<f32>(nzu!(500), nzu!(250)) {
            match window {
                Ok(w) => {
                    assert!(interleaved(&w, 500, 2) == expected[good * 500..good * 500 + 1000]);
                    good += 1;
                    if good == 19 {
                        break;
                    }
                },
                Err(_) => errors += 1,
            }
        }
        assert_eq!((good, errors), (19, 1));
    }

    /// Data that ends inside a frame gives its whole frames.
    #[test]
    fn data_ending_inside_a_frame() {
        let mut bytes = encode::<f32>("wav", 2);
        bytes.truncate(bytes.len() - 3);
        let mut s = StreamedWavFile::new_forward_only(Forward(Short::new(&bytes, 7))).expect("open");
        let mut buffer = zeros::<f32>(2, FRAMES);
        let all = NonZeroUsize::new(FRAMES).expect("frames");
        assert_eq!(s.read_frames_into(&mut buffer, all).expect("read"), FRAMES - 1);
        assert_eq!(s.read_frames_into(&mut buffer, all).expect("read"), 0);
        assert_eq!(s.current_frame(), FRAMES - 1);

        // A source that shrinks after it is opened.
        let len = bytes.len() as u64 + 3;
        let cut = bytes.len() - (FRAMES * 8 - 3) + 5;
        let mut s = StreamedWavFile::new_with_len(Short::new(&bytes[..cut], 7), "audio.wav".into(), len).expect("open");
        assert!(s.samples::<f32>().next().is_none());
    }
}

#[cfg(feature = "aiff")]
mod aiff {
    use super::*;
    use audio_samples_io::aiff::StreamedAiffFile;

    fn check<T>(channels: usize)
    where
        T: StandardSample + 'static,
    {
        let bytes = encode::<T>("aiff", channels);
        let expected: Vec<T> = values(channels).into_iter().map(T::convert_from).collect();
        for most in [1, 7, 4099] {
            for chunk in CHUNKS {
                let mut s = StreamedAiffFile::new(Short::new(&bytes, most)).expect("open");
                assert!(
                    read_all!(s, T, channels, chunk) == expected,
                    "{most} bytes, chunk {chunk}"
                );
                let mut s = StreamedAiffFile::new_forward_only(Forward(Short::new(&bytes, most))).expect("open");
                assert!(
                    read_all!(s, T, channels, chunk) == expected,
                    "forward, {most} bytes, chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn every_type_and_layout() {
        for channels in [1, 2] {
            check::<i16>(channels);
            check::<I24>(channels);
            check::<f32>(channels);
        }
    }

    #[test]
    fn file_by_path() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("audio.aiff");
        std::fs::write(&path, encode::<I24>("aiff", 2)).expect("write");
        let expected: Vec<I24> = values(2).into_iter().map(I24::convert_from).collect();
        for chunk in CHUNKS {
            let file = io::BufReader::new(std::fs::File::open(&path).expect("open"));
            let mut s = StreamedAiffFile::new(file).expect("open");
            assert!(read_all!(s, I24, 2, chunk) == expected, "chunk {chunk}");
        }
        assert_eq!(
            audio_samples_io::open_streamed_dyn(&path).expect("open").total_frames(),
            FRAMES
        );
    }

    #[test]
    fn a_failed_read_can_be_repeated_or_seeked_away_from() {
        let bytes = encode::<f32>("aiff", 2);
        let expected: Vec<f32> = values(2).into_iter().map(f32::convert_from).collect();
        let mut buffer = zeros::<f32>(2, 1024);

        let mut s = StreamedAiffFile::new(Short::failing(&bytes, 7, 100)).expect("open");
        assert!(s.read_frames_into(&mut buffer, nzu!(1024)).is_err());
        assert_eq!(s.current_frame(), 0);
        assert!(read_all!(s, f32, 2, 1024) == expected);

        let mut s = StreamedAiffFile::new(Short::failing(&bytes, 7, 100)).expect("open");
        assert!(s.read_frames_into(&mut buffer, nzu!(1024)).is_err());
        s.seek_to_frame(2000).expect("seek");
        assert_eq!(s.read_frames_into(&mut buffer, nzu!(1024)).expect("read"), 1024);
        assert!(interleaved(&buffer, 1024, 2) == expected[4000..4000 + 2048]);
    }

    /// The SSND chunk may put unused bytes before its samples.
    #[test]
    fn forward_only_skips_the_ssnd_offset() {
        let plain = encode::<i16>("aiff", 2);
        let at = plain.windows(4).position(|w| w == b"SSND").expect("SSND");
        for gap in [2usize, 6000] {
            let mut bytes = plain.clone();
            let size = u32::from_be_bytes(bytes[at + 4..at + 8].try_into().expect("size")) + gap as u32;
            bytes[at + 4..at + 8].copy_from_slice(&size.to_be_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&(gap as u32).to_be_bytes());
            bytes.splice(at + 16..at + 16, vec![0x55u8; gap]);
            for most in [7, usize::MAX] {
                let mut s = StreamedAiffFile::new_forward_only(Forward(Short::new(&bytes, most))).expect("open");
                assert!(read_all!(s, i16, 2, 256) == values(2), "gap {gap}, {most} bytes");
            }
        }
    }
}

#[cfg(feature = "flac")]
mod flac {
    use super::*;
    use audio_samples_io::flac::StreamedFlacFile;
    use audio_samples_io::traits::AudioStreamReader;

    #[test]
    fn every_type_and_layout() {
        fn check<T: StandardSample + 'static>(channels: usize) {
            let bytes = encode::<T>("flac", channels);
            let expected: Vec<T> = values(channels).into_iter().map(T::convert_from).collect();
            for most in [1, 7, 4099] {
                for chunk in [255, 1024, 20_000] {
                    let mut s = StreamedFlacFile::new(Short::new(&bytes, most)).expect("open");
                    assert!(
                        read_all!(s, T, channels, chunk) == expected,
                        "{most} bytes, chunk {chunk}"
                    );
                }
            }
        }
        for channels in [1, 2] {
            check::<i16>(channels);
            check::<I24>(channels);
        }
    }

    /// Frames decoded before a failure count as read, so the position matches what comes next.
    #[test]
    fn position_after_a_failed_read() {
        let bytes = encode::<i16>("flac", 2);
        let expected = values(2);
        let all = NonZeroUsize::new(FRAMES).expect("frames");
        for planar in [false, true] {
            let source = Short::failing(&bytes, 400, bytes.len() / 400 * 3 / 2 - 5);
            let mut s = StreamedFlacFile::new(source).expect("open");
            let failed = if planar {
                s.read_planar_into(&mut vec![0i16; FRAMES * 2]).is_err()
            } else {
                s.read_frames_into(&mut zeros::<i16>(2, FRAMES), all).is_err()
            };
            assert!(failed);
            let done = s.current_frame();
            assert!(done > 0);
            let mut buffer = zeros::<i16>(2, FRAMES);
            let n = s.read_frames_into(&mut buffer, all).expect("read");
            assert_eq!(n, FRAMES - done);
            assert!(interleaved(&buffer, n, 2) == expected[done * 2..]);
        }
    }

    /// A seek whose search fails leaves the position where it was.
    #[test]
    fn position_after_a_failed_seek() {
        let samples: Vec<i16> = (0..200_000).map(|i| ((i * 7919) % 65_536) as i32 as i16).collect();
        let audio =
            AudioSamples::new_mono(ndarray::Array1::from_vec(samples.clone()), sample_rate!(44100)).expect("mono");
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("audio.flac");
        audio_samples_io::write(&path, &audio).expect("write");
        let bytes = std::fs::read(&path).expect("read back");
        let mut buffer = zeros::<i16>(1, 10_000);
        // The search makes the first reads after this one's.
        let mut counting = Short::new(&bytes, 4099);
        let mut s = StreamedFlacFile::new(&mut counting).expect("open");
        s.read_frames_into(&mut buffer, nzu!(10_000)).expect("read");
        drop(s);
        let next = counting.reads + 1;
        let mut s = StreamedFlacFile::new(Short::failing(&bytes, 4099, next)).expect("open");
        s.read_frames_into(&mut buffer, nzu!(10_000)).expect("read");
        assert!(s.seek_to_frame(150_000).is_err());
        assert_eq!(s.current_frame(), 10_000);
        let mut out: Vec<i16> = Vec::new();
        loop {
            let n = s.read_frames_into(&mut buffer, nzu!(10_000)).expect("read");
            if n == 0 {
                break;
            }
            out.extend(interleaved(&buffer, n, 1));
        }
        assert!(out == samples[10_000..]);
    }
}

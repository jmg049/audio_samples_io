//! Streamed reads of IMA and Microsoft ADPCM WAV data give the same samples as whole-file reads,
//! through every read method, after seeks into the middle of blocks, and with a final block that
//! is cut short.
#![cfg(feature = "wav")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::{Cursor, Read, Seek, SeekFrom};
use std::num::{NonZeroU32, NonZeroUsize};

use audio_samples::AudioSamples;
use audio_samples_io::traits::{AudioFile, AudioFileRead};
use audio_samples_io::wav::StreamedWavFile;
use audio_samples_io::{OpenOptions, WavFile};

/// Bytes from a fixed pseudo-random sequence. Any bytes decode as ADPCM.
fn noise(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

/// The body of an IMA ADPCM `fmt ` chunk.
fn ima_fmt(channels: u16, block_align: u16, samples_per_block: u16) -> Vec<u8> {
    let mut v = vec![0u8; 20];
    v[0..2].copy_from_slice(&0x0011u16.to_le_bytes());
    v[2..4].copy_from_slice(&channels.to_le_bytes());
    v[4..8].copy_from_slice(&8000u32.to_le_bytes());
    v[12..14].copy_from_slice(&block_align.to_le_bytes());
    v[14..16].copy_from_slice(&4u16.to_le_bytes());
    v[16..18].copy_from_slice(&2u16.to_le_bytes());
    v[18..20].copy_from_slice(&samples_per_block.to_le_bytes());
    v
}

/// The body of a Microsoft ADPCM `fmt ` chunk with the seven standard coefficient pairs.
fn ms_fmt(channels: u16, block_align: u16, samples_per_block: u16) -> Vec<u8> {
    let mut v = vec![0u8; 22];
    v[0..2].copy_from_slice(&0x0002u16.to_le_bytes());
    v[2..4].copy_from_slice(&channels.to_le_bytes());
    v[4..8].copy_from_slice(&8000u32.to_le_bytes());
    v[12..14].copy_from_slice(&block_align.to_le_bytes());
    v[14..16].copy_from_slice(&4u16.to_le_bytes());
    v[16..18].copy_from_slice(&32u16.to_le_bytes());
    v[18..20].copy_from_slice(&samples_per_block.to_le_bytes());
    v[20..22].copy_from_slice(&7u16.to_le_bytes());
    for (a, b) in [
        (256i16, 0i16),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ] {
        v.extend_from_slice(&a.to_le_bytes());
        v.extend_from_slice(&b.to_le_bytes());
    }
    v
}

/// A WAV file of `fmt` and `data`, with a LIST chunk after the data. `data_size` overrides the
/// size in the `data` chunk's header.
fn wav(fmt: &[u8], data: &[u8], data_size: Option<u32>, list: bool) -> Vec<u8> {
    let mut body = b"WAVEfmt ".to_vec();
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(fmt);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&data_size.unwrap_or(data.len() as u32).to_le_bytes());
    body.extend_from_slice(data);
    if data.len() % 2 == 1 {
        body.push(0);
    }
    if list {
        body.extend_from_slice(b"LIST");
        body.extend_from_slice(&104u32.to_le_bytes());
        body.extend_from_slice(b"INFO");
        body.extend_from_slice(&[0x55; 100]);
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// One test file: its bytes, channels, samples per block, and the samples a whole-file read gives.
struct Case {
    name: String,
    bytes: Vec<u8>,
    channels: usize,
    samples_per_block: usize,
    expected: Vec<i16>,
}

/// IMA and MS ADPCM, mono and stereo, with 5 whole blocks and a final block cut short.
fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for channels in [1u16, 2] {
        for (name, fmt, block_align, spb) in [
            ("ima", ima_fmt(channels, 256 * channels, 505), 256 * channels, 505u16),
            ("ms", ms_fmt(channels, 256 * channels, 500), 256 * channels, 500),
        ] {
            let data = noise(block_align as usize * 5 + 100, u32::from(block_align) + u32::from(spb));
            let bytes = wav(&fmt, &data, None, true);
            let path = std::env::temp_dir().join(format!(
                "asio_adpcm_{name}_{channels}_{}_{:?}.wav",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::write(&path, &bytes).expect("write the test file");
            let file = WavFile::open_with_options(&path, OpenOptions::default()).expect("open");
            let expected = file
                .read::<i16>()
                .expect("whole-file read")
                .to_interleaved_vec()
                .into_vec();
            std::fs::remove_file(&path).ok();
            assert_eq!(expected.len(), 5 * spb as usize * channels as usize);
            cases.push(Case {
                name: format!("{name} {channels} channels"),
                bytes,
                channels: channels as usize,
                samples_per_block: spb as usize,
                expected,
            });
        }
    }
    cases
}

/// Every sample from the stream's position on, through `read_frames_into` in reads of `chunk`.
fn read_frames<R: Read>(s: &mut StreamedWavFile<R>, chunk: usize) -> Vec<i16> {
    let channels = NonZeroU32::new(u32::from(s.num_channels())).expect("channels");
    let rate = NonZeroU32::new(s.sample_rate()).expect("rate");
    let chunk = NonZeroUsize::new(chunk).expect("chunk");
    let mut buffer = AudioSamples::<i16>::zeros_multi(channels, chunk, rate);
    let mut out = Vec::new();
    while s.read_frames_into(&mut buffer, chunk).expect("read") > 0 {
        out.extend(buffer.to_interleaved_vec().into_vec());
    }
    out
}

/// Every sample from the stream's position on, through `read_interleaved_into` in reads of `chunk`.
fn read_interleaved<R: Read>(s: &mut StreamedWavFile<R>, chunk: usize) -> Vec<i16> {
    let mut buf = vec![0i16; chunk * s.num_channels() as usize];
    let mut out = Vec::new();
    loop {
        let frames = s.read_interleaved_into(&mut buf).expect("read");
        if frames == 0 {
            return out;
        }
        out.extend_from_slice(&buf[..frames * s.num_channels() as usize]);
    }
}

#[test]
fn streamed_reads_match_whole_file_reads() {
    for case in cases() {
        let Case {
            name,
            bytes,
            channels,
            samples_per_block: spb,
            expected,
        } = &case;
        let total_frames = expected.len() / channels;

        let s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        assert_eq!(s.total_frames(), total_frames, "{name}");

        for chunk in [1, 7, spb - 1, *spb, spb + 1, 1000, total_frames + 10] {
            let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
            assert_eq!(&read_frames(&mut s, chunk), expected, "{name} read_frames_into {chunk}");
            let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
            assert_eq!(
                &read_interleaved(&mut s, chunk),
                expected,
                "{name} read_interleaved_into {chunk}"
            );
        }

        let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        let samples: Vec<i16> = s.samples::<i16>().collect::<Result<_, _>>().expect("samples");
        assert_eq!(&samples, expected, "{name} samples");

        let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        let frames: Vec<i16> = s
            .frames::<i16>()
            .map(|f| f.expect("frame").to_interleaved_vec().into_vec())
            .collect::<Vec<_>>()
            .concat();
        assert_eq!(&frames, expected, "{name} frames");

        // Other sample types convert the same decoded values.
        let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        let mut out = vec![0.0f32; expected.len()];
        assert_eq!(s.read_interleaved_into(&mut out).expect("read f32"), total_frames);
        let file_f32: Vec<f32> = expected
            .iter()
            .map(|&v| audio_samples::ConvertFrom::convert_from(v))
            .collect();
        assert_eq!(out, file_f32, "{name} f32");
    }
}

#[test]
fn forward_only_reads_match_whole_file_reads() {
    for case in cases() {
        let Case {
            name, bytes, expected, ..
        } = &case;
        for chunk in [1, 300, 4096] {
            let mut s = StreamedWavFile::new_forward_only(bytes.as_slice()).expect("open");
            assert_eq!(&read_frames(&mut s, chunk), expected, "{name} {chunk}");
            let mut s = StreamedWavFile::new_forward_only(bytes.as_slice()).expect("open");
            assert_eq!(&read_interleaved(&mut s, chunk), expected, "{name} {chunk}");
        }

        // A `data` size left as the streaming placeholder: blocks are read to the end of the
        // source, and the final block cut short is dropped.
        let start = bytes.windows(4).position(|w| w == b"data").expect("data chunk") + 8;
        let size = u32::from_le_bytes(bytes[start - 4..start].try_into().expect("size")) as usize;
        let mut open_ended = bytes[..start + size].to_vec();
        open_ended[start - 4..start].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut s = StreamedWavFile::new_forward_only(open_ended.as_slice()).expect("open");
        assert_eq!(&read_interleaved(&mut s, 333), expected, "{name} placeholder size");
        let mut s = StreamedWavFile::new(Cursor::new(open_ended)).expect("open");
        assert_eq!(&read_frames(&mut s, 333), expected, "{name} placeholder size, seekable");
    }
}

#[test]
fn seeks_land_inside_blocks() {
    for case in cases() {
        let Case {
            name,
            bytes,
            channels,
            samples_per_block: spb,
            expected,
        } = &case;
        let total_frames = expected.len() / channels;
        let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        for frame in [
            0,
            1,
            spb - 1,
            *spb,
            spb + 1,
            2 * spb + 17,
            total_frames - 1,
            total_frames,
            3,
        ] {
            s.seek_to_frame(frame).expect("seek");
            assert_eq!(s.current_frame(), frame);
            assert_eq!(
                read_frames(&mut s, 100),
                expected[frame * channels..].to_vec(),
                "{name} seek to {frame}"
            );
        }
        assert!(s.seek_to_frame(total_frames + 1).is_err());

        // A seek after part of a block was read, back into the same block.
        s.seek_to_frame(10).expect("seek");
        let mut buf = vec![0i16; 5 * channels];
        s.read_interleaved_into(&mut buf).expect("read");
        assert_eq!(buf, expected[10 * channels..15 * channels].to_vec(), "{name}");
        s.seek_to_frame(12).expect("seek");
        s.read_interleaved_into(&mut buf).expect("read");
        assert_eq!(buf, expected[12 * channels..17 * channels].to_vec(), "{name}");

        // Overlapping windows seek back by the overlap before each window.
        let mut s = StreamedWavFile::new(Cursor::new(bytes.clone())).expect("open");
        let window = NonZeroUsize::new(700).expect("window");
        let hop = NonZeroUsize::new(450).expect("hop");
        for (i, w) in s.windows::<i16>(window, hop).enumerate() {
            let w = w.expect("window").to_interleaved_vec().into_vec();
            let start = i * 450 * channels;
            assert_eq!(w, expected[start..start + w.len()].to_vec(), "{name} window {i}");
        }
    }
}

/// A seekable source that returns at most 3 bytes from each read.
struct Trickle(Cursor<Vec<u8>>);

impl Read for Trickle {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(3);
        self.0.read(&mut buf[..n])
    }
}

impl Seek for Trickle {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

#[test]
fn sources_with_short_reads_give_whole_blocks() {
    for case in cases() {
        let Case {
            name, bytes, expected, ..
        } = &case;
        let mut s = StreamedWavFile::new(Trickle(Cursor::new(bytes.clone()))).expect("open");
        assert_eq!(&read_frames(&mut s, 777), expected, "{name}");
        s.seek_to_frame(600).expect("seek");
        let channels = case.channels;
        assert_eq!(
            read_interleaved(&mut s, 50),
            expected[600 * channels..].to_vec(),
            "{name}"
        );
    }
}

#[test]
fn adpcm_with_no_samples_per_block_is_refused() {
    let fmt = ima_fmt(1, 256, 0);
    let bytes = wav(&fmt, &noise(512, 1), None, false);
    assert!(StreamedWavFile::new(Cursor::new(bytes)).is_err());
}

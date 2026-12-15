//! Readers never panic, hang or allocate without bound on malformed, truncated or hostile input.
//!
//! A deterministic, seeded fuzzer. It builds small valid files of every format and encoding the
//! crate reads, then feeds every reader entry point with:
//!
//! - truncations of each file at every byte;
//! - single and multi-byte corruptions at random positions;
//! - every 16 and 32-bit field in the header region set to extreme values, in both byte orders;
//! - random bytes behind a valid magic number.
//!
//! The public byte-level parsers (WAV chunks, FLAC metadata blocks, frames, predictors, ADPCM)
//! and the public FLAC frame, subframe and Rice encoders get random and mutated inputs directly,
//! and the writers get awkward audio and options.
//!
//! Each call runs under `catch_unwind`; the test fails listing every distinct panic location.
//! A counting allocator fails any case that asks for more than [`ALLOC_LIMIT`] bytes in one
//! allocation, and a watchdog fails a case that runs longer than [`CASE_TIME_LIMIT`].
//!
//! `ASIO_FUZZ_SCALE` (default 1) multiplies the number of random mutations per seed;
//! `ASIO_FUZZ_SEED` changes the seed.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::indexing_slicing,
    reason = "tests may panic on a failed check"
)]
// The seed builders and parser cases are shared by format families that each feature gates; with
// some formats off, some of them go unused.
#![cfg_attr(
    not(feature = "opus"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::io::{Cursor, Write as _};
use std::num::{NonZeroU32, NonZeroUsize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use audio_samples::{AudioSamples, AudioTypeConversion, I24, StandardSample};
use audio_samples_io::traits::AudioReader;

// ---------------------------------------------------------------------------------------------
// Allocation bound
// ---------------------------------------------------------------------------------------------

/// The largest single allocation any case may make. The seed files are a few kilobytes, so a
/// correct reader never needs more than a few megabytes for them.
const ALLOC_LIMIT: usize = 256 << 20;
/// Above this the allocator refuses outright, so a broken reader cannot exhaust the machine.
/// `ASIO_FUZZ_REFUSE` lowers it, to get a backtrace for an allocation over [`ALLOC_LIMIT`].
static ALLOC_REFUSE: AtomicUsize = AtomicUsize::new(2 << 30);

struct Counting;

static MAX_ALLOC: AtomicUsize = AtomicUsize::new(0);
static CASE_ID: AtomicU64 = AtomicU64::new(0);

fn note(size: usize) {
    MAX_ALLOC.fetch_max(size, Ordering::Relaxed);
    if size > ALLOC_REFUSE.load(Ordering::Relaxed) {
        // Formatting integers into stderr does not allocate.
        let _ = writeln!(
            std::io::stderr(),
            "hostile_input: case {} asked for {size} bytes in one allocation",
            CASE_ID.load(Ordering::Relaxed)
        );
        // The process aborts after this; the backtrace names the reader that asked.
        static IN_REPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !IN_REPORT.swap(true, Ordering::Relaxed) {
            let _ = writeln!(std::io::stderr(), "{}", std::backtrace::Backtrace::force_capture());
            let _ = writeln!(std::io::stderr(), "case: {}", lock(current_label()));
        }
    }
}

// SAFETY: forwards to `System`, only refusing (returning null) oversized requests.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        if layout.size() > ALLOC_REFUSE.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        if layout.size() > ALLOC_REFUSE.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        if new_size > ALLOC_REFUSE.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// ---------------------------------------------------------------------------------------------
// Findings
// ---------------------------------------------------------------------------------------------

/// No single case may take longer than this.
const CASE_TIME_LIMIT: Duration = Duration::from_secs(20);

#[derive(Default)]
struct Findings {
    /// Panic location and message -> (count, first case that hit it).
    panics: BTreeMap<String, (usize, String)>,
    /// Over-allocations and over-reads: description -> (count, first case).
    other: BTreeMap<String, (usize, String)>,
    cases: u64,
    calls: u64,
}

fn findings() -> &'static Mutex<Findings> {
    static F: OnceLock<Mutex<Findings>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(Findings::default()))
}

fn current_label() -> &'static Mutex<String> {
    static L: OnceLock<Mutex<String>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(String::new()))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn record(map: fn(&mut Findings) -> &mut BTreeMap<String, (usize, String)>, key: String) {
    let label = lock(current_label()).clone();
    let mut f = lock(findings());
    let entry = map(&mut f).entry(key).or_insert((0, label));
    entry.0 += 1;
}

/// The first frame of a backtrace inside this crate or a sibling, for panics raised inside the
/// standard library (capacity overflow, allocation of a negative size).
fn first_crate_frame() -> String {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    for line in bt.lines() {
        let l = line.trim();
        if l.starts_with("at ")
            && (l.contains("audio_samples_io/src")
                || l.contains("./src/")
                || l.contains("/ruopus/src")
                || l.contains("/ruvorbis/src")
                || l.contains("/audio_samples/src"))
        {
            return l.trim_start_matches("at ").to_string();
        }
    }
    "unknown".to_string()
}

fn install_hook() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        std::panic::set_hook(Box::new(|info| {
            let loc = info
                .location()
                .map_or_else(|| "unknown".to_string(), |l| format!("{}:{}", l.file(), l.line()));
            let loc = if loc.contains("/rustc/") || loc.contains("/library/") {
                // Resolving a backtrace is slow: only for the first few panics raised there.
                static RESOLVED: OnceLock<Mutex<BTreeMap<String, usize>>> = OnceLock::new();
                let mut seen = lock(RESOLVED.get_or_init(|| Mutex::new(BTreeMap::new())));
                let n = seen.entry(loc.clone()).or_insert(0);
                *n += 1;
                if *n <= 50 {
                    format!("{} (raised at {loc})", first_crate_frame())
                } else {
                    format!("somewhere (raised at {loc})")
                }
            } else {
                loc
            };
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_default();
            // Keep the message short and free of values so one site is one entry.
            let msg: String = msg
                .chars()
                .take(60)
                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                .collect();
            record(|f| &mut f.panics, format!("{loc}: {msg}"));
        }));
    });
}

/// Runs `f` as one guarded call: a panic is recorded, not propagated.
fn guard(case: &str, entry: &str, f: impl FnOnce()) {
    *lock(current_label()) = format!("{case} :: {entry}");
    lock(findings()).calls += 1;
    let _ = catch_unwind(AssertUnwindSafe(f));
}

// ---------------------------------------------------------------------------------------------
// Randomness
// ---------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15 | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }
}

fn scale() -> usize {
    std::env::var("ASIO_FUZZ_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
}

fn base_seed() -> u64 {
    std::env::var("ASIO_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x5EED)
}

// ---------------------------------------------------------------------------------------------
// Seed files
// ---------------------------------------------------------------------------------------------

struct Seed {
    name: String,
    ext: &'static str,
    bytes: Vec<u8>,
    /// Bytes from the start that hold headers: field-extreme sweeps cover these.
    header_len: usize,
}

fn audio_i16(channels: usize, frames: usize, rate: u32) -> AudioSamples<'static, i16> {
    let data = ndarray::Array2::from_shape_fn((channels, frames), |(c, i)| {
        (((i * (c + 3) * 37) % 4000) as i32 * 8 - 16_000) as i16
    });
    if channels == 1 {
        AudioSamples::new_mono(data.row(0).to_owned(), NonZeroU32::new(rate).unwrap()).unwrap()
    } else {
        AudioSamples::new_multi_channel(data, NonZeroU32::new(rate).unwrap()).unwrap()
    }
}

/// Bytes from a fixed pseudo-random sequence.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    Rng::new(seed).bytes(len)
}

fn riff(form: &[u8; 4], chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut body = b"WAVE".to_vec();
    for (id, data) in chunks {
        body.extend_from_slice(*id);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        if data.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = form.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn fmt_body(format: u16, channels: u16, rate: u32, block_align: u16, bits: u16, extra: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&format.to_le_bytes());
    v.extend_from_slice(&channels.to_le_bytes());
    v.extend_from_slice(&rate.to_le_bytes());
    v.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
    v.extend_from_slice(&block_align.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    if !extra.is_empty() {
        v.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        v.extend_from_slice(extra);
    }
    v
}

fn ima_fmt(channels: u16) -> Vec<u8> {
    fmt_body(0x11, channels, 8000, 64 * channels, 4, &57u16.to_le_bytes())
}

fn ms_fmt(channels: u16) -> Vec<u8> {
    let mut extra = 52u16.to_le_bytes().to_vec();
    extra.extend_from_slice(&7u16.to_le_bytes());
    for (a, b) in [
        (256i16, 0i16),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ] {
        extra.extend_from_slice(&a.to_le_bytes());
        extra.extend_from_slice(&b.to_le_bytes());
    }
    fmt_body(0x02, channels, 8000, 64 * channels, 4, &extra)
}

fn list_info() -> Vec<u8> {
    let mut v = b"INFO".to_vec();
    for (id, text) in [(b"INAM", &b"title\0"[..]), (b"IART", &b"artist\0"[..])] {
        v.extend_from_slice(id);
        v.extend_from_slice(&(text.len() as u32).to_le_bytes());
        v.extend_from_slice(text);
    }
    v
}

fn cue_body() -> Vec<u8> {
    let mut v = 2u32.to_le_bytes().to_vec();
    for i in 0..2u32 {
        v.extend_from_slice(&(i + 1).to_le_bytes());
        v.extend_from_slice(&(i * 10).to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&(i * 10).to_le_bytes());
    }
    v
}

fn smpl_body() -> Vec<u8> {
    let mut v = Vec::new();
    for x in [0u32, 0, 22675, 60, 0, 0, 0, 1, 0] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    for x in [7u32, 0, 4, 20, 0, 0] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

fn bext_body() -> Vec<u8> {
    let mut v = vec![b' '; 602];
    v[..4].copy_from_slice(b"desc");
    v[346..348].copy_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(b"A=PCM,F=8000\r\n");
    v
}

fn ds64_rf64(samples: &[u8], channels: u16) -> Vec<u8> {
    let fmt = fmt_body(1, channels, 8000, 2 * channels, 16, &[]);
    let riff_size = 4 + 36 + 8 + fmt.len() + 8 + samples.len();
    let mut ds64 = Vec::new();
    ds64.extend_from_slice(&(riff_size as u64).to_le_bytes());
    ds64.extend_from_slice(&(samples.len() as u64).to_le_bytes());
    ds64.extend_from_slice(&((samples.len() / 2 / channels as usize) as u64).to_le_bytes());
    ds64.extend_from_slice(&0u32.to_le_bytes());
    let mut f = b"RF64".to_vec();
    f.extend_from_slice(&u32::MAX.to_le_bytes());
    f.extend_from_slice(b"WAVE");
    f.extend_from_slice(b"ds64");
    f.extend_from_slice(&(ds64.len() as u32).to_le_bytes());
    f.extend_from_slice(&ds64);
    f.extend_from_slice(b"fmt ");
    f.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    f.extend_from_slice(&fmt);
    f.extend_from_slice(b"data");
    f.extend_from_slice(&u32::MAX.to_le_bytes());
    f.extend_from_slice(samples);
    f
}

fn written<T: StandardSample + 'static>(audio: &AudioSamples<'_, T>, format: audio_samples_io::Format) -> Vec<u8> {
    let mut out = Vec::new();
    audio_samples_io::write_to(
        Cursor::new(&mut out),
        audio,
        &audio_samples_io::WriteOptions::new().format(format),
    )
    .unwrap();
    out
}

fn wav_seeds() -> Vec<Seed> {
    use audio_samples_io::Format;
    let mut seeds = Vec::new();
    let mut push = |name: &str, bytes: Vec<u8>, header_len: usize| {
        seeds.push(Seed {
            name: name.to_string(),
            ext: "wav",
            bytes,
            header_len,
        });
    };
    let a1 = audio_i16(1, 200, 8000);
    let a2 = audio_i16(2, 120, 22050);
    let a3 = audio_i16(3, 40, 48000);
    push("wav i16 mono", written(&a1, Format::Wav), 64);
    push("wav u8 stereo", written(&a2.to_format::<u8>(), Format::Wav), 64);
    push(
        "wav i24 3ch extensible",
        written(&a3.to_format::<I24>(), Format::Wav),
        96,
    );
    push("wav i32 stereo", written(&a2.to_format::<i32>(), Format::Wav), 64);
    push("wav f32 stereo", written(&a2.to_format::<f32>(), Format::Wav), 80);
    push("wav f64 mono", written(&a1.to_format::<f64>(), Format::Wav), 80);

    let meta = audio_samples_io::wav::WavMetadata {
        info: Some(audio_samples_io::wav::InfoMetadata {
            title: Some("t".into()),
            artist: Some("a".into()),
            ..Default::default()
        }),
        cue_points: vec![audio_samples_io::wav::CuePoint {
            id: 1,
            position: 5,
            data_chunk_id: audio_samples_io::wav::chunks::ChunkID::new(b"data"),
            chunk_start: 0,
            block_start: 0,
            sample_offset: 5,
        }],
    };
    let mut with_meta = Vec::new();
    let opts = audio_samples_io::WriteOptions::new()
        .format(audio_samples_io::Format::Wav)
        .wav_metadata(meta);
    audio_samples_io::write_to(Cursor::new(&mut with_meta), &audio_i16(1, 60, 8000), &opts).unwrap();
    let hl = with_meta.len();
    push("wav with LIST and cue", with_meta, hl.min(512));

    let pcm = noise(240, 1);
    push(
        "wav mu-law",
        riff(
            b"RIFF",
            &[(b"fmt ", fmt_body(7, 1, 8000, 1, 8, &[])), (b"data", pcm.clone())],
        ),
        44,
    );
    push(
        "wav a-law stereo",
        riff(b"RIFF", &[(b"fmt ", fmt_body(6, 2, 8000, 2, 8, &[])), (b"data", pcm)]),
        44,
    );
    push(
        "wav ima adpcm mono",
        riff(
            b"RIFF",
            &[
                (b"fmt ", ima_fmt(1)),
                (b"fact", 171u32.to_le_bytes().to_vec()),
                (b"data", noise(64 * 3 + 20, 2)),
            ],
        ),
        64,
    );
    push(
        "wav ima adpcm stereo",
        riff(b"RIFF", &[(b"fmt ", ima_fmt(2)), (b"data", noise(128 * 3, 3))]),
        64,
    );
    push(
        "wav ms adpcm stereo",
        riff(b"RIFF", &[(b"fmt ", ms_fmt(2)), (b"data", noise(128 * 3 + 7, 4))]),
        96,
    );
    push(
        "wav ms adpcm mono",
        riff(b"RIFF", &[(b"fmt ", ms_fmt(1)), (b"data", noise(64 * 3, 5))]),
        96,
    );
    let chunks_seed = riff(
        b"RIFF",
        &[
            (b"fmt ", fmt_body(1, 2, 8000, 4, 16, &[])),
            (b"bext", bext_body()),
            (b"smpl", smpl_body()),
            (b"cue ", cue_body()),
            (b"LIST", list_info()),
            (b"data", noise(160, 6)),
            (b"LIST", list_info()),
        ],
    );
    let hl = chunks_seed.len();
    push("wav bext smpl cue LIST", chunks_seed, hl);
    push("rf64 stereo", ds64_rf64(&noise(160, 7), 2), 100);
    let mut bw64 = ds64_rf64(&noise(80, 8), 1);
    bw64[..4].copy_from_slice(b"BW64");
    push("bw64 mono", bw64, 100);
    seeds
}

fn flac_seeds() -> Vec<Seed> {
    use audio_samples_io::flac::{CompressionLevel, write_flac};
    let mut seeds = Vec::new();
    let mut flac = |name: &str, bytes: Vec<u8>| {
        seeds.push(Seed {
            name: name.to_string(),
            ext: "flac",
            bytes,
            header_len: 120,
        });
    };
    let one = |audio: &AudioSamples<'_, i16>, level: CompressionLevel| {
        let mut out = Vec::new();
        write_flac(&mut out, audio, level).unwrap();
        out
    };
    let a = one(&audio_i16(2, 700, 44100), CompressionLevel::DEFAULT);
    let b = one(&audio_i16(1, 300, 8000), CompressionLevel::FASTEST);
    let c = one(&audio_i16(3, 200, 96000), CompressionLevel::BEST);
    flac("flac i16 stereo", a.clone());
    flac("flac i16 mono fastest", b);
    flac("flac i16 3ch best", c);

    let mut out = Vec::new();
    write_flac(
        &mut out,
        &audio_i16(2, 300, 48000).to_format::<I24>(),
        CompressionLevel::DEFAULT,
    )
    .unwrap();
    flac("flac i24 stereo", out);

    // Constant and verbatim subframes: silence and white noise.
    let silence = AudioSamples::new_mono(ndarray::Array1::<i16>::zeros(500), NonZeroU32::new(8000).unwrap()).unwrap();
    flac("flac silence", one(&silence, CompressionLevel::DEFAULT));
    let noisy: Vec<i16> = noise(800, 9)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| i16::from_le_bytes(p))
        .collect();
    let noisy = AudioSamples::new_mono(ndarray::Array1::from(noisy), NonZeroU32::new(8000).unwrap()).unwrap();
    flac("flac noise", one(&noisy, CompressionLevel::DEFAULT));

    // The stereo file with SEEKTABLE, VORBIS_COMMENT and PICTURE blocks after STREAMINFO.
    let mut blocks = Vec::new();
    let mut add = |kind: u8, body: Vec<u8>| {
        blocks.push(kind);
        blocks.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        blocks.extend_from_slice(&body);
    };
    let mut seek = Vec::new();
    for (sample, offset, n) in [(0u64, 0u64, 4096u16), (u64::MAX, 0, 0)] {
        seek.extend_from_slice(&sample.to_be_bytes());
        seek.extend_from_slice(&offset.to_be_bytes());
        seek.extend_from_slice(&n.to_be_bytes());
    }
    add(3, seek);
    let mut vc = Vec::new();
    vc.extend_from_slice(&6u32.to_le_bytes());
    vc.extend_from_slice(b"vendor");
    vc.extend_from_slice(&2u32.to_le_bytes());
    for c in [&b"TITLE=t"[..], b"ARTIST=a"] {
        vc.extend_from_slice(&(c.len() as u32).to_le_bytes());
        vc.extend_from_slice(c);
    }
    add(4, vc);
    let mut pic = Vec::new();
    pic.extend_from_slice(&3u32.to_be_bytes());
    pic.extend_from_slice(&9u32.to_be_bytes());
    pic.extend_from_slice(b"image/png");
    pic.extend_from_slice(&1u32.to_be_bytes());
    pic.extend_from_slice(b"d");
    for x in [1u32, 1, 24, 0, 4] {
        pic.extend_from_slice(&x.to_be_bytes());
    }
    pic.extend_from_slice(&[1, 2, 3, 4]);
    add(6, pic);
    add(5, vec![0; 12]);
    add(1, vec![0; 8]);
    let mut with_meta = a[..42].to_vec();
    with_meta[4] &= 0x7F;
    let mut rest = blocks;
    // Mark the last added block as last.
    let mut pos = 0;
    let mut last = 0;
    while pos < rest.len() {
        last = pos;
        let len = u32::from_be_bytes([0, rest[pos + 1], rest[pos + 2], rest[pos + 3]]) as usize;
        pos += 4 + len;
    }
    rest[last] |= 0x80;
    with_meta.extend_from_slice(&rest);
    with_meta.extend_from_slice(&a[42..]);
    let hl = 42 + rest.len() + 16;
    seeds.push(Seed {
        name: "flac with metadata blocks".into(),
        ext: "flac",
        bytes: with_meta,
        header_len: hl,
    });
    seeds
}

fn aiff_seeds() -> Vec<Seed> {
    use audio_samples_io::Format;
    let mut seeds = Vec::new();
    let mut push = |name: &str, bytes: Vec<u8>| {
        seeds.push(Seed {
            name: name.to_string(),
            ext: "aiff",
            bytes,
            header_len: 80,
        });
    };
    let a1 = audio_i16(1, 150, 8000);
    let a2 = audio_i16(2, 100, 44100);
    push("aiff i16 mono", written(&a1, Format::Aiff));
    push("aiff i24 stereo", written(&a2.to_format::<I24>(), Format::Aiff));
    push("aiff i32 stereo", written(&a2.to_format::<i32>(), Format::Aiff));
    push("aiff u8 mono", written(&a1.to_format::<u8>(), Format::Aiff));
    push("aifc f32 stereo", written(&a2.to_format::<f32>(), Format::Aiff));
    push("aifc f64 mono", written(&a1.to_format::<f64>(), Format::Aiff));
    // AIFF-C with other compression codes: the 16-bit file with `sowt`, `ulaw`, `alaw`.
    if let Some(base) = seeds
        .iter()
        .find(|s| s.name == "aifc f32 stereo")
        .map(|s| s.bytes.clone())
    {
        for code in [
            &b"sowt"[..],
            b"ulaw",
            b"alaw",
            b"NONE",
            b"fl64",
            b"in24",
            b"twos",
            b"raw ",
        ] {
            let mut b = base.clone();
            if let Some(p) = b.windows(4).position(|w| w == b"fl32") {
                b[p..p + 4].copy_from_slice(code);
                seeds.push(Seed {
                    name: format!("aifc {}", String::from_utf8_lossy(code)),
                    ext: "aiff",
                    bytes: b,
                    header_len: 80,
                });
            }
        }
    }
    seeds
}

#[cfg(feature = "opus")]
fn opus_seeds() -> Vec<Seed> {
    let mut seeds = Vec::new();
    for (name, channels, rate, frames) in [("opus mono 48k", 1, 48000, 2400), ("opus stereo 16k", 2, 16000, 900)] {
        let audio = audio_i16(channels, frames, rate).to_format::<f32>();
        let mut out = Vec::new();
        audio_samples_io::write_opus(&mut out, &audio, 24_000).unwrap();
        seeds.push(Seed {
            name: name.into(),
            ext: "opus",
            bytes: out,
            header_len: 140,
        });
    }
    seeds
}

#[cfg(feature = "mp3")]
fn mp3_seeds() -> Vec<Seed> {
    use audio_samples_io::{Bitrate, Format, WriteOptions};
    let mut seeds = Vec::new();
    for (name, channels, rate, frames, bitrate) in [
        ("mp3 stereo 44k cbr", 2, 44_100, 3000, Bitrate::Constant(64_000)),
        ("mp3 mono 16k vbr", 1, 16_000, 2000, Bitrate::Quality(0.3)),
        ("mp3 stereo 8k abr", 2, 8_000, 1500, Bitrate::Average(16_000)),
    ] {
        let audio = audio_i16(channels, frames, rate).to_format::<f32>();
        let mut out = Vec::new();
        let opts = WriteOptions::new().format(Format::Mp3).bitrate(bitrate);
        audio_samples_io::write_to(&mut out, &audio, &opts).unwrap();
        seeds.push(Seed {
            name: name.into(),
            ext: "mp3",
            bytes: out,
            header_len: 200,
        });
    }
    // Tags around the audio: ID3v2 in front, APEv2 and ID3v1 behind.
    let mut tagged = b"ID3\x04\x00\x00\x00\x00\x00\x14".to_vec();
    tagged.extend_from_slice(&[0xFF; 20]);
    tagged.extend_from_slice(&seeds[0].bytes);
    tagged.extend_from_slice(b"APETAGEX");
    tagged.extend_from_slice(&2000u32.to_le_bytes());
    tagged.extend_from_slice(&32u32.to_le_bytes());
    tagged.extend_from_slice(&[0u8; 16]);
    let mut v1 = b"TAG".to_vec();
    v1.resize(128, b'x');
    tagged.extend_from_slice(&v1);
    seeds.push(Seed {
        name: "mp3 tagged".into(),
        ext: "mp3",
        bytes: tagged,
        header_len: 240,
    });
    seeds
}

/// Short files, as AAC takes long to decode in a debug build: MP4 with the index first and last,
/// and an ADTS stream. The fields of the MP4 index are swept in `src/aac/demux.rs`.
#[cfg(feature = "aac")]
fn aac_seeds() -> Vec<Seed> {
    use audio_samples_io::{AudioWriter as _, Format, WriteOptions};
    let mono = audio_i16(1, 900, 16_000).to_format::<f32>();
    let whole = |format| {
        let mut bytes = Vec::new();
        audio_samples_io::write_to(&mut bytes, &mono, &WriteOptions::new().format(format)).unwrap();
        bytes
    };
    let mut writer = audio_samples_io::create_stream_to::<_, f32>(
        Cursor::new(Vec::new()),
        mono.num_channels(),
        mono.sample_rate(),
        &WriteOptions::new().format(Format::Mp4),
    )
    .unwrap();
    writer.write(&mono).unwrap();
    let index_last = writer.finish().unwrap().into_inner();
    [
        ("aac mp4", "m4a", whole(Format::Mp4), 60),
        ("aac mp4 index last", "m4a", index_last, 60),
        ("aac adts", "aac", whole(Format::Adts), 20),
        (
            "he-aac mp4",
            "m4a",
            include_bytes!("../resources/fdk_he_aac_stereo_44100.m4a").to_vec(),
            20,
        ),
        (
            "he-aac v2 adts",
            "aac",
            include_bytes!("../resources/fdk_he_aac_v2_48000.aac").to_vec(),
            20,
        ),
    ]
    .into_iter()
    .map(|(name, ext, bytes, header_len)| Seed {
        name: name.into(),
        ext,
        bytes,
        header_len,
    })
    .collect()
}

#[cfg(feature = "vorbis")]
fn vorbis_seeds() -> Vec<Seed> {
    let mut seeds = Vec::new();
    for (name, channels, rate, frames) in [("vorbis mono 8k", 1, 8000, 3000), ("vorbis 6ch 48k", 6, 48000, 1500)] {
        let audio = audio_i16(channels, frames, rate).to_format::<f32>();
        let mut out = Vec::new();
        let opts = audio_samples_io::WriteOptions::new().bitrate(audio_samples_io::Bitrate::Quality(0.0));
        audio_samples_io::write_vorbis(&mut out, &audio, &opts).unwrap();
        seeds.push(Seed {
            name: name.into(),
            ext: "ogg",
            bytes: out,
            header_len: 320,
        });
    }
    // Two links back to back: a chained stream.
    let mut chained = seeds[0].bytes.clone();
    chained.extend_from_slice(&seeds[0].bytes);
    seeds.push(Seed {
        name: "vorbis chained".into(),
        ext: "ogg",
        bytes: chained,
        header_len: 320,
    });
    seeds
}

// ---------------------------------------------------------------------------------------------
// Mutations
// ---------------------------------------------------------------------------------------------

/// Field extremes are written at every offset of the header region, up to this many bytes.
const MAX_SWEEP_LEN: usize = 320;

/// Every truncation for files up to this length; sampled offsets above it.
const FULL_TRUNCATION_LEN: usize = 4096;

fn mutations(seed: &Seed, rng: &mut Rng) -> Vec<(String, Vec<u8>)> {
    let b = &seed.bytes;
    let n = b.len();
    let mut out: Vec<(String, Vec<u8>)> = vec![("valid".into(), b.clone())];

    // Truncations.
    let step = if n <= FULL_TRUNCATION_LEN {
        1
    } else {
        n.div_ceil(FULL_TRUNCATION_LEN)
    };
    let mut cut = 0;
    while cut < n {
        out.push((format!("truncated at {cut}"), b[..cut].to_vec()));
        cut += if cut < seed.header_len { 1 } else { step };
    }

    // Field extremes over the header region, 16 and 32 bits, both byte orders.
    let len32 = n as u32;
    let values32 = [0u32, 1, 0xFFFF, 0x7FFF_FFFF, u32::MAX, len32 + 1];
    let values16 = [0u16, 1, 255, 0x7FFF, u16::MAX];
    let hl = seed.header_len.min(n).min(MAX_SWEEP_LEN);
    for at in 0..hl {
        for &v in &values16 {
            for be in [false, true] {
                if at + 2 <= n {
                    let mut m = b.clone();
                    let bytes = if be { v.to_be_bytes() } else { v.to_le_bytes() };
                    m[at..at + 2].copy_from_slice(&bytes);
                    out.push((format!("u16 {v:#x} {} at {at}", if be { "be" } else { "le" }), m));
                }
            }
        }
        for &v in &values32 {
            for be in [false, true] {
                if at + 4 <= n {
                    let mut m = b.clone();
                    let bytes = if be { v.to_be_bytes() } else { v.to_le_bytes() };
                    m[at..at + 4].copy_from_slice(&bytes);
                    out.push((format!("u32 {v:#x} {} at {at}", if be { "be" } else { "le" }), m));
                }
            }
        }
        for v in [0u8, 0x80, 0xFF] {
            let mut m = b.clone();
            m[at] = v;
            out.push((format!("byte {v:#x} at {at}"), m));
        }
    }

    // Random single-byte and multi-byte corruptions.
    if n > 0 {
        for i in 0..(200 * scale()) {
            let mut m = b.clone();
            let flips = if i % 3 == 0 { 1 } else { 1 + rng.below(8) };
            for _ in 0..flips {
                let at = rng.below(n);
                m[at] = if rng.below(2) == 0 {
                    m[at] ^ (1 << rng.below(8))
                } else {
                    rng.byte()
                };
            }
            out.push((format!("random corruption {i}"), m));
        }
        for i in 0..(60 * scale()) {
            let mut m = b.clone();
            let at = rng.below(n);
            let len = 1 + rng.below(64).min(n - at - 1 + 1);
            let end = (at + len).min(n);
            let fill = rng.bytes(end - at);
            m[at..end].copy_from_slice(&fill);
            out.push((format!("random run {i}"), m));
        }
    }

    // Random bytes behind the magic number and behind the header region.
    for i in 0..(30 * scale()) {
        let keep = if i % 2 == 0 { 12.min(n) } else { hl };
        let mut m = b[..keep].to_vec();
        let extra = rng.below(2048);
        m.extend(rng.bytes(extra));
        out.push((format!("random bytes after {keep} ({i})"), m));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------------

/// Reads at most this many times from one stream before calling it a hang.
const MAX_READS: usize = 200_000;

/// Drives a streamed reader: reads in random chunks until the end, seeks, reads again, goes back
/// to the start.
fn drive<S: AudioReader>(s: &mut S, case: &str, file_len: usize, rng: &mut Rng) {
    drive_typed::<S, f32>(s, case, file_len, rng);
    if rng.below(2) == 0 {
        let _ = s.seek(0);
        drive_typed::<S, i16>(s, case, file_len, rng);
    }
}

fn drive_typed<S, T>(s: &mut S, case: &str, file_len: usize, rng: &mut Rng)
where
    S: AudioReader,
    T: StandardSample + 'static,
{
    let info = s.info().clone();
    let (ch, sr) = (info.channels, info.sample_rate);
    let channels = ch.get() as usize;
    let total = info.frames.map_or(0, |f| usize::try_from(f).unwrap_or(usize::MAX));
    let chunk = match rng.below(4) {
        0 => 1,
        1 => 1 + rng.below(16),
        2 => 1 + rng.below(1024),
        _ => 4096,
    };
    // Keep the harness's own buffer small whatever channel count the header claims.
    let chunk = NonZeroUsize::new(chunk.min((1 << 20) / channels.max(1)).max(1)).unwrap();
    let mut buffer = AudioSamples::<T>::zeros_multi(ch, chunk, sr);
    // A file holds at most one FLAC frame per few bytes, each at most 65535 frames long.
    let frame_bound = if total > 0 {
        (total as u64).saturating_add(chunk.get() as u64)
    } else {
        (file_len as u64 + 1) * 65_535
    };
    let mut read = 0u64;
    let mut reads = 0;
    loop {
        match s.read_into(&mut buffer, chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => read += n as u64,
        }
        reads += 1;
        if reads > MAX_READS || read > frame_bound {
            record(
                |f| &mut f.other,
                format!("stream keeps returning frames ({read} of {total} claimed)"),
            );
            let _ = case;
            break;
        }
    }
    for target in [
        rng.below(total.saturating_add(10)) as u64,
        total as u64,
        (total as u64).saturating_add(1),
        u64::MAX,
    ] {
        if s.seek(target).is_ok() {
            let _ = s.read_into(&mut buffer, chunk);
        }
    }
    let _ = s.seek(0);
    let _ = s.read_into(&mut buffer, chunk);
    let _ = s.remaining();
    let _ = s.position();
}

fn whole_file_reads(case: &str, path: &Path, rng: &mut Rng) {
    guard(case, "info", || {
        let _ = audio_samples_io::info(path).map(|i| format!("{i:?}"));
    });
    guard(case, "read f32", || {
        let _ = audio_samples_io::read::<_, f32>(path);
    });
    match rng.below(5) {
        0 => guard(case, "read i16", || {
            let _ = audio_samples_io::read::<_, i16>(path);
        }),
        1 => guard(case, "read I24", || {
            let _ = audio_samples_io::read::<_, I24>(path);
        }),
        2 => guard(case, "read i32", || {
            let _ = audio_samples_io::read::<_, i32>(path);
        }),
        3 => guard(case, "read f64", || {
            let _ = audio_samples_io::read::<_, f64>(path);
        }),
        _ => guard(case, "read u8", || {
            let _ = audio_samples_io::read::<_, u8>(path);
        }),
    }
    guard(case, "open_stream", || {
        if let Ok(mut s) = audio_samples_io::open_stream(path) {
            let len = std::fs::metadata(path).map_or(0, |m| m.len() as usize);
            drive(&mut s, case, len, rng);
        }
    });
}

fn wav_specific(case: &str, path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::traits::{AudioFile, AudioFileRead};
    use audio_samples_io::wav::StreamedWavFile;
    guard(case, "WavFile", || {
        let Ok(f) = audio_samples_io::WavFile::open(path) else {
            return;
        };
        let fmt = f.fmt_chunk();
        let _ = (
            fmt.format_code(),
            fmt.channels(),
            fmt.sample_rate(),
            fmt.block_align(),
            fmt.bits_per_sample(),
        );
        let _ = (
            fmt.actual_sample_type(),
            fmt.subformat(),
            fmt.companding(),
            fmt.validate_format_consistency(),
        );
        let _ = fmt.extended_bytes();
        let _ = f.data().len();
        let _ = f.fact().map(|c| c.map(|c| c.num_samples()));
        let _ = f.list().map(|c| c.map(|c| c.info_metadata()));
        let _ = f.cue().map(|c| c.map(|c| c.cue_points()));
        let _ = f
            .smpl()
            .map(|c| c.map(|c| (c.loops(), c.num_loops(), c.sampler_data_size())));
        let _ = f.bext().map(|c| {
            c.map(|c| {
                (
                    c.description(),
                    c.originator(),
                    c.coding_history(),
                    c.umid().len(),
                    c.loudness_value(),
                    c.max_short_term_loudness(),
                    c.time_reference(),
                )
            })
        });
        let _ = f.specific_info();
        let _ = (f.total_samples(), f.len());
        let _ = f.read::<i32>();
        let _ = f.read::<f32>();
    });
    guard(case, "StreamedWavFile", || {
        if let Ok(mut s) = StreamedWavFile::new(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
            let _ = s.reset();
            let ch = usize::from(s.num_channels()).max(1);
            let mut out = vec![0i16; ch * (1 + rng.below(300))];
            let mut reads = 0;
            while matches!(s.read_interleaved_into(&mut out), Ok(n) if n > 0) && reads < MAX_READS {
                reads += 1;
            }
            let _ = s.reset();
            let _ = s.frames::<f32>().take(10_000).count();
            let _ = s.reset();
            let _ = s.samples::<i16>().take(10_000).count();
            let _ = s.reset();
            if let (Some(w), Some(h)) = (
                NonZeroUsize::new(1 + rng.below(64)),
                NonZeroUsize::new(1 + rng.below(64)),
            ) {
                let _ = s.windows::<f32>(w, h).take(1000).count();
            }
        }
    });
    guard(case, "StreamedWavFile forward only", || {
        if let Ok(mut s) = StreamedWavFile::new_forward_only(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
    guard(case, "open_stream_from", || {
        if let Ok(mut s) =
            audio_samples_io::open_stream_from(Cursor::new(bytes), &audio_samples_io::ReadOptions::default())
        {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
}

fn flac_specific(case: &str, path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::flac::{FlacFile, StreamedFlacFile};
    use audio_samples_io::traits::{AudioFile, AudioFileRead};
    guard(case, "FlacFile", || {
        let Ok(f) = FlacFile::open(path) else {
            return;
        };
        let _ = f.stream_info().sample_type();
        let _ = (f.specific_info(), f.len());
        let _ = f.read::<i32>();
        let _ = f.read::<i16>();
    });
    guard(case, "StreamedFlacFile", || {
        if let Ok(mut s) = StreamedFlacFile::new(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
            let _ = s.seek(0);
            let ch = usize::from(s.num_channels()).max(1);
            let mut out = vec![0i32; ch * (1 + rng.below(5000))];
            let mut reads = 0;
            while matches!(s.read_planar_into(&mut out), Ok(n) if n > 0) && reads < MAX_READS {
                reads += 1;
            }
        }
    });
    guard(case, "StreamedFlacFile without seek index", || {
        if let Ok(s) = StreamedFlacFile::new(Cursor::new(bytes)) {
            let mut s = s.without_seek_index();
            drive(&mut s, case, bytes.len(), rng);
        }
    });
}

fn aiff_specific(case: &str, path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::AiffFile;
    use audio_samples_io::aiff::StreamedAiffFile;
    use audio_samples_io::traits::{AudioFile, AudioFileRead};
    guard(case, "AiffFile", || {
        let Ok(f) = AiffFile::open(path) else {
            return;
        };
        let _ = (f.len(), f.num_frames());
        let _ = f.read::<i32>();
        let _ = f.read::<f64>();
    });
    guard(case, "StreamedAiffFile", || {
        if let Ok(mut s) = StreamedAiffFile::new(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
    guard(case, "StreamedAiffFile forward only", || {
        if let Ok(mut s) = StreamedAiffFile::new_forward_only(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
}

#[cfg(feature = "opus")]
fn opus_specific(case: &str, _path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::traits::AudioFileRead;
    use audio_samples_io::{OpusFile, StreamedOpusFile};
    guard(case, "OpusFile", || {
        if let Ok(f) = OpusFile::from_bytes(bytes.to_vec(), PathBuf::from("x.opus")) {
            let _ = f.read::<f32>();
        }
    });
    guard(case, "StreamedOpusFile", || {
        if let Ok(mut s) = StreamedOpusFile::new(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
}

#[cfg(feature = "mp3")]
fn mp3_specific(case: &str, _path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::{AudioReader, ReadOptions, mp3::StreamedMp3File};
    guard(case, "StreamedMp3File", || {
        if let Ok(mut s) = StreamedMp3File::new(Cursor::new(bytes)) {
            drive(&mut s, case, bytes.len(), rng);
        }
    });
    guard(case, "StreamedMp3File raw", || {
        let opts = ReadOptions::new().gapless(false);
        if let Ok(mut s) = StreamedMp3File::with_options(Cursor::new(bytes), PathBuf::new(), &opts) {
            let _ = s.seek(rng.below(100_000) as u64);
            drive(&mut s, case, bytes.len(), rng);
        }
    });
    guard(case, "mp3 read_from range", || {
        let a = rng.below(5000) as u64;
        let opts = ReadOptions::new().frames(a..a + rng.below(5000) as u64 + 1);
        let _ = audio_samples_io::read_from::<_, i16>(Cursor::new(bytes), &opts);
    });
}

#[cfg(feature = "aac")]
fn aac_specific(case: &str, _path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::{AudioReader, Format, ReadOptions, aac::StreamedAacFile};
    for format in [Format::Mp4, Format::Adts] {
        guard(case, "StreamedAacFile", || {
            let opts = ReadOptions::new().format(format).gapless(rng.below(2) == 0);
            if let Ok(mut s) = StreamedAacFile::with_options(Cursor::new(bytes), PathBuf::new(), &opts) {
                let _ = s.seek(rng.below(100_000) as u64);
                drive(&mut s, case, bytes.len(), rng);
            }
        });
    }
    guard(case, "aac read_from range", || {
        let a = rng.below(5000) as u64;
        let opts = ReadOptions::new().frames(a..a + rng.below(5000) as u64 + 1);
        let _ = audio_samples_io::read_from::<_, i16>(Cursor::new(bytes), &opts);
    });
}

/// The Ogg page CRC (polynomial 0x04C11DB7, not reflected), bit by bit.
#[cfg(feature = "vorbis")]
fn ogg_crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// `bytes` with the CRC of every page whose header and body are still in bounds recomputed, so a
/// corruption reaches the page and packet logic instead of failing the CRC.
#[cfg(feature = "vorbis")]
fn fix_ogg_crcs(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let mut at = 0;
    while at + 27 <= out.len() {
        if &out[at..at + 4] != b"OggS" {
            at += 1;
            continue;
        }
        let nseg = out[at + 26] as usize;
        if at + 27 + nseg > out.len() {
            break;
        }
        let body: usize = out[at + 27..at + 27 + nseg].iter().map(|&v| v as usize).sum();
        let end = at + 27 + nseg + body;
        if end > out.len() {
            break;
        }
        out[at + 22..at + 26].copy_from_slice(&[0; 4]);
        let crc = ogg_crc(&out[at..end]);
        out[at + 22..at + 26].copy_from_slice(&crc.to_le_bytes());
        at = end;
    }
    out
}

#[cfg(feature = "vorbis")]
fn vorbis_specific(case: &str, _path: &Path, bytes: &[u8], rng: &mut Rng) {
    use audio_samples_io::{AudioReader, StreamedVorbisFile};
    // As mutated (most corruptions fail a page CRC), and with the CRCs made valid again, so the
    // corruption reaches the Vorbis headers, packets and granule positions.
    let fixed = fix_ogg_crcs(bytes);
    for (entry, data) in [
        ("StreamedVorbisFile", bytes),
        ("StreamedVorbisFile, CRCs fixed", &fixed[..]),
    ] {
        guard(case, entry, || {
            if let Ok(mut s) = StreamedVorbisFile::new(Cursor::new(data)) {
                let _ = s.info();
                let _ = s.comments().count();
                drive(&mut s, case, data.len(), rng);
            }
        });
    }
    guard(case, "read_from, CRCs fixed", || {
        let _ = audio_samples_io::read_from::<_, f32>(Cursor::new(&fixed[..]), &audio_samples_io::ReadOptions::new());
    });
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

type Specific = fn(&str, &Path, &[u8], &mut Rng);

fn run_case(dir: &Path, seed: &Seed, label: &str, bytes: &[u8], specific: Specific, rng: &mut Rng, id: u64) {
    CASE_ID.store(id, Ordering::Relaxed);
    MAX_ALLOC.store(0, Ordering::Relaxed);
    let path = dir.join(format!("case.{}", seed.ext));
    std::fs::write(&path, bytes).unwrap();
    let case = format!("{} / {label}", seed.name);
    whole_file_reads(&case, &path, rng);
    specific(&case, &path, bytes, rng);
    let max = MAX_ALLOC.load(Ordering::Relaxed);
    if max > ALLOC_LIMIT {
        *lock(current_label()) = case.clone();
        record(|f| &mut f.other, format!("allocation of {} MiB", max >> 20));
    }
    let mut f = lock(findings());
    f.cases += 1;
    if f.cases.is_multiple_of(5000) {
        eprintln!(
            "hostile_input: {} cases, {} panic sites, at {case}",
            f.cases,
            f.panics.len()
        );
    }
}

/// The case being run, read by the watchdog.
fn progress() -> &'static Mutex<(u64, Instant)> {
    static P: OnceLock<Mutex<(u64, Instant)>> = OnceLock::new();
    P.get_or_init(|| Mutex::new((0, Instant::now())))
}

fn all_seeds() -> Vec<(Seed, Specific)> {
    let mut seeds: Vec<(Seed, Specific)> = Vec::new();
    seeds.extend(wav_seeds().into_iter().map(|s| (s, wav_specific as Specific)));
    seeds.extend(flac_seeds().into_iter().map(|s| (s, flac_specific as Specific)));
    seeds.extend(aiff_seeds().into_iter().map(|s| (s, aiff_specific as Specific)));
    #[cfg(feature = "opus")]
    seeds.extend(opus_seeds().into_iter().map(|s| (s, opus_specific as Specific)));
    #[cfg(feature = "mp3")]
    seeds.extend(mp3_seeds().into_iter().map(|s| (s, mp3_specific as Specific)));
    #[cfg(feature = "aac")]
    seeds.extend(aac_seeds().into_iter().map(|s| (s, aac_specific as Specific)));
    #[cfg(feature = "vorbis")]
    seeds.extend(vorbis_seeds().into_iter().map(|s| (s, vorbis_specific as Specific)));
    seeds
}

fn file_fuzz() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng::new(base_seed());
    let mut id = 0u64;
    let filter = std::env::var("ASIO_FUZZ_ONLY").ok();
    for (seed, specific) in all_seeds() {
        if filter.as_ref().is_some_and(|f| !seed.name.contains(f.as_str())) {
            continue;
        }
        for (label, bytes) in mutations(&seed, &mut rng) {
            id += 1;
            *lock(progress()) = (id, Instant::now());
            run_case(dir.path(), &seed, &label, &bytes, specific, &mut rng, id);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Byte-level parsers and kernels
// ---------------------------------------------------------------------------------------------

fn random_input(rng: &mut Rng, base: &[u8]) -> Vec<u8> {
    match rng.below(4) {
        0 => {
            let n = rng.below(400);
            rng.bytes(n)
        },
        1 if !base.is_empty() => base[..rng.below(base.len() + 1)].to_vec(),
        _ if !base.is_empty() => {
            let mut m = base.to_vec();
            for _ in 0..1 + rng.below(6) {
                let at = rng.below(m.len());
                m[at] = rng.byte();
            }
            m
        },
        _ => Vec::new(),
    }
}

fn i32s(rng: &mut Rng, n: usize, bits: u32) -> Vec<i32> {
    (0..n)
        .map(|_| {
            let v = rng.next() as i32;
            if bits >= 32 { v } else { v >> (32 - bits) }
        })
        .collect()
}

fn wav_parsers(rng: &mut Rng, case: &str) {
    use audio_samples_io::wav::fmt::FmtChunk;
    use audio_samples_io::wav::{BextChunk, CueChunk, Ds64, FactChunk, ListChunk, SmplChunk, adpcm};
    let fmts = [fmt_body(1, 2, 8000, 4, 16, &[]), ima_fmt(2), ms_fmt(1), {
        let mut ext = fmt_body(0xFFFE, 2, 8000, 4, 16, &[0u8; 22]);
        ext[24..26].copy_from_slice(&1u16.to_le_bytes());
        ext
    }];
    let pick = rng.below(fmts.len());
    let fmt = random_input(rng, &fmts[pick]);
    guard(case, "FmtChunk", || {
        if let Ok(f) = FmtChunk::from_bytes(&fmt) {
            let _ = (
                f.actual_sample_type(),
                f.subformat(),
                f.companding(),
                f.validate_format_consistency(),
            );
            let _ = (
                f.extended_bytes(),
                f.bytes_per_sample(),
                f.fmt_chunk(),
                f.try_into_extensible(),
            );
            let data = {
                let n = rng.below(2000);
                rng.bytes(n)
            };
            let _ = adpcm::decoded_sample_count(&f, data.len());
            let _ = adpcm::decoded_sample_count(&f, usize::MAX);
            let _ = adpcm::decode(&f, &data);
        }
        let _ = FmtChunk::from_bytes_validated(&fmt);
    });
    let cue = random_input(rng, &cue_body());
    guard(case, "CueChunk", || {
        let _ = CueChunk::from_bytes(&cue).map(|c| (c.num_cue_points(), c.cue_points()));
    });
    let smpl = random_input(rng, &smpl_body());
    guard(case, "SmplChunk", || {
        let _ = SmplChunk::from_bytes(&smpl).map(|c| (c.loops(), c.num_loops(), c.midi_unity_note()));
    });
    let bext = random_input(rng, &bext_body());
    guard(case, "BextChunk", || {
        let _ = BextChunk::from_bytes(&bext).map(|c| {
            (
                c.description(),
                c.originator(),
                c.originator_reference(),
                c.origination_date(),
                c.origination_time(),
                c.time_reference(),
                c.version(),
                c.umid().len(),
                c.loudness_value(),
                c.loudness_range(),
                c.max_true_peak_level(),
                c.max_momentary_loudness(),
                c.max_short_term_loudness(),
                c.coding_history(),
            )
        });
    });
    let list = random_input(rng, &list_info());
    guard(case, "ListChunk", || {
        let _ = ListChunk::from_bytes(&list).map(|c| (c.is_info(), c.info_metadata()));
    });
    let fact = random_input(rng, &[1, 2, 3, 4]);
    guard(case, "FactChunk", || {
        let _ = FactChunk::from_bytes(&fact).map(|c| c.num_samples());
    });
    let ds64_base = {
        let mut v = vec![0u8; 28];
        v.extend_from_slice(b"data");
        v.extend_from_slice(&5u64.to_le_bytes());
        v[24..28].copy_from_slice(&1u32.to_le_bytes());
        v
    };
    let ds64 = random_input(rng, &ds64_base);
    guard(case, "Ds64", || {
        if let Ok(d) = Ds64::from_bytes(&ds64) {
            let id = audio_samples_io::wav::chunks::ChunkID::new(b"data");
            let _ = (d.chunk_size(id), d.resolve(id, u32::MAX));
        }
    });
}

fn flac_parsers(rng: &mut Rng, case: &str, flac_seed: &[u8]) {
    use audio_samples_io::flac::frame::decode_frame;
    use audio_samples_io::flac::lpc;
    use audio_samples_io::flac::metadata::{FlacMetadata, MetadataBlockHeader, Picture};
    use audio_samples_io::flac::rice::{RiceMethod, find_optimal_rice_param};
    use audio_samples_io::flac::{MetadataBlock, SeekTable, StreamInfo, VorbisComment};

    let si = random_input(rng, flac_seed.get(8..42).unwrap_or(&[]));
    guard(case, "StreamInfo", || {
        let _ = StreamInfo::from_bytes(&si).map(|s| (s.sample_type(), s.block_align(), s.byte_rate()));
    });
    let st = random_input(rng, &[0u8; 36]);
    guard(case, "SeekTable", || {
        if let Ok(t) = SeekTable::from_bytes(&st) {
            let _ = (t.validate(rng.next()), t.find_seek_point(rng.next()), t.validate(0));
        }
    });
    let vc = random_input(
        rng,
        &[
            6, 0, 0, 0, b'v', b'e', b'n', b'd', b'o', b'r', 1, 0, 0, 0, 3, 0, 0, 0, b'A', b'=', b'b',
        ],
    );
    guard(case, "VorbisComment", || {
        let _ = VorbisComment::from_bytes(&vc);
    });
    let pic = random_input(rng, &[0u8; 40]);
    guard(case, "Picture", || {
        let _ = Picture::from_bytes(&pic);
    });
    let block = random_input(rng, &[0u8; 64]);
    guard(case, "MetadataBlock", || {
        if block.len() >= 4 {
            let header = MetadataBlockHeader::from_bytes(&[block[0], block[1], block[2], block[3]]);
            let _ = header.total_size();
            let _ = MetadataBlock::parse(&header, &block[4..]);
        }
    });
    let meta = random_input(rng, flac_seed.get(..200).unwrap_or(&[]));
    guard(case, "FlacMetadata", || {
        let off = rng.below(meta.len() + 8);
        let _ = FlacMetadata::parse(&meta, off).map(|m| (m.pictures().len(), m.seek_table().is_some()));
        let _ = FlacMetadata::parse(&meta, 4);
    });
    // A frame from the seed: frames start after the metadata, at the first sync code.
    let frame_start = flac_seed
        .windows(2)
        .skip(42)
        .position(|w| w[0] == 0xFF && w[1] & 0xFE == 0xF8)
        .map(|p| p + 42);
    let frame = random_input(rng, frame_start.and_then(|s| flac_seed.get(s..)).unwrap_or(&[]));
    guard(case, "decode_frame", || {
        let bps = [0u8, 1, 4, 8, 16, 24, 32, 33, 255][rng.below(9)];
        let rate = [0u32, 1, 44100, u32::MAX][rng.below(4)];
        let _ = decode_frame(&frame, rate, bps, rng.byte());
    });
    guard(case, "encode_frame", || {
        use audio_samples_io::flac::frame::{encode_frame, encode_frame_from_channels};
        let channels = rng.below(10) as u8;
        let block = [0u32, 1, 15, 16, 17, 64, 4096][rng.below(7)];
        let n = rng.below(300);
        let bps = [0u8, 1, 4, 8, 16, 24, 32, 33, 255][rng.below(9)];
        let bits = u32::from(bps.clamp(1, 32));
        let samples = i32s(rng, n, bits);
        let rate = [0u32, 1, 44_100, 655_351, u32::MAX][rng.below(5)];
        let lpc = rng.below(40);
        let qlp = rng.below(20) as u8;
        let (lo, hi) = (rng.below(20) as u8, rng.below(20) as u8);
        let _ = encode_frame(
            &samples,
            channels,
            block,
            rate,
            bps,
            rng.next(),
            lpc,
            qlp,
            lo,
            hi,
            rng.below(2) == 0,
            rng.below(2) == 0,
        );
        let lens: Vec<usize> = (0..usize::from(channels))
            .map(|_| if rng.below(4) == 0 { rng.below(80) } else { 40 })
            .collect();
        let owned: Vec<Vec<i32>> = lens.iter().map(|&l| i32s(rng, l, bits)).collect();
        let slices: Vec<&[i32]> = owned.iter().map(Vec::as_slice).collect();
        let _ = encode_frame_from_channels(
            &slices,
            bps,
            rate,
            rng.next(),
            lpc,
            qlp,
            lo,
            hi,
            rng.below(2) == 0,
            rng.below(2) == 0,
        );
    });
    guard(case, "encode_subframe", || {
        use audio_samples_io::flac::subframe::encode_subframe;
        let n = rng.below(300);
        let bps = [0u8, 1, 4, 8, 16, 24, 32, 33, 255][rng.below(9)];
        let samples = i32s(rng, n, u32::from(bps.clamp(1, 32)));
        let args = (
            rng.below(40),
            rng.below(20) as u8,
            rng.below(20) as u8,
            rng.below(20) as u8,
            rng.below(2) == 0,
        );
        let _ = encode_subframe(&samples, bps, args.0, args.1, args.2, args.3, args.4);
    });
    guard(case, "plan_residual_coding", || {
        use audio_samples_io::flac::rice::{find_optimal_partition_order, plan_residual_coding};
        let n = rng.below(300);
        let residuals = i32s(rng, n, 32);
        let block = [0usize, 1, 16, n, n + 1, 4096, usize::MAX][rng.below(7)];
        let order = [0usize, 1, 4, 32, n, usize::MAX][rng.below(6)];
        let method = if rng.below(2) == 0 {
            RiceMethod::Rice
        } else {
            RiceMethod::Rice2
        };
        let (lo, hi) = (rng.below(20) as u8, rng.below(20) as u8);
        let plan = plan_residual_coding(&residuals, block, order, method, lo, hi, rng.below(2) == 0);
        let _ = plan.params_slice().len();
        let _ = find_optimal_partition_order(&residuals, block, order, method, lo, hi, false);
        let _ = find_optimal_rice_param(&residuals, method);
        let _ = audio_samples_io::flac::rice::find_optimal_rice_param_exhaustive(&residuals, method);
    });
    guard(case, "fixed_predictor", || {
        let order = rng.below(8);
        let warm = {
            let n = rng.below(6);
            i32s(rng, n, 24)
        };
        let res = {
            let n = rng.below(64);
            i32s(rng, n, 24)
        };
        let _ = lpc::fixed_predictor_restore(&warm, &res, order);
        let _ = lpc::fixed_predictor_residual(&res, order);
        let _ = lpc::find_best_fixed_order(&res);
    });
    guard(case, "lpc_predictor", || {
        let coeffs = {
            let n = rng.below(40);
            i32s(rng, n, 16)
        };
        let warm = {
            let n = rng.below(40);
            i32s(rng, n, 24)
        };
        let res = {
            let n = rng.below(64);
            i32s(rng, n, 24)
        };
        let shift = (rng.byte() as i8) % 40;
        let _ = lpc::lpc_predictor_restore(&warm, &res, &coeffs, shift);
        let _ = lpc::lpc_predictor_residual(&res, &coeffs, shift);
    });
    guard(case, "lpc analysis", || {
        let samples = {
            let n = rng.below(64);
            i32s(rng, n, 24)
        };
        let order = rng.below(40);
        let r = lpc::autocorrelation(&samples, order);
        let _ = lpc::levinson_durbin(&r, rng.below(40));
        let _ = lpc::compute_lpc_coefficients(&samples, order);
        let coeffs: Vec<f64> = (0..rng.below(40)).map(|_| (rng.next() as i64 as f64) / 1e18).collect();
        let _ = lpc::quantize_lpc_coefficients(&coeffs, rng.below(40) as u8);
        let _ = find_optimal_rice_param(&samples, RiceMethod::Rice);
        let _ = lpc::find_best_lpc_order(&samples, rng.below(40), rng.below(20) as u8, rng.below(2) == 0);
    });
}

fn aiff_parsers(rng: &mut Rng, case: &str) {
    let mut b = [0u8; 10];
    for x in &mut b {
        *x = rng.byte();
    }
    guard(case, "decode_extended", || {
        let _ = audio_samples_io::aiff::decode_extended(&b);
        let _ = audio_samples_io::aiff::encode_extended(f64::from_bits(rng.next()));
    });
}

fn parser_fuzz() {
    let mut rng = Rng::new(base_seed() ^ 0xABCD);
    let flac_seed = flac_seeds().into_iter().next().map(|s| s.bytes).unwrap_or_default();
    for i in 0..(20_000 * scale()) {
        let case = format!("parsers {i}");
        *lock(progress()) = (u64::MAX - i as u64, Instant::now());
        MAX_ALLOC.store(0, Ordering::Relaxed);
        wav_parsers(&mut rng, &case);
        flac_parsers(&mut rng, &case, &flac_seed);
        aiff_parsers(&mut rng, &case);
        if MAX_ALLOC.load(Ordering::Relaxed) > ALLOC_LIMIT {
            *lock(current_label()) = case;
            record(
                |f| &mut f.other,
                format!("allocation of {} MiB", MAX_ALLOC.load(Ordering::Relaxed) >> 20),
            );
        }
        lock(findings()).cases += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// Writers
// ---------------------------------------------------------------------------------------------

fn writer_fuzz() {
    use audio_samples_io::Format;
    let mut rng = Rng::new(base_seed() ^ 0x7777);
    let formats = [Format::Wav, Format::Flac, Format::Aiff];
    for i in 0..(300 * scale()) {
        let case = format!("writers {i}");
        *lock(progress()) = (u64::MAX / 2 - i as u64, Instant::now());
        let channels = [1usize, 2, 3, 8, 9, 255, 256][rng.below(7)];
        let frames = [1usize, 2, 15, 16, 17, 4095, 4097][rng.below(7)];
        let frames = if channels > 9 { frames.min(64) } else { frames };
        let rate = [
            1u32,
            7999,
            8000,
            44100,
            192_000,
            655_350,
            1_048_575,
            1_048_576,
            u32::MAX,
        ][rng.below(9)];
        let samples: Vec<i32> = (0..channels * frames)
            .map(|_| match rng.below(4) {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => 0,
                _ => rng.next() as i32,
            })
            .collect();
        let Ok(audio) = (if channels == 1 {
            AudioSamples::new_mono(ndarray::Array1::from(samples), NonZeroU32::new(rate).unwrap())
        } else {
            AudioSamples::new_multi_channel(
                ndarray::Array2::from_shape_vec((channels, frames), samples).unwrap(),
                NonZeroU32::new(rate).unwrap(),
            )
        }) else {
            continue;
        };
        for &format in &formats {
            guard(&case, &format!("write {format:?} i32"), || {
                let _ = audio_samples_io::write_to(
                    Cursor::new(Vec::new()),
                    &audio,
                    &audio_samples_io::WriteOptions::new().format(format),
                );
            });
            guard(&case, &format!("write {format:?} i16"), || {
                let _ = audio_samples_io::write_to(
                    Cursor::new(Vec::new()),
                    &audio.to_format::<i16>(),
                    &audio_samples_io::WriteOptions::new().format(format),
                );
            });
            guard(&case, &format!("write {format:?} f32"), || {
                let _ = audio_samples_io::write_to(
                    Cursor::new(Vec::new()),
                    &audio.to_format::<f32>(),
                    &audio_samples_io::WriteOptions::new().format(format),
                );
            });
            guard(&case, &format!("write {format:?} I24"), || {
                let _ = audio_samples_io::write_to(
                    Cursor::new(Vec::new()),
                    &audio.to_format::<I24>(),
                    &audio_samples_io::WriteOptions::new().format(format),
                );
            });
        }
        #[cfg(feature = "opus")]
        guard(&case, "write opus", || {
            let bitrate = [0u32, 1, 500, 64_000, u32::MAX][rng.below(5)];
            let _ = audio_samples_io::write_opus(Cursor::new(Vec::new()), &audio.to_format::<f32>(), bitrate);
        });
        #[cfg(feature = "mp3")]
        guard(&case, "write mp3", || {
            use audio_samples_io::{Bitrate, Format, WriteOptions};
            let bitrate = [
                Bitrate::Constant(0),
                Bitrate::Constant(u32::MAX),
                Bitrate::Average(1),
                Bitrate::Quality(f32::NAN),
                Bitrate::Quality(-1.0),
                Bitrate::Constant(128_000),
            ][rng.below(6)];
            let opts = WriteOptions::new()
                .format(Format::Mp3)
                .bitrate(bitrate)
                .complexity([0u8, 10, 11, 255][rng.below(4)]);
            let _ = audio_samples_io::write_to(Cursor::new(Vec::new()), &audio.to_format::<f32>(), &opts);
            let _ = audio_samples_io::write_to(
                Cursor::new(Vec::new()),
                &audio.to_format::<i16>(),
                &WriteOptions::new().format(Format::Mp3),
            );
        });
        #[cfg(feature = "aac")]
        guard(&case, "write aac", || {
            use audio_samples_io::{Bitrate, Format, WriteOptions};
            let bitrate = [
                Bitrate::Constant(0),
                Bitrate::Constant(u32::MAX),
                Bitrate::Average(1),
                Bitrate::Quality(f32::NAN),
                Bitrate::Quality(1.0),
                Bitrate::Constant(96_000),
            ][rng.below(6)];
            for format in [Format::Mp4, Format::Adts] {
                let opts = WriteOptions::new().format(format);
                let _ = audio_samples_io::write_to(Vec::new(), &audio.to_format::<f64>(), &opts);
                let opts = opts.bitrate(bitrate);
                let _ = audio_samples_io::write_to(Vec::new(), &audio.to_format::<f32>(), &opts);
            }
        });
        guard(&case, "write wav options", || {
            let opts = audio_samples_io::WriteOptions::new().buffer_bytes([0, 1, 3, 4096][rng.below(4)]);
            let dir = std::env::temp_dir().join(format!("asio_hostile_{}.wav", std::process::id()));
            let _ = audio_samples_io::write_with(&dir, &audio, &opts);
            let _ =
                audio_samples_io::write_with(&dir, &audio, &opts.clone().encoding(audio_samples_io::Encoding::Pcm8));
            let _ = audio_samples_io::write_with(&dir, &audio, &opts.encoding(audio_samples_io::Encoding::Pcm24));
            let _ = std::fs::remove_file(&dir);
        });
        lock(findings()).cases += 1;
    }
}

// ---------------------------------------------------------------------------------------------

#[test]
fn readers_survive_hostile_input() {
    install_hook();
    if let Some(limit) = std::env::var("ASIO_FUZZ_REFUSE").ok().and_then(|s| s.parse().ok()) {
        ALLOC_REFUSE.store(limit, Ordering::Relaxed);
    }
    let start = Instant::now();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            parser_fuzz();
            writer_fuzz();
            file_fuzz();
            let _ = done_tx.send(());
        })
        .unwrap();
    // The watchdog: a case that takes longer than the limit is a hang.
    let hang = loop {
        match done_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break None,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let (id, since) = *lock(progress());
                if since.elapsed() > CASE_TIME_LIMIT {
                    break Some((id, lock(current_label()).clone()));
                }
            },
        }
    };
    if hang.is_none() {
        let _ = worker.join();
    }
    let f = lock(findings());
    let mut report = format!(
        "{} cases, {} guarded calls in {:.1} s\n",
        f.cases,
        f.calls,
        start.elapsed().as_secs_f64()
    );
    for (what, (count, first)) in f.panics.iter() {
        report.push_str(&format!("PANIC x{count} {what}\n    first: {first}\n"));
    }
    for (what, (count, first)) in f.other.iter() {
        report.push_str(&format!("BOUND x{count} {what}\n    first: {first}\n"));
    }
    if let Some((id, label)) = &hang {
        report.push_str(&format!("HANG case {id}: {label}\n"));
    }
    eprintln!("{report}");
    assert!(f.panics.is_empty() && f.other.is_empty() && hang.is_none(), "{report}");
}

/// The parallel FLAC decoder splits the stream at frame headers and trusts the first sample each
/// header names only after checking it lies inside the output and after the range before. Frames
/// whose numbers point past the end of the stream are decoded in sequence instead, which ignores
/// the numbers, and give the same samples as the file before they were changed.
#[test]
fn parallel_flac_decode_ignores_frame_numbers_outside_the_stream() {
    use audio_samples_io::flac::crc::{Crc8, Crc16};
    use audio_samples_io::flac::frame::decode_frame;
    use audio_samples_io::flac::{CompressionLevel, write_flac};

    // Noise barely compresses: 600 000 samples give some 1.2 MB of frames, enough for the
    // stream to be divided between several threads.
    let samples: Vec<i16> = noise(1_200_000, 11)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| i16::from_le_bytes(p))
        .collect();
    let audio = AudioSamples::new_mono(ndarray::Array1::from(samples), NonZeroU32::new(44_100).unwrap()).unwrap();
    let mut bytes = Vec::new();
    write_flac(&mut bytes, &audio, CompressionLevel::FASTEST).unwrap();

    // Rebuild the stream with every frame after the first third numbered past its end, in
    // increasing order, with both CRCs recomputed so the frames stay valid.
    let mut out = bytes[..42].to_vec();
    let mut at = 42;
    let mut forged = 0;
    let third = bytes.len() / 3;
    while at < bytes.len() {
        let (_, used) = decode_frame(&bytes[at..], 44_100, 16, 1).unwrap();
        let frame = &bytes[at..at + used];
        if at < third {
            out.extend_from_slice(frame);
        } else {
            let variable = frame[1] & 1 == 1;
            let (number, len) = utf8_number(&frame[4..]);
            let new_number = if variable { number + 10_000_000 } else { number + 1000 };
            let extra = match frame[2] >> 4 {
                6 => 1,
                7 => 2,
                _ => 0,
            } + match frame[2] & 0x0F {
                12 => 1,
                13 | 14 => 2,
                _ => 0,
            };
            let mut header = frame[..4].to_vec();
            header.extend_from_slice(&utf8_encode(new_number));
            header.extend_from_slice(&frame[4 + len..4 + len + extra]);
            header.push(Crc8::compute(&header));
            let mut rebuilt = header;
            rebuilt.extend_from_slice(&frame[4 + len + extra + 1..used - 2]);
            let crc16 = Crc16::compute(&rebuilt);
            rebuilt.extend_from_slice(&crc16.to_be_bytes());
            out.extend_from_slice(&rebuilt);
            forged += 1;
        }
        at += used;
    }
    assert!(forged > 10);
    let bytes = out;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("forged.flac");
    std::fs::write(&path, &bytes).unwrap();
    let read: AudioSamples<'static, i16> = audio_samples_io::read(&path).unwrap();
    assert_eq!(read.as_slice().unwrap(), audio.as_slice().unwrap());
}

/// A FLAC UTF-8 coded number and the bytes it takes.
fn utf8_number(b: &[u8]) -> (u64, usize) {
    let len = b[0].leading_ones().max(1) as usize;
    let first = if len == 1 {
        u64::from(b[0])
    } else {
        u64::from(b[0] & (0x7F >> len))
    };
    let value = b[1..len].iter().fold(first, |v, &c| (v << 6) | u64::from(c & 0x3F));
    (value, len)
}

/// `value` as a FLAC UTF-8 coded number.
fn utf8_encode(value: u64) -> Vec<u8> {
    if value < 0x80 {
        return vec![value as u8];
    }
    let len = (2..=7).find(|&n| value < 1u64 << (5 * n + 1)).unwrap();
    let mut out = vec![0u8; len];
    let mut v = value;
    for byte in out[1..].iter_mut().rev() {
        *byte = 0x80 | (v & 0x3F) as u8;
        v >>= 6;
    }
    out[0] = (0xFF00u16 >> len) as u8 | v as u8;
    out
}

//! Ogg Vorbis, through the `ruvorbis` codec.
//!
//! [`StreamedVorbisFile`] reads a stream with exact lengths and sample-exact seeks;
//! [`StreamedVorbisWriter`] and [`write_vorbis`] write one. The top-level functions
//! ([`read`](crate::read), [`write_with`](crate::write_with) with [`Codec::Vorbis`](crate::Codec)
//! and the rest) use them.
//!
//! # Lengths
//!
//! Reads are gapless: the encoder's lead-in and padding are removed using the granule positions
//! of the first and last pages, as libvorbis and ffmpeg do, so the length is exact and a file
//! written from `n` frames reads back as `n` frames. [`info`](crate::info) gives the length from
//! the last page without decoding.
//!
//! # Sample type and channels
//!
//! Vorbis decodes to `f32`; reads as another type convert each sample. Channels come out in
//! WAVE order with their [`ChannelLayout`] for 1 to 8 channels; files with
//! more channels keep their stored order and have no layout. Writing takes WAVE order and stores
//! Vorbis order.
//!
//! # Writing
//!
//! The rate is [`Bitrate`]: `Quality(q)` maps 0 to 1 onto Vorbis quality -1 to
//! 10 (`oggenc -q`), `Average(b)` targets `b` bits per second, and `Constant(b)` targets `b`
//! with `b` as a hard ceiling. Without a bit rate the encoder's default, quality 5 (about
//! 160 kb/s for stereo music), is used. Any sample rate and 1 to 255 channels are accepted. The
//! comment header holds the vendor string `ruvorbis` and no comments.

mod stream;
pub mod streaming;
pub mod writer;

use std::io::{Read, Seek, Write};

use audio_samples::{AudioSamples, traits::StandardSample};
use ruvorbis::{EncoderOptions, RateControl};

pub(crate) use stream::VorbisStream;
pub use streaming::StreamedVorbisFile;
pub use writer::StreamedVorbisWriter;

use crate::error::{Error, Result};
use crate::options::{Bitrate, WriteOptions};
use crate::{AudioInfo, ChannelLayout, Codec, Format, FormatDetails, ValidatedSampleType, VorbisDetails};

/// The [`AudioInfo`] of an open stream.
pub(crate) fn audio_info<R: Read + Seek>(stream: &VorbisStream<R>) -> Result<AudioInfo> {
    let headers = stream.headers();
    let ident = &headers.ident;
    let channels = std::num::NonZeroU32::new(u32::from(ident.channels))
        .ok_or_else(|| Error::malformed(Some(Format::Ogg), "Vorbis stream with no channels"))?;
    let sample_rate = std::num::NonZeroU32::new(ident.sample_rate)
        .ok_or_else(|| Error::malformed(Some(Format::Ogg), "Vorbis stream at 0 Hz"))?;
    let frames = stream.total_frames();
    let positive = |b: i32| u32::try_from(b).ok().filter(|&b| b > 0);
    // The average over the whole stream, where it has a length; else the nominal rate.
    let bitrate = if frames > 0 {
        let seconds = frames as f64 / f64::from(sample_rate.get());
        Some((stream.source_len() as f64 * 8.0 / seconds).round() as u32)
    } else {
        positive(ident.bitrate_nominal)
    };
    Ok(AudioInfo {
        format: Format::Ogg,
        codec: Codec::Vorbis,
        sample_rate,
        channels,
        channel_layout: ChannelLayout::default_for(channels.get()),
        frames: Some(frames),
        sample_type: ValidatedSampleType::F32,
        bits_per_sample: None,
        bitrate,
        details: FormatDetails::Vorbis(VorbisDetails {
            vendor: headers.comments.vendor_str().map(str::to_owned).unwrap_or_default(),
            nominal_bitrate: positive(ident.bitrate_nominal),
            maximum_bitrate: positive(ident.bitrate_maximum),
            minimum_bitrate: positive(ident.bitrate_minimum),
            block_sizes: (ident.block_sizes[0], ident.block_sizes[1]),
            links: u32::try_from(stream.links().len()).unwrap_or(u32::MAX),
        }),
    })
}

/// Compressed bytes per decoding thread: a file smaller than twice this decodes on one thread,
/// where starting threads would cost more than they save.
const MIN_BYTES_PER_THREAD: usize = 256 * 1024;

/// The whole stream in `data` as samples of type `T`.
///
/// Large files decode on several threads: the frames are split into ranges, and each thread
/// seeks to the start of its range on its own decoder (which decodes from two long blocks
/// earlier) and decodes straight into its part of the output. A seek gives the same samples as a
/// decode from the start, so the result is identical to a decode on one thread.
pub(crate) fn read_all<T>(data: &[u8]) -> Result<AudioSamples<'static, T>>
where
    T: StandardSample + 'static,
{
    let mut stream = VorbisStream::open(std::io::Cursor::new(data))?;
    let channels = stream.channels();
    let frames = usize::try_from(stream.total_frames())
        .map_err(|_| Error::malformed(Some(Format::Ogg), "the stream is too long for memory"))?;
    let (Some(nframes), Some(nchannels), Some(rate)) = (
        std::num::NonZeroUsize::new(frames),
        std::num::NonZeroU32::new(u32::try_from(channels).unwrap_or(0)),
        std::num::NonZeroU32::new(stream.sample_rate()),
    ) else {
        return Err(Error::invalid_input("the stream holds no frames"));
    };
    let mut audio = if channels == 1 {
        AudioSamples::<T>::zeros_mono(nframes, rate)
    } else {
        AudioSamples::<T>::zeros_multi(nchannels, nframes, rate)
    };
    let planar = audio
        .as_slice_mut()
        .ok_or_else(|| Error::invalid_input("output buffer is not contiguous"))?;
    let permit = crate::fastio::ThreadsPermit::try_acquire();
    let threads = permit.threads(
        crate::fastio::decode_threads()
            .min(data.len() / MIN_BYTES_PER_THREAD)
            .max(1),
    );
    let parallel_ok = threads > 1 && read_parallel(&stream, data, planar, frames, threads);
    drop(permit);
    if !parallel_ok {
        // One thread, or a damaged file a thread could not decode all of: decode in order,
        // keeping what decodes.
        stream.seek(0)?;
        let got = stream.read_planar(planar)?;
        if got < frames {
            let got = std::num::NonZeroUsize::new(got)
                .ok_or_else(|| Error::malformed(Some(Format::Ogg), "no audio packet decodes"))?;
            audio.resize_frames(got, T::default())?;
        }
    }
    Ok(audio)
}

/// Decodes `frames` frames of `stream` into `planar` on `threads` threads. False if any thread
/// failed to decode its whole range.
fn read_parallel<T>(
    stream: &VorbisStream<std::io::Cursor<&[u8]>>,
    data: &[u8],
    planar: &mut [T],
    frames: usize,
    threads: usize,
) -> bool
where
    T: StandardSample,
{
    let bounds: Vec<usize> = (0..=threads).map(|k| frames * k / threads).collect();
    let mut work: Vec<Vec<&mut [T]>> = (0..threads).map(|_| Vec::new()).collect();
    for channel in planar.chunks_exact_mut(frames) {
        let mut rest = channel;
        for (k, w) in work.iter_mut().enumerate() {
            let len = bounds.get(k + 1).zip(bounds.get(k)).map_or(0, |(e, s)| e - s);
            let (part, tail) = rest.split_at_mut(len.min(rest.len()));
            w.push(part);
            rest = tail;
        }
    }
    let cells: Vec<std::sync::Mutex<Option<Vec<&mut [T]>>>> =
        work.into_iter().map(|w| std::sync::Mutex::new(Some(w))).collect();
    crate::fastio::run_on_threads(threads, |k| {
        let Some(mut outs) = cells.get(k).and_then(|c| c.lock().ok()).and_then(|mut g| g.take()) else {
            return false;
        };
        let (Some(&start), Some(&end)) = (bounds.get(k), bounds.get(k + 1)) else {
            return false;
        };
        let mut decode = || -> Result<bool> {
            let mut worker = stream.reopen(std::io::Cursor::new(data))?;
            worker.seek(start as u64)?;
            Ok(worker.read_channels(&mut outs)? == end - start)
        };
        decode().unwrap_or(false)
    })
}

/// Encoder options for `opts`.
pub(crate) fn encoder_options(opts: &WriteOptions) -> Result<EncoderOptions> {
    let rate = match opts.get_bitrate() {
        None => EncoderOptions::default().rate,
        Some(Bitrate::Quality(q)) => {
            if !(0.0..=1.0).contains(&q) {
                return Err(Error::invalid_input(format!("quality {q} is not in 0 to 1")));
            }
            RateControl::Quality(-1.0 + 11.0 * q)
        },
        Some(Bitrate::Average(b)) => RateControl::Bitrate {
            average: b,
            maximum: None,
        },
        Some(Bitrate::Constant(b)) => RateControl::Bitrate {
            average: b,
            maximum: Some(b),
        },
    };
    let complexity = match opts.get_complexity() {
        None => EncoderOptions::default().complexity,
        Some(c @ 0..=10) => c,
        Some(c) => return Err(Error::invalid_input(format!("complexity {c} is not in 0 to 10"))),
    };
    Ok(EncoderOptions {
        rate,
        complexity,
        ..EncoderOptions::default()
    })
}

/// Frames encoded per call of the encoder by [`write_vorbis`].
const BLOCK_FRAMES: usize = 1 << 16;

/// Writes `audio` to `writer` as an Ogg Vorbis stream, with the encoder settings in `opts` (its
/// bit rate and complexity).
///
/// A read of the stream gives back exactly `audio`'s number of frames, at its rate.
///
/// # Errors
///
/// A bit rate option out of range, more than 255 channels, or an I/O error.
pub fn write_vorbis<T, W>(writer: W, audio: &AudioSamples<'_, T>, opts: &WriteOptions) -> Result<()>
where
    T: StandardSample + 'static,
    W: Write,
{
    let channels = u16::try_from(audio.num_channels().get())
        .map_err(|_| Error::unsupported(Some(Format::Ogg), "Vorbis stores at most 255 channels"))?;
    let mut w =
        StreamedVorbisWriter::with_options(writer, channels, audio.sample_rate().get(), encoder_options(opts)?)?;
    let view = crate::types::channel_frame_view(audio);
    let frames = view.ncols();
    let mut start = 0;
    while start < frames {
        let end = (start + BLOCK_FRAMES).min(frames);
        w.encode_view(view.slice(ndarray::s![.., start..end]))?;
        start = end;
    }
    crate::AudioWriter::finish(w)?;
    Ok(())
}

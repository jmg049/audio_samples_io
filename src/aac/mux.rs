#![deny(clippy::indexing_slicing)]
//! Writing an AAC track as an MP4 file (ISO/IEC 14496-12 and 14496-14).
//!
//! The track counts in samples, as does the movie, so the edit list states the encoder delay and
//! the exact length.

use super::UNIT_FRAMES;

/// Access units in each chunk: about three quarters of a second at 44.1 kHz.
const UNITS_PER_CHUNK: usize = 32;

/// The file type box: an M4A file that any MPEG-4 reader can open.
pub(super) const FTYP: &[u8; 28] = b"\0\0\0\x1cftypM4A \0\0\x02\0M4A isomiso2";

/// A finished track.
#[derive(Debug)]
pub(super) struct Track<'a> {
    /// The `AudioSpecificConfig`.
    pub(super) config: &'a [u8],
    pub(super) rate: u32,
    pub(super) channels: u16,
    /// The length of each access unit, in the order they lie in the file, one after another.
    pub(super) sizes: &'a [u32],
    /// Samples per channel the encoder put before the audio, and samples of audio.
    pub(super) delay: u64,
    pub(super) frames: u64,
}

/// The 16 bytes before `len` bytes of access units: an empty box and the `mdat` header, or one
/// `mdat` header with a 64-bit size.
pub(super) fn mdat_header(len: u64) -> [u8; 16] {
    let mut out = *b"\0\0\0\x08free\0\0\0\0mdat";
    let (first, second) = out.split_at_mut(8);
    if let Ok(size) = u32::try_from(len + 8) {
        for (d, s) in second.iter_mut().zip(size.to_be_bytes()) {
            *d = s;
        }
    } else {
        first.copy_from_slice(b"\0\0\0\x01mdat");
        second.copy_from_slice(&(len + 16).to_be_bytes());
    }
    out
}

/// Appends a box of type `kind` whose contents `body` appends.
fn put(out: &mut Vec<u8>, kind: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let at = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    body(out);
    let len = (out.len() - at) as u32;
    if let Some(size) = out.get_mut(at..at + 4) {
        size.copy_from_slice(&len.to_be_bytes());
    }
}

/// [`put`] for a box that starts with a version and flags.
fn put_full(out: &mut Vec<u8>, kind: &[u8; 4], version: u8, flags: u8, body: impl FnOnce(&mut Vec<u8>)) {
    put(out, kind, |b| {
        b.extend_from_slice(&[version, 0, 0, flags]);
        body(b);
    });
}

fn be32(out: &mut Vec<u8>, values: &[u32]) {
    for v in values {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

/// A count in 64 bits for version 1 of a box, 32 for version 0.
fn sized(out: &mut Vec<u8>, version: u8, value: u64) {
    if version == 1 {
        out.extend_from_slice(&value.to_be_bytes());
    } else {
        be32(out, &[value as u32]);
    }
}

/// Creation and modification times, not stated.
fn times(out: &mut Vec<u8>, version: u8) {
    sized(out, version, 0);
    sized(out, version, 0);
}

/// The identity matrix of `mvhd` and `tkhd`.
const MATRIX: [u32; 9] = [0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000];

impl Track<'_> {
    /// Samples per channel the access units decode to.
    fn decoded(&self) -> u64 {
        self.sizes.len() as u64 * UNIT_FRAMES as u64
    }

    /// The `moov` box for access units that start `data` bytes into the file, or that follow the
    /// box and `data` more bytes when `before_data` is set.
    pub(super) fn moov(&self, data: u64, before_data: bool) -> Vec<u8> {
        let bytes: u64 = self.sizes.iter().map(|&n| u64::from(n)).sum();
        // The box is far smaller than the 4 GiB a 32-bit offset has to spare here.
        let wide = data.saturating_add(bytes) > u64::from(u32::MAX) - (1 << 28);
        let moov = self.build(data, wide);
        if before_data {
            // The box's length does not depend on the offsets in it.
            let len = moov.len() as u64;
            self.build(data + len, wide)
        } else {
            moov
        }
    }

    fn build(&self, data: u64, wide: bool) -> Vec<u8> {
        let end = (self.delay + self.frames).min(self.decoded());
        let version = u8::from(u32::try_from(self.decoded()).is_err());
        let mut out = Vec::with_capacity(1024 + self.sizes.len() * 5);
        put(&mut out, b"moov", |b| {
            put_full(b, b"mvhd", version, 0, |b| {
                times(b, version);
                be32(b, &[self.rate]);
                sized(b, version, self.frames);
                // Normal speed, full volume.
                be32(b, &[0x1_0000, 0x0100_0000, 0, 0]);
                be32(b, &MATRIX);
                be32(b, &[0; 6]);
                // The next free track number.
                be32(b, &[2]);
            });
            put(b, b"trak", |b| {
                // Enabled, in the movie and in its preview.
                put_full(b, b"tkhd", version, 7, |b| {
                    times(b, version);
                    be32(b, &[1, 0]);
                    sized(b, version, self.frames);
                    // Layer 0, alternate group 0, full volume.
                    be32(b, &[0, 0, 0, 0x0100_0000]);
                    be32(b, &MATRIX);
                    be32(b, &[0, 0]);
                });
                put(b, b"edts", |b| {
                    put_full(b, b"elst", version, 0, |b| {
                        be32(b, &[1]);
                        sized(b, version, self.frames);
                        sized(b, version, self.delay);
                        be32(b, &[0x1_0000]);
                    });
                });
                put(b, b"mdia", |b| {
                    put_full(b, b"mdhd", version, 0, |b| {
                        times(b, version);
                        be32(b, &[self.rate]);
                        sized(b, version, end);
                        // Language "und".
                        be32(b, &[0x55C4_0000]);
                    });
                    put_full(b, b"hdlr", 0, 0, |b| {
                        b.extend_from_slice(b"\0\0\0\0soun\0\0\0\0\0\0\0\0\0\0\0\0SoundHandler\0");
                    });
                    put(b, b"minf", |b| {
                        put_full(b, b"smhd", 0, 0, |b| be32(b, &[0]));
                        put(b, b"dinf", |b| {
                            put_full(b, b"dref", 0, 0, |b| {
                                be32(b, &[1]);
                                // The audio is in this file.
                                put_full(b, b"url ", 0, 1, |_| {});
                            });
                        });
                        put(b, b"stbl", |b| self.sample_table(b, data, wide, end));
                    });
                });
            });
        });
        out
    }

    fn sample_table(&self, b: &mut Vec<u8>, data: u64, wide: bool, end: u64) {
        put_full(b, b"stsd", 0, 0, |b| {
            be32(b, &[1]);
            put(b, b"mp4a", |b| {
                be32(b, &[0, 1, 0, 0]);
                b.extend_from_slice(&self.channels.to_be_bytes());
                // 16 bits, and the rate in 16.16 where it fits; the configuration states it too.
                b.extend_from_slice(&[0, 16, 0, 0, 0, 0]);
                be32(b, &[u16::try_from(self.rate).map_or(0, |r| u32::from(r) << 16)]);
                put_full(b, b"esds", 0, 0, |b| self.descriptors(b));
            });
        });
        let units = self.sizes.len();
        put_full(b, b"stts", 0, 0, |b| {
            // Every unit lasts 1024 samples, except the last one that holds audio, which ends with
            // it, and any after that.
            let unit = UNIT_FRAMES as u64;
            let (whole, last) = (end / unit, end % unit);
            let mut runs = vec![(whole, unit), (u64::from(last > 0), last)];
            runs.push((units as u64 - whole - u64::from(last > 0), 0));
            runs.retain(|&(n, _)| n > 0);
            be32(b, &[runs.len() as u32]);
            for (n, ticks) in runs {
                be32(b, &[n as u32, ticks as u32]);
            }
        });
        let (chunks, rest) = (units / UNITS_PER_CHUNK, units % UNITS_PER_CHUNK);
        put_full(b, b"stsc", 0, 0, |b| {
            let mut runs = vec![(1, UNITS_PER_CHUNK, chunks), (chunks + 1, rest, rest)];
            runs.retain(|&(_, _, used)| used > 0);
            be32(b, &[runs.len() as u32]);
            for (first, n, _) in runs {
                be32(b, &[first as u32, n as u32, 1]);
            }
        });
        put_full(b, b"stsz", 0, 0, |b| {
            be32(b, &[0, units as u32]);
            be32(b, self.sizes);
        });
        put_full(b, if wide { b"co64" } else { b"stco" }, 0, 0, |b| {
            be32(b, &[units.div_ceil(UNITS_PER_CHUNK) as u32]);
            let mut at = data;
            for chunk in self.sizes.chunks(UNITS_PER_CHUNK) {
                sized(b, u8::from(wide), at);
                at += chunk.iter().map(|&n| u64::from(n)).sum::<u64>();
            }
        });
        // Decoding from any unit needs the one before it.
        put_full(b, b"sgpd", 1, 0, |b| {
            b.extend_from_slice(b"roll\0\0\0\x02\0\0\0\x01\xFF\xFF");
        });
        put_full(b, b"sbgp", 0, 0, |b| {
            b.extend_from_slice(b"roll");
            be32(b, &[1, units as u32, 1]);
        });
    }

    /// The elementary stream descriptor: the codec, its bit rates and its configuration.
    fn descriptors(&self, b: &mut Vec<u8>) {
        let bytes: u64 = self.sizes.iter().map(|&n| u64::from(n)).sum();
        let rate = |bytes: u64, units: u64| {
            let bits = bytes * 8 * u64::from(self.rate) / (units.max(1) * UNIT_FRAMES as u64);
            u32::try_from(bits).unwrap_or(u32::MAX)
        };
        let largest = self.sizes.iter().copied().max().unwrap_or(0);
        // The highest rate over any second.
        let second = (self.rate as usize).div_ceil(UNIT_FRAMES);
        let peak = self
            .sizes
            .chunks(second)
            .filter(|c| c.len() == second)
            .map(|c| rate(c.iter().map(|&n| u64::from(n)).sum(), second as u64))
            .max();
        let average = rate(bytes, self.sizes.len() as u64);
        let asc = self.config.len() as u8;
        // Tag and length of each descriptor, outermost first; the lengths are below 128.
        b.extend_from_slice(&[3, 3 + 2 + 13 + 2 + asc + 3, 0, 1, 0]);
        // MPEG-4 audio, an audio stream.
        b.extend_from_slice(&[4, 13 + 2 + asc, 0x40, 0x15]);
        let [_, size @ ..] = largest.to_be_bytes();
        b.extend_from_slice(&size);
        be32(b, &[peak.unwrap_or(average).max(average), average]);
        b.extend_from_slice(&[5, asc]);
        b.extend_from_slice(self.config);
        b.extend_from_slice(&[6, 1, 2]);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Seek, SeekFrom, Write};

    use super::*;

    #[test]
    fn the_demuxer_reads_back_every_unit() {
        let config = ruaac::AudioSpecificConfig::lc(48_000, 2).unwrap();
        for units in [1usize, 31, 32, 33, 64, 100] {
            let sizes: Vec<u32> = (0..units as u32).map(|i| 100 + i * 7 % 50).collect();
            let frames = units as u64 * 1024 - 1024 * u64::from(units > 1) - 300;
            let delay = if units > 1 { 1024 } else { 0 };
            let total: u32 = sizes.iter().sum();
            let track = Track {
                config: &config.to_bytes(),
                rate: 48_000,
                channels: 2,
                sizes: &sizes,
                delay,
                frames,
            };
            let mut file = FTYP.to_vec();
            file.extend(track.moov(28 + 16, true));
            file.extend(mdat_header(u64::from(total)));
            let data = file.len() as u64;
            file.resize(file.len() + total as usize, 0);
            let read = super::super::demux::read_track(&mut Cursor::new(&file)).unwrap();
            let mut at = data;
            for (unit, &len) in read.units.iter().zip(&sizes) {
                assert_eq!((unit.offset, unit.len), (at, len));
                at += u64::from(len);
            }
            assert_eq!(read.units.len(), units);
            assert_eq!(read.audio_range(48_000, 1024), (Some(delay), Some(frames)));
            assert_eq!(read.config.sample_rate(), 48_000);
        }
    }

    #[test]
    fn files_over_4_gib_use_wide_offsets() {
        let config = ruaac::AudioSpecificConfig::lc(48_000, 2).unwrap();
        // 96 units of 48 MB: sizes no encoder writes, for a file that is all hole.
        let sizes = vec![48_000_000u32; 96];
        let total = 48_000_000u64 * 96;
        let track = Track {
            config: &config.to_bytes(),
            rate: 48_000,
            channels: 2,
            sizes: &sizes,
            delay: 1024,
            frames: 90_000,
        };
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(FTYP).unwrap();
        file.write_all(&mdat_header(total)).unwrap();
        file.seek(SeekFrom::Start(44 + total)).unwrap();
        file.write_all(&track.moov(44, false)).unwrap();
        file.rewind().unwrap();
        let read = super::super::demux::read_track(&mut file).unwrap();
        assert_eq!(read.units.len(), 96);
        assert_eq!(read.units.last().map(|u| u.offset), Some(44 + total - 48_000_000));
    }
}

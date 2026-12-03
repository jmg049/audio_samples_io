//! LIST/INFO tags and cue points written by the streamed WAV writers.
#![cfg(feature = "wav")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on a failed check"
)]

use std::io::Cursor;

use audio_samples::{AudioSamples, sample_rate};
use audio_samples_io::{
    OpenOptions,
    traits::{AudioFile, AudioFileRead, AudioStreamWrite, AudioStreamWriter},
    types::ValidatedSampleType,
    wav::{CuePoint, StreamedWavWriter, WavFile, WavMetadata, WavSink, chunks::ChunkID, list_info::InfoMetadata},
    write_with_metadata_to,
};

fn metadata() -> WavMetadata {
    WavMetadata {
        info: Some(InfoMetadata {
            title: Some("Streamed Track".to_string()),
            artist: Some("Some Artist".to_string()),
            comment: Some("odd".to_string()),
            ..Default::default()
        }),
        cue_points: vec![
            CuePoint {
                id: 1,
                position: 0,
                data_chunk_id: ChunkID::new(b"data"),
                chunk_start: 0,
                block_start: 0,
                sample_offset: 10,
            },
            CuePoint {
                id: 2,
                position: 0,
                data_chunk_id: ChunkID::new(b"data"),
                chunk_start: 0,
                block_start: 0,
                sample_offset: 40,
            },
        ],
    }
}

/// 63 frames of mono `u8`: an odd data size, so the pad byte comes before the metadata.
fn audio() -> AudioSamples<'static, u8> {
    let samples: Vec<u8> = (0..63u8).map(|i| i.wrapping_mul(4)).collect();
    AudioSamples::new_mono(samples.into(), sample_rate!(8_000)).expect("audio")
}

fn streamed_writer_bytes(meta: Option<&WavMetadata>) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut writer = StreamedWavWriter::new_u8(&mut buf, 1, 8_000).expect("writer");
    writer.write_frames(&audio()).expect("write");
    if let Some(meta) = meta {
        writer.set_metadata(meta).expect("set metadata");
    }
    writer.finalize().expect("finalize");
    drop(writer);
    buf.into_inner()
}

fn sink_bytes(meta: Option<&WavMetadata>) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut sink = match meta {
        Some(meta) => WavSink::with_metadata(&mut buf, 1, 8_000, ValidatedSampleType::U8, Some(63), meta),
        None => WavSink::new(&mut buf, 1, 8_000, ValidatedSampleType::U8, Some(63)),
    }
    .expect("sink");
    sink.write_frames(&audio()).expect("write");
    sink.finalize().expect("finalize");
    drop(sink);
    buf
}

fn whole_file_bytes(meta: &WavMetadata) -> Vec<u8> {
    let mut buf = Vec::new();
    write_with_metadata_to(&mut buf, &audio(), meta).expect("write whole file");
    buf
}

/// Read the bytes back through the crate's reader and check audio, tags, cue points and RIFF size.
fn check_reads_back(bytes: &[u8], meta: &WavMetadata) {
    let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    assert_eq!(riff_size, bytes.len() - 8, "RIFF size counts every byte after it");

    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("tagged.wav");
    std::fs::write(&path, bytes).expect("write file");
    let wav = <WavFile as AudioFile>::open_with_options(&path, OpenOptions::default()).expect("open");

    let info = wav
        .list()
        .expect("LIST parses")
        .expect("LIST present")
        .info_metadata()
        .expect("LIST is INFO")
        .expect("INFO parses");
    let cue_points = wav
        .cue()
        .expect("cue parses")
        .expect("cue present")
        .cue_points()
        .expect("cue points");
    let read_meta = WavMetadata {
        info: Some(info),
        cue_points,
    };
    assert_eq!(&read_meta, meta);

    let read = <WavFile as AudioFileRead>::read::<u8>(&wav).expect("read audio");
    assert_eq!(read.as_slice(), audio().as_slice());
}

#[test]
fn streamed_writer_metadata_reads_back() {
    let meta = metadata();
    check_reads_back(&streamed_writer_bytes(Some(&meta)), &meta);
}

#[test]
fn sink_metadata_reads_back() {
    let meta = metadata();
    check_reads_back(&sink_bytes(Some(&meta)), &meta);
}

#[test]
fn streamed_writers_match_whole_file_writer() {
    let meta = metadata();
    let whole = whole_file_bytes(&meta);
    assert_eq!(streamed_writer_bytes(Some(&meta)), whole);
    assert_eq!(sink_bytes(Some(&meta)), whole);
}

#[test]
fn without_metadata_output_is_unchanged() {
    let whole = whole_file_bytes(&WavMetadata::default());
    assert_eq!(streamed_writer_bytes(None), whole);
    assert_eq!(streamed_writer_bytes(Some(&WavMetadata::default())), whole);
    assert_eq!(sink_bytes(None), whole);
    assert_eq!(sink_bytes(Some(&WavMetadata::default())), whole);
}

#[test]
fn metadata_can_be_set_before_any_audio() {
    let meta = metadata();
    let mut buf = Cursor::new(Vec::new());
    let mut writer = StreamedWavWriter::new_u8(&mut buf, 1, 8_000).expect("writer");
    writer.set_metadata(&WavMetadata::default()).expect("set metadata");
    writer.set_metadata(&meta).expect("replace metadata");
    writer.write_frames(&audio()).expect("write");
    writer.finalize().expect("finalize");
    drop(writer);
    check_reads_back(&buf.into_inner(), &meta);
}

#[test]
fn set_metadata_after_finalize_is_an_error() {
    let mut buf = Cursor::new(Vec::new());
    let mut writer = StreamedWavWriter::new_u8(&mut buf, 1, 8_000).expect("writer");
    writer.finalize().expect("finalize");
    assert!(writer.set_metadata(&metadata()).is_err());
}

#[test]
fn sink_with_unknown_length_rejects_metadata() {
    let mut buf = Vec::new();
    let result = WavSink::with_metadata(&mut buf, 1, 8_000, ValidatedSampleType::U8, None, &metadata());
    assert!(result.is_err());
    assert!(buf.is_empty(), "nothing is written when the sink is refused");
    // Empty metadata with an unknown length is still accepted.
    assert!(
        WavSink::with_metadata(
            &mut buf,
            1,
            8_000,
            ValidatedSampleType::U8,
            None,
            &WavMetadata::default()
        )
        .is_ok()
    );
}

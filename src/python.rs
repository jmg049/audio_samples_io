//! Reading audio files straight into NumPy arrays, for Python bindings.
//!
//! [`read_pyarray`] reads a file into a NumPy array. For WAV data it fills the array in
//! Fortran (column-major) order, so the interleaved samples are copied once, with no
//! separate deinterleaving pass.

use std::any::TypeId;
use std::path::Path;

use audio_samples::traits::StandardSample;
use non_empty_slice::NonEmptyVec;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

use crate::registry::{Backend, Source};

use crate::types::ValidatedSampleType;
use crate::wav::wav_file::WavEncoding;
use crate::{BaseAudioInfo, Error, Format, Result};

/// Arrays of at least this many bytes start at the page offset of the file they are read from.
const PAGE_OFFSET_MATCH_MIN_BYTES: usize = 1024 * 1024;

/// An uninitialised `(channels, frames)` array in interleaved (`fortran`) or planar memory, with a
/// pointer to its data. A large array starts at the same offset within a page as the samples do in
/// the file (`file_offset`), where the sample type's alignment allows. Writing such an array to a
/// new WAV file is then faster, because the kernel's copy is slow from a source whose offset within
/// a page is just below the file's.
fn new_output_array<T>(
    py: Python<'_>,
    channels: usize,
    frames: usize,
    fortran: bool,
    file_offset: u64,
) -> (Bound<'_, PyArray2<T>>, usize)
where
    T: Element,
{
    const PAGE: usize = 4096;
    let bytes = channels * frames * std::mem::size_of::<T>();
    let wanted = (file_offset as usize) % PAGE;
    if bytes >= PAGE_OFFSET_MATCH_MIN_BYTES && wanted.is_multiple_of(std::mem::align_of::<T>()) {
        // SAFETY: the bytes are only reached through the array below, which its writer fills.
        let block = unsafe { PyArray1::<u8>::new(py, [bytes + PAGE], false) };
        let start = block.data() as usize;
        let data = start + (wanted + PAGE - start % PAGE) % PAGE;
        use ndarray::ShapeBuilder;
        // SAFETY: the block holds `bytes` from `data`, which is aligned for T since the block's start
        // and `wanted` are, and the block becomes the array's base object, so it outlives the array.
        let array = unsafe {
            if fortran {
                let view = ndarray::ArrayView2::from_shape_ptr((channels, frames).f(), data as *const T);
                PyArray2::borrow_from_array(&view, block.into_any())
            } else {
                let view = ndarray::ArrayView2::from_shape_ptr((channels, frames), data as *const T);
                PyArray2::borrow_from_array(&view, block.into_any())
            }
        };
        return (array, data);
    }
    // SAFETY: the array is filled by the caller before anything else sees it.
    let array = unsafe { PyArray2::<T>::new(py, [channels, frames], fortran) };
    let data = array.data() as usize;
    (array, data)
}

/// A WAV file whose first bytes have been read into a block with room for the whole file: the header
/// is parsed from them, and they hold the first samples. See [`crate::fastio::whole_read_plan`].
#[cfg(target_endian = "little")]
struct FirstRead<'py> {
    block: Bound<'py, PyArray1<u8>>,
    /// Page-aligned address of the file's first byte in the block.
    start: usize,
    /// Bytes read so far, from the file's first.
    filled: usize,
    /// Whether the file was off the disk when it was opened.
    cold: bool,
    info: BaseAudioInfo,
    /// Where the samples start in the file.
    offset: usize,
    /// The stored sample type, from the header.
    file_type: ValidatedSampleType,
    /// Channels and frames, neither zero.
    channels: usize,
    frames: usize,
    /// Bytes of samples, and where they end in the file; neither overflows.
    byte_count: usize,
    data_end: usize,
}

/// A file opened by [`read_first`].
#[cfg(target_endian = "little")]
enum First<'py, 'p> {
    /// A linear PCM or float WAV, for the direct path.
    Wav(std::fs::File, FirstRead<'py>),
    /// Any other file, with its first bytes, for the general path.
    Other(Box<Source<'p>>),
}

/// Open a file and read its first bytes into a block with room for the whole file: one read for a
/// small file off the disk, which is read whole. A linear PCM or float WAV whose header parses from
/// them goes to the direct path with the block; any other file goes on to the general path with the
/// same open file.
#[cfg(target_endian = "little")]
fn read_first<'py, 'p>(py: Python<'py>, path: &'p Path) -> std::io::Result<First<'py, 'p>> {
    const PAGE: usize = 4096;
    let (file, len, first, cold) = py.detach(|| -> std::io::Result<_> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        let (first, will_need, cold) = crate::fastio::whole_read_plan(&file, len);
        // Asked for before the block is allocated, so that the disk starts on it sooner.
        if will_need {
            crate::fastio::will_need(&file);
        }
        Ok((file, len, first, cold))
    })?;
    let len_bytes = usize::try_from(len).map_err(|_| std::io::Error::from(std::io::ErrorKind::OutOfMemory))?;
    // SAFETY: the bytes are only read after the reads below fill them.
    let block = unsafe { PyArray1::<u8>::new(py, [len_bytes + PAGE], false) };
    let start = (block.data() as usize).next_multiple_of(PAGE);
    py.detach(|| {
        // SAFETY: `start` is at most PAGE - 1 bytes into the block, which holds len + PAGE bytes, and
        // nothing else has seen the block.
        let bytes = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, first) };
        crate::fastio::read_exact_at(&file, 0, bytes)
    })?;
    // SAFETY: the read above filled these bytes.
    let prefix = unsafe { std::slice::from_raw_parts(start as *const u8, first) };
    let other = |file| Ok(First::Other(Box::new(Source::from_parts(path, file, prefix))));
    if Format::detect(prefix) != Some(Format::Wav) {
        return other(file);
    }
    let Ok(crate::wav::wav_file::WavHeader {
        base: info,
        offset,
        encoding,
        ..
    }) = crate::wav::wav_file::wav_header_from(prefix, &file, len)
    else {
        return other(file);
    };
    // Companded and ADPCM samples, and anything odd about the layout, go to the general path.
    let Some((offset, file_type, channels, frames, byte_count, data_end)) = direct_layout(&info, offset, encoding)
    else {
        return other(file);
    };
    Ok(First::Wav(
        file,
        FirstRead {
            block,
            start,
            filled: first,
            cold,
            info,
            offset,
            file_type,
            channels,
            frames,
            byte_count,
            data_end,
        },
    ))
}

/// Where the samples of a WAV file start, their stored type, channels, frames, bytes and where they
/// end, when the direct path can read them: linear samples, a whole number of frames, nothing zero,
/// no overflow.
#[cfg(target_endian = "little")]
fn direct_layout(
    info: &BaseAudioInfo,
    offset: u64,
    encoding: WavEncoding,
) -> Option<(usize, ValidatedSampleType, usize, usize, usize, usize)> {
    if encoding != WavEncoding::Linear {
        return None;
    }
    let offset = usize::try_from(offset).ok()?;
    let file_type = ValidatedSampleType::try_from(info.sample_type).ok()?;
    let channels = info.channels as usize;
    let total = info.total_samples;
    if channels == 0 || total == 0 || !total.is_multiple_of(channels) {
        return None;
    }
    let byte_count = total.checked_mul(file_type.bytes_per_sample().get())?;
    let data_end = offset.checked_add(byte_count)?;
    Some((offset, file_type, channels, total / channels, byte_count, data_end))
}

/// Whether `T` is the sample type of the file, so that its samples can be used in place.
fn is_native<T: 'static>(sample_type: audio_samples::SampleType) -> bool {
    match sample_type {
        audio_samples::SampleType::U8 => TypeId::of::<T>() == TypeId::of::<u8>(),
        audio_samples::SampleType::I16 => TypeId::of::<T>() == TypeId::of::<i16>(),
        audio_samples::SampleType::I32 => TypeId::of::<T>() == TypeId::of::<i32>(),
        audio_samples::SampleType::F32 => TypeId::of::<T>() == TypeId::of::<f32>(),
        audio_samples::SampleType::F64 => TypeId::of::<T>() == TypeId::of::<f64>(),
        _ => false,
    }
}

fn io_err(e: Error) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string())
}

/// The samples of a file as an interleaved `(channels, frames)` array, starting from its first read.
///
/// When `T` is the file's type, the samples are read on into the block behind the first ones and
/// used in place (or, where the sample type's alignment does not allow that, into an array of their
/// own). Otherwise those read so far are converted, and the rest converted as they are read.
#[cfg(target_endian = "little")]
fn first_into_array<T>(
    py: Python<'_>,
    file: &std::fs::File,
    first: FirstRead<'_>,
) -> PyResult<(Py<PyArray2<T>>, BaseAudioInfo)>
where
    T: StandardSample + Element + 'static,
{
    let info = first.info;
    let (file_type, channels, frames, byte_count, data_end) = (
        first.file_type,
        first.channels,
        first.frames,
        first.byte_count,
        first.data_end,
    );
    let total = info.total_samples;
    let size = file_type.bytes_per_sample().get();
    let have = first.filled.saturating_sub(first.offset).min(byte_count);
    let data = first.start + first.offset;

    if is_native::<T>(info.sample_type) && size == std::mem::size_of::<T>() {
        if data.is_multiple_of(std::mem::align_of::<T>()) {
            if first.filled < data_end {
                let rest = data_end - first.filled;
                let at = first.start + first.filled;
                let filled = first.filled as u64;
                let cold = first.cold;
                // SAFETY: the block holds the whole file from `start`, and nothing else has seen it.
                let read = py.detach(|| {
                    let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, rest) };
                    crate::fastio::read_exact_at_parallel_known(file, filled, bytes, Some(cold))
                });
                if let Err(e) = read {
                    return Err(io_err(e.into()));
                }
            }
            use ndarray::ShapeBuilder;
            // SAFETY: the block holds `byte_count` bytes of samples of type T from `data`, which is
            // aligned for T, and the block becomes the array's base object, so it outlives the array.
            let array = unsafe {
                let view = ndarray::ArrayView2::from_shape_ptr((channels, frames).f(), data as *const T);
                PyArray2::borrow_from_array(&view, first.block.into_any())
            };
            return Ok((array.unbind(), info));
        }
        let (array, out) = new_output_array::<T>(py, channels, frames, true, first.offset as u64);
        let read = py.detach(|| {
            // SAFETY: the array holds `byte_count` bytes and nothing else has seen it; the first `have`
            // bytes of samples were read into the block.
            let bytes = unsafe { std::slice::from_raw_parts_mut(out as *mut u8, byte_count) };
            bytes[..have].copy_from_slice(unsafe { std::slice::from_raw_parts(data as *const u8, have) });
            crate::fastio::read_exact_at_parallel(file, (first.offset + have) as u64, &mut bytes[have..])
        });
        return read.map(|()| (array.unbind(), info)).map_err(|e| io_err(e.into()));
    }

    // Converted: whole frames from the first read, then the rest from the file.
    let frame_bytes = channels * size;
    let done = have / frame_bytes * channels;
    let (array, out) = new_output_array::<T>(py, channels, frames, true, 0);
    let offset = first.offset;
    let read = py.detach(|| {
        // SAFETY: the array holds `total` values and nothing else has seen it; the source bytes were
        // read into the block.
        let out = unsafe { std::slice::from_raw_parts_mut(out as *mut T, total) };
        let source = unsafe { std::slice::from_raw_parts(data as *const u8, done * size) };
        crate::wav::streaming::convert_bytes_into(file_type, source, &mut out[..done]);
        if done == total {
            return Ok(());
        }
        let read = crate::wav::streaming::read_converted_parallel(
            file,
            (offset + done * size) as u64,
            file_type,
            &mut out[done..],
            channels,
        )?;
        if done + read == total {
            Ok(())
        } else {
            Err(Error::corrupted_data_simple(
                "Truncated WAV data",
                format!("expected {total} samples, found {}", done + read),
            ))
        }
    });
    drop(first.block);
    read.map(|()| (array.unbind(), info)).map_err(io_err)
}

/// Type-erased container for a natively-typed audio array produced by [`read_pyarray_native`].
///
/// Each variant holds a Fortran-layout `PyArray2<T>` matching the file's native sample type,
/// so callers can dispatch on the type without a second file open or header parse.
#[cfg(target_endian = "little")]
pub enum NativeAudioArray {
    U8(Py<PyArray2<u8>>, BaseAudioInfo),
    I16(Py<PyArray2<i16>>, BaseAudioInfo),
    I32(Py<PyArray2<i32>>, BaseAudioInfo),
    F32(Py<PyArray2<f32>>, BaseAudioInfo),
    F64(Py<PyArray2<f64>>, BaseAudioInfo),
}

/// Single-pass WAV read: one `File::open`, one header parse, one `read_exact` into a
/// freshly-allocated `PyArray2<T>` whose type matches the file's native sample type.
///
/// Returns `None` when the fast path does not apply (non-WAV, I24, big-endian).
/// Returns `Some(Err(...))` for I/O errors encountered after the file was opened.
///
/// The common `read(fp)` call (no type conversion) goes through this function, which opens
/// the file once rather than once for the header and again for the samples.
#[cfg(target_endian = "little")]
pub fn read_pyarray_native(py: Python<'_>, path: &Path) -> Option<PyResult<NativeAudioArray>> {
    // Only WAV files are handled by the single-pass direct path.
    if Format::from_path(path) != Some(Format::Wav) {
        return None;
    }

    // The header comes from the file's first read, which also holds the first samples.
    let (file, first) = match read_first(py, path) {
        Ok(First::Wav(file, first)) => (file, first),
        Ok(First::Other(_)) => return None,
        Err(e) => return Some(Err(PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))),
    };
    let file = &file;
    let read = match first.info.sample_type {
        audio_samples::SampleType::U8 => {
            first_into_array::<u8>(py, file, first).map(|(a, i)| NativeAudioArray::U8(a, i))
        },
        audio_samples::SampleType::I16 => {
            first_into_array::<i16>(py, file, first).map(|(a, i)| NativeAudioArray::I16(a, i))
        },
        audio_samples::SampleType::I32 => {
            first_into_array::<i32>(py, file, first).map(|(a, i)| NativeAudioArray::I32(a, i))
        },
        audio_samples::SampleType::F32 => {
            first_into_array::<f32>(py, file, first).map(|(a, i)| NativeAudioArray::F32(a, i))
        },
        audio_samples::SampleType::F64 => {
            first_into_array::<f64>(py, file, first).map(|(a, i)| NativeAudioArray::F64(a, i))
        },
        // I24 has a layout of its own in memory; the caller's general path reads it.
        _ => return None,
    };
    Some(read)
}

/// Read audio file directly into NumPy array.
///
/// For multichannel audio, creates Fortran-layout (column-major) array that matches
/// WAV interleaved format, eliminating deinterleaving overhead.
///
/// # Arguments
///
/// * `py` - Python GIL token
/// * `fp` - Path to audio file
///
/// # Returns
///
/// `Ok((PyArray2<T>, BaseAudioInfo))` where the PyArray has:
/// - Shape: `(channels, frames)` for multi-channel, `(1, frames)` for mono
/// - Layout: Fortran (column-major) for multi-channel
/// - Data: Samples converted to type `T`
pub fn read_pyarray<P, T>(py: Python<'_>, fp: P) -> PyResult<(Py<PyArray2<T>>, BaseAudioInfo)>
where
    P: AsRef<Path>,
    T: StandardSample + Element + 'static,
{
    let path = fp.as_ref();

    // Fast path for WAV: parse the header from the first read, allocate the NumPy array directly
    // and read into its buffer. This needs no intermediate Vec, and so none of the
    // mmap(MAP_ANONYMOUS) zero-fill that Vec::with_capacity triggers for large allocations.
    #[cfg(target_endian = "little")]
    let (format, src) = match read_first(py, path) {
        Ok(First::Wav(file, first)) => return first_into_array::<T>(py, &file, first),
        Ok(First::Other(src)) => (src.format(), Ok(*src)),
        Err(e) => (Format::from_path(path), Err(e)),
    };
    #[cfg(not(target_endian = "little"))]
    let (format, src) = crate::registry::open(path);

    if format == Some(Format::Flac)
        && let Ok(src) = &src
        && let Some(result) = read_flac_planar_pyarray::<T>(py, src)
    {
        return result;
    }

    // Vec path: reads into intermediate Vec<T>, then hands ownership to numpy (zero-copy).
    let (interleaved_vec, info) = py
        .detach(|| read_interleaved_from::<T>(format, src))
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;

    let pyarray = create_pyarray_fortran(py, interleaved_vec, info.channels as usize, info.total_samples)?;

    Ok((pyarray, info))
}

/// FLAC: decode into a C-order `(channels, frames)` NumPy array in one pass, with the GIL
/// released. Frames decode to planar samples, so the array needs no reordering.
///
/// Returns `None` when this does not apply (STREAMINFO's sample count does not hold), letting the
/// caller fall back to the Vec path with the same open file.
fn read_flac_planar_pyarray<T>(py: Python<'_>, src: &Source<'_>) -> Option<PyResult<(Py<PyArray2<T>>, BaseAudioInfo)>>
where
    T: StandardSample + Element + 'static,
{
    use crate::flac::StreamedFlacFile;

    let opened = py.detach(|| {
        let len = src.len()?;
        let flac = StreamedFlacFile::new_with_path(src.reader(len), src.path.to_path_buf())?.without_seek_index();
        let info = flac.base_info()?;
        Ok::<_, Error>((flac, info, len))
    });
    let (mut flac, info, len) = match opened {
        Ok(v) => v,
        Err(e) => return Some(Err(PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))),
    };
    // STREAMINFO leaves the length out: the general path below finds it.
    if flac.total_frames() == usize::MAX {
        return None;
    }
    let channels = info.channels as usize;
    let total_samples = info.total_samples;
    if channels == 0 || total_samples == 0 || total_samples % channels != 0 {
        return None;
    }
    let frames = total_samples / channels;
    // The array is allocated before any frame is decoded: a count larger than the frames can
    // plausibly hold goes to the general path, which allocates as the frames prove themselves.
    let (_, data_start) = flac.stream_parameters();
    let frames_len = len.saturating_sub(data_start);
    if frames
        > crate::flac::flac_file::plausible_samples(
            usize::try_from(frames_len).unwrap_or(usize::MAX),
            info.channels as u8,
        )
    {
        return None;
    }

    let (array, data_ptr_usize) = new_output_array::<T>(py, channels, frames, false, 0);
    let decoded = py.detach(|| {
        // Whole-file decoding can divide the stream between threads; it reports failure for any
        // stream that needs the error handling of the sequential decoder below.
        let (stream_info, data_start) = flac.stream_parameters();
        // SAFETY: the array holds `frames` samples for each of its channels.
        if unsafe {
            crate::flac::parallel::decode_planar_file(
                src.file(),
                data_start,
                len,
                stream_info,
                data_ptr_usize as *mut T,
                frames,
            )
        } {
            return Ok(frames);
        }
        // SAFETY: the fresh array is kept alive by `array` and no
        // other thread has seen it; it holds `total_samples` values.
        let out = unsafe { std::slice::from_raw_parts_mut(data_ptr_usize as *mut T, total_samples) };
        flac.read_planar_into(out)
    });
    match decoded {
        Ok(written) if written == frames => Some(Ok((array.unbind(), info))),
        // Fewer samples than STREAMINFO says.
        Ok(_) => None,
        Err(e) => Some(Err(PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))),
    }
}

/// The whole file behind `src`, of format `format`, as interleaved samples with its format
/// information, through the format's backend.
fn read_interleaved_from<T>(
    format: Option<Format>,
    src: std::io::Result<Source<'_>>,
) -> Result<(NonEmptyVec<T>, BaseAudioInfo)>
where
    T: StandardSample + 'static,
{
    crate::registry::dispatch!(format,
        B => B::read_interleaved::<T>(src?),
    )
}

/// Read an audio file into an interleaved Vec with its format information.
#[cfg(test)]
fn read_interleaved_with_info<P, T>(fp: P) -> Result<(NonEmptyVec<T>, BaseAudioInfo)>
where
    P: AsRef<Path>,
    T: StandardSample + 'static,
{
    let (format, src) = crate::registry::open(fp.as_ref());
    read_interleaved_from::<T>(format, src)
}

/// Create PyArray from interleaved Vec with Fortran layout.
fn create_pyarray_fortran<T>(
    py: Python<'_>,
    interleaved_vec: NonEmptyVec<T>,
    channels: usize,
    total_samples: usize,
) -> PyResult<Py<PyArray2<T>>>
where
    T: StandardSample + Element,
{
    if channels == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "channels must be non-zero",
        ));
    }

    if !total_samples.is_multiple_of(channels) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "total_samples ({}) not divisible by channels ({})",
            total_samples, channels
        )));
    }

    if interleaved_vec.len().get() != total_samples {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Vec length ({}) does not match total_samples ({})",
            interleaved_vec.len(),
            total_samples
        )));
    }

    let frames = total_samples / channels;
    let shape = (channels, frames);

    // Create 1D array from Vec (takes ownership, zero-copy transfer to Python)
    let array1 = PyArray1::from_vec(py, interleaved_vec.into_vec());

    // Reshape to 2D with Fortran order
    // This is the key: Fortran layout interprets the same memory as column-major,
    // which matches the interleaved format perfectly
    let array2 = array1
        .reshape_with_order(shape, numpy::npyffi::NPY_ORDER::NPY_FORTRANORDER)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Failed to reshape array: {}", e)))?;

    Ok(array2.unbind())
}

#[cfg(test)]
mod tests {
    use non_empty_slice::non_empty_vec;
    use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};

    use super::*;
    use crate::traits::AudioFile;
    use crate::wav::WavFile;

    /// Fails the test when the embedded Python has no NumPy. Tests that call this are ignored by
    /// default; `./numpy_tests.sh` runs them with a Python that has NumPy.
    fn require_numpy(py: Python<'_>) {
        if let Err(e) = py.import("numpy") {
            panic!("the embedded Python has no NumPy ({e}); run ./numpy_tests.sh");
        }
    }

    #[test]
    #[cfg(feature = "numpy")]
    #[ignore = "needs NumPy in the embedded Python; run ./numpy_tests.sh"]
    fn test_create_pyarray_fortran_stereo() {
        Python::initialize();
        Python::attach(|py| {
            require_numpy(py);
            // Interleaved stereo: [L0, R0, L1, R1, L2, R2]
            let interleaved = non_empty_vec![1i16, 2, 3, 4, 5, 6];
            let channels = 2;
            let total_samples = 6;

            let arr =
                create_pyarray_fortran(py, interleaved, channels, total_samples).expect("Failed to create PyArray");
            let bound = arr.bind(py);

            // Should be shape (2 channels, 3 frames)
            assert_eq!(bound.shape(), &[2, 3]);

            // Verify Fortran layout
            assert!(bound.is_fortran_contiguous());
            assert!(!bound.is_c_contiguous());

            // Verify correct indexing (column-major interpretation)
            // arr[channel, frame]
            // Left channel (ch0): indices [0, 0], [0, 1], [0, 2] → values 1, 3, 5
            // Right channel (ch1): indices [1, 0], [1, 1], [1, 2] → values 2, 4, 6
            let ro: PyReadonlyArray2<i16> = bound.readonly();
            let nd = ro.as_array();
            assert_eq!(nd[[0, 0]], 1);
            assert_eq!(nd[[1, 0]], 2);
            assert_eq!(nd[[0, 1]], 3);
            assert_eq!(nd[[1, 1]], 4);
            assert_eq!(nd[[0, 2]], 5);
            assert_eq!(nd[[1, 2]], 6);
        });
    }

    #[test]
    #[cfg(feature = "numpy")]
    #[ignore = "needs NumPy in the embedded Python; run ./numpy_tests.sh"]
    fn test_create_pyarray_fortran_mono() {
        Python::initialize();
        Python::attach(|py| {
            require_numpy(py);
            // Mono: [S0, S1, S2, S3]
            let mono = non_empty_vec![10i16, 20, 30, 40];
            let channels = 1;
            let total_samples = 4;

            let arr = create_pyarray_fortran(py, mono, channels, total_samples).expect("Failed to create PyArray");
            let bound = arr.bind(py);

            // Should be shape (1 channel, 4 frames)
            assert_eq!(bound.shape(), &[1, 4]);

            // Verify values
            let ro: PyReadonlyArray2<i16> = bound.readonly();
            let nd = ro.as_array();
            assert_eq!(nd[[0, 0]], 10);
            assert_eq!(nd[[0, 1]], 20);
            assert_eq!(nd[[0, 2]], 30);
            assert_eq!(nd[[0, 3]], 40);
        });
    }

    /// A mono or stereo 8 kHz WAV file of one byte for each sample in `format` (A-law or mu-law),
    /// with a LIST chunk after its data that is longer than the data.
    fn companded_wav(format: u16, channels: u16, data: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVEfmt ");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&format.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&8_000u32.to_le_bytes());
        body.extend_from_slice(&(8_000u32 * u32::from(channels)).to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&8u16.to_le_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        body.extend_from_slice(b"LIST");
        body.extend_from_slice(&1004u32.to_le_bytes());
        body.extend_from_slice(b"INFO");
        body.extend_from_slice(&[0x55; 1000]);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Each companded file, written to a temporary path, with the samples a whole-file read gives.
    fn companded_cases() -> Vec<(std::path::PathBuf, u16, Vec<i16>)> {
        let data: Vec<u8> = (0..=255u8).collect();
        let mut cases = Vec::new();
        for (format, name) in [(0x0007u16, "mulaw"), (0x0006, "alaw")] {
            for channels in [1u16, 2] {
                let path = std::env::temp_dir().join(format!(
                    "asio_py_{name}_{channels}_{}_{:?}.wav",
                    std::process::id(),
                    std::thread::current().id()
                ));
                std::fs::write(&path, companded_wav(format, channels, &data)).expect("write the test file");
                let wav = WavFile::open(&path).expect("open the test file");
                let expected = crate::traits::AudioFileRead::read::<i16>(&wav)
                    .expect("read the test file")
                    .to_interleaved_vec()
                    .into_vec();
                cases.push((path, channels, expected));
            }
        }
        cases
    }

    #[test]
    #[cfg(feature = "numpy")]
    fn interleaved_reads_decode_companded_data() {
        for (path, channels, expected) in companded_cases() {
            let (samples, info) = read_interleaved_with_info::<_, i16>(&path).expect("read");
            assert_eq!(samples.into_vec(), expected, "{} channels", channels);
            assert_eq!(info.total_samples, expected.len());
            let (samples, _) = read_interleaved_with_info::<_, f32>(&path).expect("read f32");
            assert_eq!(samples.len().get(), expected.len());
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    #[cfg(all(feature = "numpy", target_endian = "little"))]
    #[ignore = "needs NumPy in the embedded Python; run ./numpy_tests.sh"]
    fn array_reads_decode_companded_data() {
        Python::initialize();
        Python::attach(|py| {
            require_numpy(py);
            for (path, channels, expected) in companded_cases() {
                let frames = expected.len() / channels as usize;
                let (array, _) = read_pyarray::<_, i16>(py, &path).expect("read_pyarray");
                let ro: PyReadonlyArray2<i16> = array.bind(py).readonly();
                let nd = ro.as_array();
                assert_eq!(nd.shape(), &[channels as usize, frames]);
                for f in 0..frames {
                    for c in 0..channels as usize {
                        assert_eq!(nd[[c, f]], expected[f * channels as usize + c], "{channels} channels");
                    }
                }
                match read_pyarray_native(py, &path) {
                    None => {},
                    Some(Ok(NativeAudioArray::I16(array, _))) => {
                        let ro: PyReadonlyArray2<i16> = array.bind(py).readonly();
                        let nd = ro.as_array();
                        assert_eq!(nd.shape(), &[channels as usize, frames]);
                        assert_eq!(nd[[0, 0]], expected[0]);
                    },
                    Some(Ok(_)) => panic!("companded data read as a type other than i16"),
                    Some(Err(e)) => panic!("read_pyarray_native: {e}"),
                }
                std::fs::remove_file(&path).ok();
            }
        });
    }

    #[test]
    #[cfg(all(feature = "numpy", feature = "opus"))]
    fn interleaved_reads_opus() {
        let path = std::path::Path::new("resources/libopus_mono_48000.opus");
        let expected = crate::read::<_, f32>(path)
            .expect("read")
            .to_interleaved_vec()
            .into_vec();
        let (samples, info) = read_interleaved_with_info::<_, f32>(path).expect("read");
        assert_eq!(samples.into_vec(), expected);
        assert_eq!(info.sample_rate.get(), 48_000);
        assert_eq!(info.channels, 1);
    }

    #[test]
    #[cfg(all(feature = "numpy", feature = "mp3"))]
    fn interleaved_reads_mp3() {
        use audio_samples::{AudioSamples, sample_rate};
        let frames = 5000usize;
        let planar: Vec<f32> = (0..2 * frames)
            .map(|i| ((i % 100) as f32 / 100.0 - 0.5) * 0.5)
            .collect();
        let planar = ndarray::Array2::from_shape_vec((2, frames), planar).expect("shape the samples");
        let audio = AudioSamples::new_multi_channel(planar, sample_rate!(44_100)).expect("make the audio");
        let path = std::env::temp_dir().join(format!("asio_py_mp3_{}.mp3", std::process::id()));
        crate::write(&path, &audio).expect("write the test file");
        let expected = crate::read::<_, f32>(&path)
            .expect("read")
            .to_interleaved_vec()
            .into_vec();
        let (samples, info) = read_interleaved_with_info::<_, f32>(&path).expect("read");
        assert_eq!(samples.into_vec(), expected);
        assert_eq!(expected.len(), 2 * frames);
        assert_eq!(info.sample_rate.get(), 44_100);
        assert_eq!(info.channels, 2);
        assert_eq!(info.file_type, crate::Format::Mp3);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[cfg(all(feature = "numpy", feature = "aac"))]
    fn interleaved_reads_aac() {
        for (file, format) in [
            ("resources/ffmpeg_aac_stereo_44100.m4a", crate::Format::Mp4),
            ("resources/ffmpeg_aac_stereo_44100.aac", crate::Format::Adts),
        ] {
            let expected = crate::read::<_, f32>(file)
                .expect("read")
                .to_interleaved_vec()
                .into_vec();
            let (samples, info) = read_interleaved_with_info::<_, f32>(file).expect("read");
            assert_eq!(samples.into_vec(), expected);
            assert_eq!(
                (info.sample_rate.get(), info.channels, info.file_type),
                (44_100, 2, format)
            );
        }
    }

    /// A stereo 16-bit AIFF file at a temporary path, with its interleaved samples.
    fn aiff_case(name: &str) -> (std::path::PathBuf, Vec<i16>) {
        use audio_samples::{AudioSamples, sample_rate};
        let frames = 100usize;
        let left: Vec<i16> = (0..frames as i16).map(|i| i * 3).collect();
        let right: Vec<i16> = (0..frames as i16).map(|i| -i * 5).collect();
        let planar = ndarray::Array2::from_shape_vec((2, frames), [left.clone(), right.clone()].concat())
            .expect("shape the samples");
        let audio = AudioSamples::new_multi_channel(planar, sample_rate!(22_050)).expect("make the audio");
        let path = std::env::temp_dir().join(format!(
            "asio_py_{name}_{}_{:?}.aiff",
            std::process::id(),
            std::thread::current().id()
        ));
        crate::write(&path, &audio).expect("write the test file");
        let interleaved = left.iter().zip(&right).flat_map(|(l, r)| [*l, *r]).collect();
        (path, interleaved)
    }

    #[test]
    #[cfg(feature = "numpy")]
    fn interleaved_reads_aiff() {
        let (path, expected) = aiff_case("interleaved");
        let (samples, info) = read_interleaved_with_info::<_, i16>(&path).expect("read");
        assert_eq!(samples.into_vec(), expected);
        assert_eq!(info.channels, 2);
        assert_eq!(info.sample_rate.get(), 22_050);
        let (samples, _) = read_interleaved_with_info::<_, f32>(&path).expect("read f32");
        assert_eq!(samples.len().get(), expected.len());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[cfg(feature = "numpy")]
    #[ignore = "needs NumPy in the embedded Python; run ./numpy_tests.sh"]
    fn array_reads_aiff() {
        Python::initialize();
        Python::attach(|py| {
            require_numpy(py);
            let (path, expected) = aiff_case("array");
            let (array, info) = read_pyarray::<_, i16>(py, &path).expect("read_pyarray");
            let ro: PyReadonlyArray2<i16> = array.bind(py).readonly();
            let nd = ro.as_array();
            assert_eq!(nd.shape(), &[2, 100]);
            assert_eq!(info.sample_rate.get(), 22_050);
            for f in 0..100 {
                for c in 0..2 {
                    assert_eq!(nd[[c, f]], expected[f * 2 + c]);
                }
            }
            std::fs::remove_file(&path).ok();
        });
    }

    /// A stereo 16-bit FLAC file at a temporary path with the extension `ext`, with its
    /// interleaved samples.
    fn flac_case(name: &str, ext: &str) -> (std::path::PathBuf, Vec<i16>) {
        use audio_samples::{AudioSamples, sample_rate};
        let frames = 5000usize;
        let left: Vec<i16> = (0..frames).map(|i| ((i * 7) % 2000) as i16 - 1000).collect();
        let right: Vec<i16> = (0..frames).map(|i| ((i * 13) % 3000) as i16 - 1500).collect();
        let planar = ndarray::Array2::from_shape_vec((2, frames), [left.clone(), right.clone()].concat())
            .expect("shape the samples");
        let audio = AudioSamples::new_multi_channel(planar, sample_rate!(16_000)).expect("make the audio");
        let mut bytes = Vec::new();
        crate::write_to(
            &mut bytes,
            &audio,
            &crate::WriteOptions::new().format(crate::Format::Flac),
        )
        .expect("encode");
        let path = std::env::temp_dir().join(format!(
            "asio_py_{name}_{}_{:?}.{ext}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, bytes).expect("write the test file");
        let interleaved = left.iter().zip(&right).flat_map(|(l, r)| [*l, *r]).collect();
        (path, interleaved)
    }

    #[test]
    #[cfg(feature = "numpy")]
    fn interleaved_reads_find_the_format_from_the_contents() {
        // FLAC samples under a `.wav` name: the format comes from the first bytes, as for `read`.
        let (path, expected) = flac_case("sniffed", "wav");
        let (samples, info) = read_interleaved_with_info::<_, i16>(&path).expect("read");
        assert_eq!(samples.into_vec(), expected);
        assert_eq!(info.file_type, crate::Format::Flac);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[cfg(feature = "numpy")]
    #[ignore = "needs NumPy in the embedded Python; run ./numpy_tests.sh"]
    fn array_reads_flac_whatever_the_extension() {
        Python::initialize();
        Python::attach(|py| {
            require_numpy(py);
            for ext in ["flac", "wav", "bin"] {
                let (path, expected) = flac_case("array_flac", ext);
                let (array, info) = read_pyarray::<_, i16>(py, &path).expect("read_pyarray");
                let ro: PyReadonlyArray2<i16> = array.bind(py).readonly();
                let nd = ro.as_array();
                assert_eq!(nd.shape(), &[2, 5000], "{ext}");
                assert_eq!(info.file_type, crate::Format::Flac);
                for f in 0..5000 {
                    for c in 0..2 {
                        assert_eq!(nd[[c, f]], expected[f * 2 + c], "{ext}");
                    }
                }
                let (array, _) = read_pyarray::<_, f32>(py, &path).expect("read_pyarray f32");
                assert_eq!(array.bind(py).shape(), &[2, 5000]);
                std::fs::remove_file(&path).ok();
            }
        });
    }

    #[test]
    #[cfg(feature = "numpy")]
    fn test_create_pyarray_fortran_validation() {
        Python::initialize();
        Python::attach(|py| {
            // Test zero channels
            let result = create_pyarray_fortran(py, non_empty_vec![1i16, 2], 0, 2);
            assert!(result.is_err());

            // Test mismatched total_samples
            let result = create_pyarray_fortran(py, non_empty_vec![1i16, 2, 3], 2, 2);
            assert!(result.is_err());

            // Test non-divisible total_samples
            let result = create_pyarray_fortran(py, non_empty_vec![1i16, 2, 3], 2, 3);
            assert!(result.is_err());
        });
    }

    #[test]
    #[cfg(all(feature = "numpy", feature = "vorbis"))]
    fn interleaved_reads_vorbis() {
        let path = std::path::Path::new("resources/libvorbis_stereo_44100.ogg");
        let expected = crate::read::<_, f32>(path)
            .expect("read")
            .to_interleaved_vec()
            .into_vec();
        let (samples, info) = read_interleaved_with_info::<_, f32>(path).expect("read");
        assert_eq!(samples.into_vec(), expected);
        assert_eq!(expected.len(), 2 * 66_150);
        assert_eq!(info.sample_rate.get(), 44_100);
        assert_eq!(info.channels, 2);
        assert_eq!(info.file_type, crate::Format::Ogg);
    }
}

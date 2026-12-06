//! Tensors whose bytes the host writes in place.
//!
//! [`Tensor::from_raw_buffer`] and [`Tensor::from_slice`] take bytes that already exist in host
//! memory. A program that gets its bytes from somewhere else (a file, a decoder) has to build them
//! in a host buffer first and then have them copied into the storage of the tensor: on Metal into
//! a new shared buffer, so every byte of a model is written twice and read twice, by one thread.
//!
//! A [`HostTensor`] is the storage of a tensor-to-be that the host fills itself:
//!
//! ```rust
//! use candle_core::{DType, Device, HostTensor};
//! # fn main() -> candle_core::Result<()> {
//! let mut t = HostTensor::new(&Device::Cpu, DType::U32, (2, 3))?;
//! // any number of threads can write disjoint parts of the bytes: split them up first
//! let (head, tail) = t.bytes_mut().split_at_mut(12);
//! std::thread::scope(|s| {
//!     s.spawn(|| head.fill(1));
//!     s.spawn(|| tail.fill(0));
//! });
//! let t = t.into_tensor()?;
//! assert_eq!(t.to_vec2::<u32>()?, [[0x0101_0101; 3], [0; 3]]);
//! # Ok(()) }
//! ```
//!
//! On Metal the bytes are the shared (CPU and GPU accessible) memory of the buffer that becomes
//! the tensor's storage, so nothing is copied again; on the CPU they are the elements of the
//! tensor; on a device whose memory the host cannot write (CUDA) they are staged in host memory
//! and uploaded by [`HostTensor::into_tensor`].
//!
//! The bytes are the in-memory representation of the elements (native endian): this is what
//! `Tensor::from_raw_buffer` takes as well, and what the safetensors format stores on little
//! endian machines.

use crate::{
    op::BackpropOp, shape::Shape, CpuStorage, DType, Device, Error, Result, Storage, Tensor,
};

/// The storage of a tensor that the host fills in place (see the documentation of the module).
///
/// The initial contents are unspecified (zeros on fresh memory; under `CANDLE_METAL_POISON` the
/// poison byte on Metal) and the whole of [`HostTensor::bytes_mut`] is meant to be written before
/// [`HostTensor::into_tensor`].
#[derive(Debug)]
pub struct HostTensor {
    shape: Shape,
    dtype: DType,
    device: Device,
    memory: Memory,
}

enum Memory {
    /// A tensor without elements.
    Empty,
    /// The elements of a CPU tensor.
    Cpu(CpuStorage),
    /// The shared buffer that becomes the storage of a Metal tensor.
    #[cfg(feature = "metal")]
    Metal(std::sync::Arc<candle_metal_kernels::metal::Buffer>),
    /// Host bytes that `into_tensor` uploads (devices whose memory the host cannot write).
    Staged(Vec<u8>),
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Empty => "Empty",
            Self::Cpu(_) => "Cpu",
            #[cfg(feature = "metal")]
            Self::Metal(_) => "Metal",
            Self::Staged(_) => "Staged",
        })
    }
}

/// Element types whose every bit pattern is a valid value and that have no padding: the types of
/// `CpuStorage` that hold numbers. Their memory can be written as bytes.
trait Plain: Sized {}
impl Plain for u8 {}
impl Plain for u32 {}
impl Plain for i16 {}
impl Plain for i32 {}
impl Plain for i64 {}
impl Plain for half::bf16 {}
impl Plain for half::f16 {}
impl Plain for f32 {}
impl Plain for f64 {}
impl Plain for float8::F8E4M3 {}

/// `n` zeroed elements, `Err` rather than an abort when the memory is not there.
fn zeroed_vec<T: Plain>(n: usize) -> Result<Vec<T>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(n)
        .map_err(|_| Error::Msg(format!("host tensor: {n} elements are too many")))?;
    // SAFETY: the layout has a non-zero size (`n > 0`, `T` is not zero sized). The memory comes
    // from the global allocator with the layout of `[T; n]`, which is what `Vec<T>` frees it
    // with, and all-zero bytes are a valid value of every `Plain` type (a number).
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<T>();
        if ptr.is_null() {
            return Err(Error::Msg(format!(
                "host tensor: cannot allocate {} bytes",
                layout.size()
            )));
        }
        Ok(Vec::from_raw_parts(ptr, n, n))
    }
}

fn bytes_of<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: `T` has no padding and is `Plain`; the bytes of `v` are `size_of_val(v)` initialized
    // bytes, and `u8` has no alignment requirement.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn bytes_of_mut<T: Plain>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as `bytes_of`; every bit pattern that is written is a valid `T` (`Plain`).
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn cpu_zeros(dtype: DType, n: usize) -> Result<CpuStorage> {
    Ok(match dtype {
        DType::U8 => CpuStorage::U8(zeroed_vec(n)?),
        DType::U32 => CpuStorage::U32(zeroed_vec(n)?),
        DType::I16 => CpuStorage::I16(zeroed_vec(n)?),
        DType::I32 => CpuStorage::I32(zeroed_vec(n)?),
        DType::I64 => CpuStorage::I64(zeroed_vec(n)?),
        DType::BF16 => CpuStorage::BF16(zeroed_vec(n)?),
        DType::F16 => CpuStorage::F16(zeroed_vec(n)?),
        DType::F32 => CpuStorage::F32(zeroed_vec(n)?),
        DType::F64 => CpuStorage::F64(zeroed_vec(n)?),
        DType::F8E4M3 => CpuStorage::F8E4M3(zeroed_vec(n)?),
        other => return Err(Error::UnsupportedDTypeForOp(other, "HostTensor").bt()),
    })
}

impl HostTensor {
    /// Memory for a tensor of `shape` and `dtype` on `device`, to be filled by the host.
    ///
    /// Fails for the dtypes that have no byte-sized elements (the sub-byte floats and `F8E8M0`),
    /// when the size in bytes overflows and when the memory cannot be allocated.
    pub fn new<S: Into<Shape>>(device: &Device, dtype: DType, shape: S) -> Result<Self> {
        let shape = shape.into();
        let size = dtype.size_in_bytes();
        if size == 0 || matches!(dtype, DType::F8E8M0) {
            return Err(Error::UnsupportedDTypeForOp(dtype, "HostTensor").bt());
        }
        let elems = shape
            .dims()
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d));
        let bytes = elems
            .and_then(|n| n.checked_mul(size))
            .ok_or_else(|| Error::Msg(format!("host tensor: the shape {shape:?} overflows")))?;
        let elems = elems.unwrap_or(0);
        let memory = if bytes == 0 {
            Memory::Empty
        } else {
            match device {
                Device::Cpu => Memory::Cpu(cpu_zeros(dtype, elems)?),
                #[cfg(feature = "metal")]
                Device::Metal(metal) => Memory::Metal(
                    metal
                        .allocator()
                        .alloc_for_host_write(bytes)
                        .map_err(crate::MetalError::from)?,
                ),
                _ => Memory::Staged(zeroed_vec::<u8>(bytes)?),
            }
        };
        Ok(Self {
            shape,
            dtype,
            device: device.clone(),
            memory,
        })
    }

    /// The shape of the tensor.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The element type of the tensor.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The device of the tensor.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The size of the memory in bytes: `elem_count * dtype.size_in_bytes()`.
    pub fn len_bytes(&self) -> usize {
        self.shape.elem_count() * self.dtype.size_in_bytes()
    }

    /// The bytes of the elements, in row-major order.
    pub fn bytes(&self) -> &[u8] {
        match &self.memory {
            Memory::Empty => &[],
            Memory::Cpu(storage) => cpu_bytes(storage),
            #[cfg(feature = "metal")]
            Memory::Metal(buffer) => {
                // SAFETY: a shared buffer of at least `self.len_bytes()` bytes that no kernel has
                // seen (the buffer is only handed to Metal by `into_tensor`, which consumes
                // `self`), so nothing but this value writes to it. The bytes are initialized: zeros
                // from the system, bytes of an earlier block or the poison.
                unsafe { std::slice::from_raw_parts(buffer.contents(), self.len_bytes()) }
            }
            Memory::Staged(bytes) => bytes,
        }
    }

    /// The bytes of the elements for the host to write, in row-major order. Split them with
    /// `split_at_mut` or `chunks_mut` to fill parts of them from several threads.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.len_bytes();
        match &mut self.memory {
            Memory::Empty => &mut [],
            Memory::Cpu(storage) => cpu_bytes_mut(storage),
            #[cfg(feature = "metal")]
            Memory::Metal(buffer) => {
                // SAFETY: as in `bytes`, and `&mut self` makes this the only access to the buffer.
                unsafe { std::slice::from_raw_parts_mut(buffer.contents(), len) }
            }
            Memory::Staged(bytes) => {
                debug_assert_eq!(bytes.len(), len);
                bytes
            }
        }
    }

    /// The tensor with the bytes that were written.
    ///
    /// On Metal and on the CPU the memory is the storage of the tensor; elsewhere the staged
    /// bytes are uploaded, which is the cost of the device.
    pub fn into_tensor(self) -> Result<Tensor> {
        let Self {
            shape,
            dtype,
            device,
            memory,
        } = self;
        let storage = match memory {
            Memory::Empty => return Tensor::zeros(shape, dtype, &device),
            Memory::Cpu(storage) => Storage::Cpu(storage),
            #[cfg(feature = "metal")]
            Memory::Metal(buffer) => {
                let metal = device.as_metal_device()?.clone();
                Storage::Metal(crate::MetalStorage::new(
                    buffer,
                    metal,
                    shape.elem_count(),
                    dtype,
                ))
            }
            Memory::Staged(bytes) => {
                return Tensor::from_raw_buffer(&bytes, dtype, shape.dims(), &device)
            }
        };
        Ok(Tensor::from_storage(
            storage,
            shape,
            BackpropOp::none(),
            false,
        ))
    }
}

fn cpu_bytes(storage: &CpuStorage) -> &[u8] {
    match storage {
        CpuStorage::U8(v) => v,
        CpuStorage::U32(v) => bytes_of(v),
        CpuStorage::I16(v) => bytes_of(v),
        CpuStorage::I32(v) => bytes_of(v),
        CpuStorage::I64(v) => bytes_of(v),
        CpuStorage::BF16(v) => bytes_of(v),
        CpuStorage::F16(v) => bytes_of(v),
        CpuStorage::F32(v) => bytes_of(v),
        CpuStorage::F64(v) => bytes_of(v),
        CpuStorage::F8E4M3(v) => bytes_of(v),
        // `HostTensor::new` makes no other storage
        CpuStorage::F6E2M3(v)
        | CpuStorage::F6E3M2(v)
        | CpuStorage::F4(v)
        | CpuStorage::F8E8M0(v) => v,
    }
}

fn cpu_bytes_mut(storage: &mut CpuStorage) -> &mut [u8] {
    match storage {
        CpuStorage::U8(v) => v,
        CpuStorage::U32(v) => bytes_of_mut(v),
        CpuStorage::I16(v) => bytes_of_mut(v),
        CpuStorage::I32(v) => bytes_of_mut(v),
        CpuStorage::I64(v) => bytes_of_mut(v),
        CpuStorage::BF16(v) => bytes_of_mut(v),
        CpuStorage::F16(v) => bytes_of_mut(v),
        CpuStorage::F32(v) => bytes_of_mut(v),
        CpuStorage::F64(v) => bytes_of_mut(v),
        CpuStorage::F8E4M3(v) => bytes_of_mut(v),
        CpuStorage::F6E2M3(v)
        | CpuStorage::F6E3M2(v)
        | CpuStorage::F4(v)
        | CpuStorage::F8E8M0(v) => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic bytes that every dtype can hold (no NaN patterns are needed: the tensors are
    /// compared as bytes).
    fn pattern(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| ((i * 31 + seed * 7) % 251) as u8).collect()
    }

    /// The bytes of a CPU tensor, through the public reader of `from_raw_buffer`'s inverse.
    fn bytes_of_tensor(t: &Tensor) -> Vec<u8> {
        let host = t.to_device(&Device::Cpu).unwrap();
        let storage = host.storage_and_layout().0;
        match &*storage {
            Storage::Cpu(c) => cpu_bytes(c).to_vec(),
            _ => unreachable!(),
        }
    }

    fn devices() -> Vec<Device> {
        // (nothing is pushed without the metal feature)
        #[cfg_attr(not(feature = "metal"), allow(unused_mut))]
        let mut v = vec![Device::Cpu];
        #[cfg(feature = "metal")]
        if let Ok(d) = Device::new_metal(0) {
            v.push(d);
        }
        v
    }

    const DTYPES: [DType; 10] = [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::F8E4M3,
    ];

    #[test]
    fn the_tensor_has_the_bytes_that_were_written_on_every_device_and_dtype() {
        for device in devices() {
            for dtype in DTYPES {
                for dims in [
                    vec![],
                    vec![1],
                    vec![3, 5],
                    vec![2, 3, 4],
                    vec![70_000],
                    vec![0, 4],
                ] {
                    let n: usize = dims.iter().product();
                    let bytes = pattern(n * dtype.size_in_bytes(), dims.len());
                    let mut host = HostTensor::new(&device, dtype, dims.as_slice()).unwrap();
                    assert_eq!(host.len_bytes(), bytes.len());
                    assert_eq!(host.shape().dims(), dims.as_slice());
                    host.bytes_mut().copy_from_slice(&bytes);
                    assert_eq!(host.bytes(), bytes.as_slice());
                    let tensor = host.into_tensor().unwrap();
                    assert_eq!((tensor.dtype(), tensor.dims()), (dtype, dims.as_slice()));
                    assert!(tensor.device().same_device(&device));
                    let from_raw = Tensor::from_raw_buffer(&bytes, dtype, &dims, &device).unwrap();
                    assert_eq!(
                        bytes_of_tensor(&tensor),
                        bytes_of_tensor(&from_raw),
                        "{dtype:?} {dims:?} on {device:?}"
                    );
                    assert_eq!(bytes_of_tensor(&tensor), bytes, "{dtype:?} {dims:?}");
                }
            }
        }
    }

    #[test]
    fn disjoint_parts_can_be_filled_from_several_threads() {
        for device in devices() {
            let (rows, cols) = (64, 1000);
            let mut host = HostTensor::new(&device, DType::U32, (rows, cols)).unwrap();
            let row_bytes = cols * 4;
            std::thread::scope(|s| {
                for (i, chunk) in host.bytes_mut().chunks_mut(row_bytes).enumerate() {
                    s.spawn(move || {
                        for (j, word) in chunk.chunks_mut(4).enumerate() {
                            word.copy_from_slice(&((i * cols + j) as u32).to_le_bytes());
                        }
                    });
                }
            });
            let tensor = host.into_tensor().unwrap();
            let got = tensor
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap();
            let want: Vec<u32> = (0..(rows * cols) as u32).collect();
            assert_eq!(got.to_vec1::<u32>().unwrap(), want);
        }
    }

    #[test]
    fn a_tensor_from_host_memory_computes_like_any_other() {
        for device in devices() {
            let values: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 3.0).collect();
            let mut host = HostTensor::new(&device, DType::F32, (4, 6)).unwrap();
            for (word, v) in host.bytes_mut().chunks_mut(4).zip(&values) {
                word.copy_from_slice(&v.to_ne_bytes());
            }
            let t = host.into_tensor().unwrap();
            let doubled = (&t + &t).unwrap().to_device(&Device::Cpu).unwrap();
            let want: Vec<f32> = values.iter().map(|v| v * 2.0).collect();
            assert_eq!(
                doubled.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want
            );
            // the tensor is an ordinary one: it can be narrowed, transposed, matmul'd
            let col = t
                .t()
                .unwrap()
                .narrow(0, 2, 2)
                .unwrap()
                .contiguous()
                .unwrap();
            let want_col: Vec<f32> = (0..4)
                .flat_map(|r| [values[r * 6 + 2], values[r * 6 + 3]])
                .collect();
            let got_col = col
                .t()
                .unwrap()
                .contiguous()
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            assert_eq!(
                got_col.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want_col
            );
        }
    }

    #[test]
    fn dtypes_without_byte_sized_elements_and_overflowing_shapes_are_errors() {
        for dtype in [DType::F6E2M3, DType::F6E3M2, DType::F4, DType::F8E8M0] {
            let e = HostTensor::new(&Device::Cpu, dtype, 4)
                .unwrap_err()
                .to_string();
            assert!(e.contains("HostTensor"), "{e}");
        }
        let e = HostTensor::new(&Device::Cpu, DType::F64, (usize::MAX / 4, 4)).unwrap_err();
        assert!(e.to_string().contains("overflows"), "{e}");
        let e = HostTensor::new(&Device::Cpu, DType::U8, (usize::MAX, 2)).unwrap_err();
        assert!(e.to_string().contains("overflows"), "{e}");
        // a shape with a zero dimension is empty whatever the other dimensions are
        let t = HostTensor::new(&Device::Cpu, DType::U8, (0, usize::MAX)).unwrap();
        assert_eq!(t.len_bytes(), 0);
    }

    #[test]
    fn staged_memory_is_uploaded_by_into_tensor() {
        // the memory of devices that the host cannot write (CUDA), made by hand on the CPU
        let bytes = pattern(24, 3);
        let mut host = HostTensor {
            shape: (2, 3).into(),
            dtype: DType::F32,
            device: Device::Cpu,
            memory: Memory::Staged(vec![0; 24]),
        };
        host.bytes_mut().copy_from_slice(&bytes);
        assert_eq!(host.bytes(), bytes.as_slice());
        assert_eq!(host.len_bytes(), 24);
        let t = host.into_tensor().unwrap();
        assert_eq!(bytes_of_tensor(&t), bytes);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_metal_tensor_is_the_buffer_that_was_written() {
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let metal = device.as_metal_device().unwrap();
        let mut host = HostTensor::new(&device, DType::U8, 3000).unwrap();
        let ptr = host.bytes().as_ptr();
        host.bytes_mut().fill(9);
        let t = host.into_tensor().unwrap();
        let (storage, _) = t.storage_and_layout();
        let Storage::Metal(m) = &*storage else {
            panic!("not a Metal tensor")
        };
        // no copy: the storage is the shared buffer that was filled, of exactly the size asked
        assert_eq!(m.buffer().contents().cast_const(), ptr);
        assert_eq!(m.buffer().length(), 3000);
        assert_eq!(metal.allocator_stats().cache_bytes, 0);
    }
}

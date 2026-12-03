//! Borrowed views over the CPU storage of an [`AffineQTensor`](super::AffineQTensor).

use super::format::FloatElem;
use candle::{bail, DType, Layout, Result, Storage, WithDType};
use half::{bf16, f16};

/// Borrows the contiguous data of a CPU tensor as a typed slice.
pub(crate) fn cpu_slice<'a, T: WithDType>(
    storage: &'a Storage,
    layout: &Layout,
) -> Result<&'a [T]> {
    let Storage::Cpu(cpu) = storage else {
        bail!("affine quantization: expected a CPU tensor")
    };
    let data = T::cpu_storage_as_slice(cpu)?;
    match layout.contiguous_offsets() {
        Some((start, end)) => Ok(&data[start..end]),
        None => bail!("affine quantization: expected a contiguous tensor"),
    }
}

/// A borrowed slice of one of the supported float types (scales, biases).
#[derive(Clone, Copy)]
pub(crate) enum FloatSlice<'a> {
    F16(&'a [f16]),
    BF16(&'a [bf16]),
    F32(&'a [f32]),
}

impl<'a> FloatSlice<'a> {
    /// Borrows `storage` as a slice of `dtype` elements.
    pub(crate) fn new(dtype: DType, storage: &'a Storage, layout: &Layout) -> Result<Self> {
        Ok(match dtype {
            DType::F16 => Self::F16(cpu_slice(storage, layout)?),
            DType::BF16 => Self::BF16(cpu_slice(storage, layout)?),
            DType::F32 => Self::F32(cpu_slice(storage, layout)?),
            other => bail!("affine quantization: unsupported scale dtype {other:?}"),
        })
    }

    /// Converts `dst.len()` elements starting at `start` to `f32`.
    pub(crate) fn load_f32(&self, start: usize, dst: &mut [f32]) {
        let end = start + dst.len();
        match self {
            Self::F16(s) => f16::slice_to_f32(&s[start..end], dst),
            Self::BF16(s) => bf16::slice_to_f32(&s[start..end], dst),
            Self::F32(s) => dst.copy_from_slice(&s[start..end]),
        }
    }
}

/// Borrowed CPU view of a quantized weight matrix.
pub(crate) struct CpuQ<'a> {
    pub bits: usize,
    pub group_size: usize,
    pub n: usize,
    pub k: usize,
    /// Packed words, `[n, k * bits / 32]`.
    pub words: &'a [u32],
    /// `[n, k / group_size]`.
    pub scales: FloatSlice<'a>,
    /// `[n, k / group_size]`.
    pub biases: FloatSlice<'a>,
}

impl CpuQ<'_> {
    /// Words per weight row.
    #[inline]
    pub(crate) fn row_words(&self) -> usize {
        self.k * self.bits / 32
    }

    /// Groups per weight row.
    #[inline]
    pub(crate) fn row_groups(&self) -> usize {
        self.k / self.group_size
    }
}

use crate::linear_split;
use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, EncoderParam, Kernels,
    MetalKernelError, Output, Source,
};
use objc2_metal::MTLSize;

#[allow(clippy::too_many_arguments)]
pub fn call_reduce_contiguous(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    shape: &[usize],
    out_length: usize,
    input: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let length: usize = shape.iter().product();
    let num_dims = shape.len();
    let work_per_threadgroup = length / out_length;

    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "reduce {kernel_name} length={length} out_length={out_length}"
    );

    let shape: Vec<u32> = shape.iter().map(|&x| x as u32).collect();
    set_params!(
        encoder,
        (
            length as u32,
            num_dims as u32,
            shape.as_slice(),
            work_per_threadgroup as u32,
            &input,
            Output::new(output)
        )
    );

    let width = std::cmp::min(
        pipeline.max_total_threads_per_threadgroup(),
        (work_per_threadgroup / 2).next_power_of_two(),
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: out_length,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_reduce_strided(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    shape: &[usize],
    strides: &[usize],
    out_length: usize,
    input: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let length: usize = shape.iter().product();
    let num_dims = shape.len();
    let work_per_threadgroup = length / out_length;

    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "reduce_strided {kernel_name} length={length} out_length={out_length}"
    );

    let shape: Vec<u32> = shape.iter().map(|&x| x as u32).collect();
    let strides: Vec<u32> = strides.iter().map(|&x| x as u32).collect();
    set_params!(
        encoder,
        (
            length as u32,
            num_dims as u32,
            shape.as_slice(),
            strides.as_slice(),
            work_per_threadgroup as u32,
            &input,
            Output::new(output)
        )
    );

    let width = std::cmp::min(
        pipeline.max_total_threads_per_threadgroup(),
        (work_per_threadgroup / 2).next_power_of_two(),
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: out_length,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_last_softmax(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    length: usize,
    elements: usize,
    input: &Buffer,
    input_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let work_per_threadgroup = elements;

    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "softmax {kernel_name} length={length} elements={elements}"
    );

    set_params!(
        encoder,
        (
            length,
            work_per_threadgroup,
            (input, input_offset),
            Output::new(output)
        )
    );

    let out_length = length / work_per_threadgroup;

    let thread_group_count = MTLSize {
        width: out_length,
        height: 1,
        depth: 1,
    };

    let width = std::cmp::min(
        pipeline.max_total_threads_per_threadgroup(),
        (work_per_threadgroup / 2).next_power_of_two(),
    );

    let thread_group_size = MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_rms_norm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    length: usize,
    elements_to_sum: usize,
    eps: f32,
    input: &Buffer,
    input_offset: usize,
    alpha: &Buffer,
    alpha_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "rms_norm {kernel_name} length={length} elements_to_sum={elements_to_sum}"
    );

    set_params!(
        encoder,
        (
            length,
            elements_to_sum,
            (input, input_offset),
            Output::new(output),
            (alpha, alpha_offset),
            eps
        )
    );
    let work_per_threadgroup = elements_to_sum;

    let out_length = length / work_per_threadgroup;

    let thread_group_count = MTLSize {
        width: out_length,
        height: 1,
        depth: 1,
    };

    let width = std::cmp::min(
        pipeline.max_total_threads_per_threadgroup(),
        (work_per_threadgroup / 2).next_power_of_two(),
    );

    let thread_group_size = MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_layer_norm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    length: usize,
    elements_to_sum: usize,
    eps: f32,
    input: &Buffer,
    input_offset: usize,
    alpha: &Buffer,
    alpha_offset: usize,
    beta: &Buffer,
    beta_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "layer_norm {kernel_name} length={length} elements_to_sum={elements_to_sum}"
    );

    set_params!(
        encoder,
        (
            length,
            elements_to_sum,
            (input, input_offset),
            Output::new(output),
            (alpha, alpha_offset),
            (beta, beta_offset),
            eps
        )
    );

    let work_per_threadgroup = elements_to_sum;

    let out_length = length / work_per_threadgroup;

    let thread_group_count = MTLSize {
        width: out_length,
        height: 1,
        depth: 1,
    };

    let width = std::cmp::min(
        pipeline.max_total_threads_per_threadgroup(),
        (work_per_threadgroup / 2).next_power_of_two(),
    );

    let thread_group_size = MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_rope_i(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    bh: usize,
    td: usize,
    stride_b: usize,
    src: &Buffer,
    src_offset: usize,
    cos: &Buffer,
    cos_offset: usize,
    sin: &Buffer,
    sin_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "rope_i {kernel_name} bh={bh} td={td}");

    set_params!(
        encoder,
        (
            bh,
            td,
            stride_b,
            (src, src_offset),
            (cos, cos_offset),
            (sin, sin_offset),
            Output::new(output)
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, (bh * td) / 2);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_rope_thd(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    b: usize,
    t: usize,
    h: usize,
    d: usize,
    stride_b: usize,
    src: &Buffer,
    src_offset: usize,
    cos: &Buffer,
    cos_offset: usize,
    sin: &Buffer,
    sin_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "rope_thd {kernel_name} b={b} t={t} h={h} d={d}");

    set_params!(
        encoder,
        (
            b,
            t,
            h,
            d,
            stride_b,
            (src, src_offset),
            (cos, cos_offset),
            (sin, sin_offset),
            Output::new(output)
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, (b * t * h * d) / 2);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_rope(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    bh: usize,
    td: usize,
    d: usize,
    stride_b: usize,
    src: &Buffer,
    src_offset: usize,
    cos: &Buffer,
    cos_offset: usize,
    sin: &Buffer,
    sin_offset: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "rope {kernel_name} bh={bh} td={td} d={d}");

    set_params!(
        encoder,
        (
            bh,
            td,
            d,
            stride_b,
            (src, src_offset),
            (cos, cos_offset),
            (sin, sin_offset),
            Output::new(output)
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, (bh * td) / 2);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[derive(Debug)]
#[repr(C)]
struct RopeRowsParams {
    h: u32,
    t: u32,
    d: u32,
    max_pos: u32,
    n_pairs: u32,
}

impl EncoderParam for RopeRowsParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

/// Rotary embedding of `src` `[b, h, t, d]` with a start position per batch row (`pos` holds `b`
/// 32-bit integers, `u32` or `i32`): token `t` of row `i` is rotated with the position
/// `pos[i] + t` of the `[max_pos, d / 2]` `cos` / `sin` tables, rotate-half layout (the pairs are
/// `(j, j + d / 2)`). `kernel_name` is `rope_rows_{src dtype}_{table dtype}`, the tables are
/// either of the dtype of `src` or f32. A position outside the tables gives NaNs.
#[allow(clippy::too_many_arguments)]
pub fn call_rope_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    (b, h, t, d): (usize, usize, usize, usize),
    max_pos: usize,
    src: (&Buffer, usize),
    pos: (&Buffer, usize),
    cos: (&Buffer, usize),
    sin: (&Buffer, usize),
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let n_pairs = b * h * t * (d / 2);
    if (d & 1) == 1 {
        return Err(MetalKernelError::InvalidInput(format!(
            "rope_rows: the head size must be even, got {d}"
        )));
    }
    if [h, t, d, max_pos, n_pairs, b * h * t * d]
        .iter()
        .any(|&v| v > u32::MAX as usize)
    {
        return Err(MetalKernelError::InvalidInput(format!(
            "rope_rows: sizes are too large for 32-bit indexing: b={b} h={h} t={t} d={d} max_pos={max_pos}"
        )));
    }
    if n_pairs == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::Reduce, kernel_name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "rope_rows {kernel_name} b={b} h={h} t={t} d={d} max_pos={max_pos}"
    );

    let params = RopeRowsParams {
        h: h as u32,
        t: t as u32,
        d: d as u32,
        max_pos: max_pos as u32,
        n_pairs: n_pairs as u32,
    };
    set_params!(encoder, (params, src, pos, cos, sin, Output::new(output)));
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, n_pairs);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// The index of the largest value of every row of a matrix of `rows` rows of `n` values (`argmax_row_*`, see
/// `reduce.metal`): `dtype` is `"f32"`, `"f16"` or `"bf16"`; the lowest index wins ties and NaN is never the largest
/// (a row without a value above -inf gives 0). One dispatch of one threadgroup per row, nothing is allocated. The
/// indices are `u32` values in `output` (`rows` of them); `input` must be contiguous.
///
/// This is the argmax of a sampling step: the result stays on the device, where the embedding lookup of the next
/// step reads it, and may be written to host-visible memory, which the host reads without a copy once the work
/// has completed (see [`Commands::flush_async`](crate::metal::Commands::flush_async)).
#[allow(clippy::too_many_arguments)]
pub fn call_argmax_row(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: crate::DType,
    rows: usize,
    n: usize,
    input: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let name = match dtype {
        crate::DType::F32 => "argmax_row_f32",
        crate::DType::F16 => "argmax_row_f16",
        crate::DType::BF16 => "argmax_row_bf16",
        other => {
            return Err(MetalKernelError::InvalidInput(format!(
                "argmax_row: unsupported dtype {other:?} (f32, f16 or bf16)"
            )))
        }
    };
    if rows == 0 || n == 0 || rows > u32::MAX as usize || n > u32::MAX as usize / 2 {
        return Err(MetalKernelError::InvalidInput(format!(
            "argmax_row: {rows} rows of {n} values is not a valid size"
        )));
    }
    let pipeline =
        kernels.load_pipeline_with_defines_ref(device, Source::Reduce, None, name, None)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "{name} rows={rows} n={n}");
    // Wide loads (4 values) need every row to start at a multiple of 8 bytes.
    let wide = u32::from(
        (n * dtype.size_in_bytes()).is_multiple_of(8) && input.offset_in_bytes.is_multiple_of(8),
    );
    set_params!(encoder, (&input, Output::new(output), n as u32, wide));
    encoder.dispatch_thread_groups(
        MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            // A thread takes 4 values of a row at a time: no more threads than there are quads, and
            // whole simdgroups.
            width: n
                .div_ceil(4)
                .next_multiple_of(32)
                .clamp(32, 1024.min(pipeline.max_total_threads_per_threadgroup())),
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

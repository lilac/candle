use crate::linear_split;
use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, EncoderParam, Kernels,
    MetalKernelError, Output, Source,
};

#[allow(clippy::too_many_arguments)]
pub fn call_index_select(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    shape: &[usize],
    ids_size: usize,
    dim: usize,
    contiguous: bool,
    src_dims: &[usize],
    src_strides: &[usize],
    input: BufferOffset,
    ids: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let left_size: usize = shape[..dim].iter().product();
    let right_size: usize = shape[dim + 1..].iter().product();
    let src_dim_size = shape[dim];
    let dst_el = ids_size * left_size * right_size;

    let pipeline = kernels.load_pipeline(device, Source::Indexing, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();

    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "index_select {name} dim={dim} dst_el={dst_el}");

    set_params!(
        encoder,
        (
            dst_el,
            left_size,
            src_dim_size,
            right_size,
            ids_size,
            contiguous,
            src_dims,
            src_strides,
            &input,
            &ids,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, dst_el);

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_gather(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    shape: &[usize],
    ids_size: usize,
    dim: usize,
    input: BufferOffset,
    ids: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let left_size: usize = shape[..dim].iter().product();
    let right_size: usize = shape[dim + 1..].iter().product();
    let src_dim_size = shape[dim];
    let dst_el = ids_size * left_size * right_size;

    let pipeline = kernels.load_pipeline(device, Source::Indexing, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();

    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "gather {name} dim={dim} dst_el={dst_el}");

    set_params!(
        encoder,
        (
            dst_el,
            left_size,
            src_dim_size,
            right_size,
            ids_size,
            &input,
            &ids,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, dst_el);

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_scatter(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    src_shape: &[usize],
    dst_shape: &[usize],
    dim: usize,
    input: BufferOffset,
    ids: BufferOffset,
    output: BufferOffset,
) -> Result<(), MetalKernelError> {
    let left_size: usize = src_shape[..dim].iter().product();
    let right_size: usize = src_shape[dim + 1..].iter().product();
    let src_dim_size = src_shape[dim];
    let dst_el = left_size * right_size;
    let dst_dim_size = dst_shape[dim];

    let pipeline = kernels.load_pipeline(device, Source::Indexing, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();

    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "scatter {name} dim={dim} dst_el={dst_el}");

    set_params!(
        encoder,
        (
            dst_el,
            left_size,
            src_dim_size,
            right_size,
            dst_dim_size,
            &input,
            &ids,
            Output::from_buffer_offset(&output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, dst_el);

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_index_add(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    src_shape: &[usize],
    dst_shape: &[usize],
    ids_shape: &[usize],
    dim: usize,
    input: BufferOffset,
    ids: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let left_size: usize = src_shape[..dim].iter().product();
    let right_size: usize = src_shape[dim + 1..].iter().product();
    let src_dim_size = src_shape[dim];
    let dst_el = left_size * right_size;
    let dst_dim_size = dst_shape[dim];
    let ids_dim_size = ids_shape[0];

    let pipeline = kernels.load_pipeline(device, Source::Indexing, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();

    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "index_add {name} dim={dim} dst_el={dst_el}");

    set_params!(
        encoder,
        (
            dst_el,
            left_size,
            src_dim_size,
            right_size,
            dst_dim_size,
            ids_dim_size,
            &input,
            &ids,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, dst_el);

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[derive(Debug)]
#[repr(C)]
struct KvAppendRowsParams {
    h: u32,
    t: u32,
    row_words: u32,
    max_len: u32,
    n: u32,
    pad: u32,
    cache_strides: [i64; 3],
    src_strides: [i64; 3],
}

impl EncoderParam for KvAppendRowsParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

/// A `[batch, head, seq, dim]` tensor of the KV append kernel: buffer, start offset in bytes,
/// batch / head / seq strides in elements (the strides of the last dimension is 1).
#[derive(Debug, Clone, Copy)]
pub struct KvAppendOperand<'a> {
    pub buffer: &'a Buffer,
    pub offset_in_bytes: usize,
    pub strides: [usize; 3],
}

/// KV cache append with a start offset per batch row, in a single dispatch:
/// `cache[b, h, offsets[b] + t, :] = src[b, h, t, :]` for `src` `[b, h, t, d]` and `cache`
/// `[b, h, max_len, d]` (any element type of `elem_size` bytes, the bytes are copied).
/// `offsets` holds `b` 32-bit integers (`u32` or `i32`). A batch row whose offset is negative or
/// leaves no room for the `t` tokens (`offsets[b] + t > max_len`) is left untouched.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_append_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    (b, h, t, d): (usize, usize, usize, usize),
    max_len: usize,
    elem_size: usize,
    cache: KvAppendOperand,
    src: KvAppendOperand,
    offsets: (&Buffer, usize),
) -> Result<(), MetalKernelError> {
    if b * h * t * d == 0 {
        return Ok(());
    }
    // The widest word that divides the row, the offsets and the strides (in bytes)
    let bytes = |elems: usize| elems * elem_size;
    let aligned = |w: usize| {
        [cache, src]
            .iter()
            .all(|o| o.offset_in_bytes % w == 0 && o.strides.iter().all(|&s| bytes(s) % w == 0))
            && bytes(d) % w == 0
    };
    let (name, word) = if aligned(16) {
        ("kv_append_rows_w16", 16)
    } else if aligned(4) {
        ("kv_append_rows_w4", 4)
    } else if aligned(2) {
        ("kv_append_rows_w2", 2)
    } else {
        ("kv_append_rows_w1", 1)
    };
    let row_words = bytes(d) / word;
    let n = b * h * t * row_words;
    if [h, t, row_words, max_len, n]
        .iter()
        .any(|&v| v > u32::MAX as usize)
    {
        return Err(MetalKernelError::InvalidInput(format!(
            "kv_append_rows: sizes are too large for 32-bit indexing: b={b} h={h} t={t} d={d}"
        )));
    }
    let words = |strides: [usize; 3]| strides.map(|s| (bytes(s) / word) as i64);
    let params = KvAppendRowsParams {
        h: h as u32,
        t: t as u32,
        row_words: row_words as u32,
        max_len: max_len as u32,
        n: n as u32,
        pad: 0,
        cache_strides: words(cache.strides),
        src_strides: words(src.strides),
    };
    let pipeline = kernels.load_pipeline(device, Source::Indexing, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "kv_append_rows {name} b={b} h={h} t={t} d={d} max_len={max_len}"
    );
    set_params!(
        encoder,
        (
            params,
            (src.buffer, src.offset_in_bytes),
            offsets,
            Output::with_offset(cache.buffer, cache.offset_in_bytes)
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, n);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

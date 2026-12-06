//! Do the neural-accelerator kernels (`affine_quantized_nax.metal`, `gemm_nax.metal`) read or write outside of the
//! buffers they are given?
//!
//! The shader validation layer of Metal (`MTL_SHADER_VALIDATION=1`) reports "Invalid device store/load" inside the
//! matrix-vector kernel `affine_qmv_nax` (and its results then contain zero regions or garbage). Whether that is the
//! layer or the kernel cannot be settled with the layer, and not with a "guard page" either: an access of a GPU kernel
//! to memory that no buffer covers does not fault on the systems that have these accelerators
//! (`gpu_does_not_fault_on_invalid_addresses`). This module settles it with accounting that does not depend on either:
//!
//! * the sources of the kernels with a check at EVERY access of device memory (made from the shipped sources by text
//!   patches that are asserted to match, so that the kernels themselves stay as they are, see `patches.rs`): the
//!   address of each load and store of each thread is compared with the extent of the buffer it must stay in, and
//!   with the alignment the access needs; a violation is counted in a report buffer, per access site, with the first
//!   offender (threadgroup, simdgroup, lane, offset). The checks run on the real kernels (the multiplies of the
//!   accelerators included) without any validation layer, over matrices of shapes, formats and fusions
//!   (`affine_kernels_stay_in_bounds_*`, `gemm_nax_stays_in_bounds_*`) and over every number of rows and of columns
//!   (`every_row_and_column_count_stays_in_bounds_*`);
//! * an audit of the patched sources: every access of device and threadgroup memory is checked, but those in the helpers
//!   whose callers check the pointer they pass (`every_access_of_the_kernels_is_checked`, with a negative control);
//! * mutants: the same builds with one access site displaced (`mut_site` / `mut_bytes` of the bounds the host
//!   passes): the check of that site must report it, and no other site may (`displaced_*_sites_are_reported`: the
//!   negative control, which proves for every site that the check is reached and can see);
//! * the same results with the checks and without (the checks do not change what the kernels compute), and with
//!   poisoned and with clean surroundings of the operands, with the result's surroundings untouched;
//! * the shipped kernels with their operands inside of one arena of 96 MB, every byte outside of the result checked
//!   afterwards (`shipped_kernels_store_only_in_the_result`);
//! * the validation layer itself on a build without the multiplies of the accelerators (the addresses and control flow
//!   stay), with a displaced site as its negative control, and on the shipped kernels and the kernels of every GPU as
//!   controls (`nax_kernels_under_shader_validation`; the controls with MLX's kernels are in `NAX_BOUNDS.md`).
//!
//! `NAX_BOUNDS.md` has the findings and how to run it all.

use super::*;
use crate::metal::{ComputePipeline, Function};
use objc2_metal::MTLLanguageVersion;
use std::collections::BTreeMap;

mod patches;

use patches::{affine_source, gemm_source, Build, NaxBounds, CHECKED, NO_MUTANT, SHIPPED};

/// Whether the accelerators are in use here and the tests of this module apply: they compare the shipped
/// kernels with builds of their own, which are compiled with the fast math that the libraries of the host have
/// by default (`CANDLE_METAL_ENABLE_FAST_MATH=0` makes the host compile without it and the results differ).
fn nax_here(device: &Device) -> bool {
    nax_supported(device) && crate::utils::get_env_bool("CANDLE_METAL_ENABLE_FAST_MATH", true)
}

// ---------------------------------------------------------------------------------------------
// The platform: what an access outside of every buffer does
// ---------------------------------------------------------------------------------------------

/// The sources of the access sites, in the order of their numbers (the report has one record per site).
const SITES: [&str; 32] = [
    "vector: x (norm pass)",
    "vector: x",
    "vector: norm weight",
    "vector: weights (16 bytes)",
    "vector: weights (words)",
    "vector: scales",
    "vector: biases",
    "vector: residual (gated)",
    "vector: result (gated)",
    "vector: bias",
    "vector: residual",
    "vector: result",
    "tile: x",
    "tile: x (rows)",
    "tile: scales",
    "tile: biases",
    "tile: weights",
    "tile: bias",
    "tile: residual",
    "tile: result",
    "gemm: A",
    "gemm: A (rows)",
    "gemm: B",
    "gemm: B (rows)",
    "gemm: D (vector)",
    "gemm: D (elements)",
    "vector: partial results (threadgroup, write)",
    "vector: partial results (threadgroup, read)",
    "vector: sums of squares (threadgroup, write)",
    "vector: sums of squares (threadgroup, read)",
    "tile: decoded weights (threadgroup, write)",
    "tile: decoded weights (threadgroup, read)",
];

const V_X_NORM: u32 = 0;
const V_X: u32 = 1;
const V_NORM_W: u32 = 2;
const V_W16: u32 = 3;
const V_W_WORDS: u32 = 4;
const V_SCALES: u32 = 5;
const V_BIASES: u32 = 6;
const V_RES_GATED: u32 = 7;
const V_Y_GATED: u32 = 8;
const V_BIAS: u32 = 9;
const V_RES: u32 = 10;
const V_Y: u32 = 11;
const T_X: u32 = 12;
const T_X_ROWS: u32 = 13;
const T_SCALES: u32 = 14;
const T_BIASES: u32 = 15;
const T_W: u32 = 16;
const T_BIAS: u32 = 17;
const T_RES: u32 = 18;
const T_Y: u32 = 19;
const G_A: u32 = 20;
const G_A_ROWS: u32 = 21;
const G_B: u32 = 22;
const G_B_ROWS: u32 = 23;
const G_D_VEC: u32 = 24;
const G_D_ELEMS: u32 = 25;
const V_PS_W: u32 = 26;
const V_PS_R: u32 = 27;
const V_SUMS_W: u32 = 28;
const V_SUMS_R: u32 = 29;
const T_WS_W: u32 = 30;
const T_WS_R: u32 = 31;

/// Words of the report: 8 of totals, then 8 per site.
const REPORT_WORDS: usize = 8 + 8 * SITES.len();

/// What the report says about a site: how many accesses violated, and the first offender.
#[derive(Clone, Debug, Default, PartialEq)]
struct Violation {
    count: u32,
    /// Offset of the access from the start of its buffer (as a signed value), in bytes.
    offset: i64,
    threadgroup: (u32, u32, u32),
    simdgroup: u32,
    lane: u32,
    /// 1: outside of the buffer, 2: misaligned, 3: both.
    kind: u32,
    bytes: u32,
    len: u32,
}

fn parse_report(report: &[u32]) -> BTreeMap<u32, Violation> {
    let mut found = BTreeMap::new();
    for site in 0..SITES.len() {
        let r = &report[8 + 8 * site..16 + 8 * site];
        if r[0] == 0 {
            continue;
        }
        let who = (r[3] as u64) | ((r[4] as u64) << 32);
        found.insert(
            site as u32,
            Violation {
                count: r[0],
                offset: (r[1] as u64 | ((r[2] as u64) << 32)) as i64,
                threadgroup: (
                    (who & 0xFFFF) as u32,
                    ((who >> 16) & 0xFFFF) as u32,
                    ((who >> 32) & 0xFF) as u32,
                ),
                simdgroup: ((who >> 40) & 0xFF) as u32,
                lane: ((who >> 48) & 0xFF) as u32,
                kind: r[5],
                bytes: r[6],
                len: r[7],
            },
        );
    }
    found
}

fn describe(found: &BTreeMap<u32, Violation>) -> String {
    found
        .iter()
        .map(|(site, v)| {
            format!(
                "site {site} ({}): {} accesses {} the buffer ({} bytes), first at offset {} of {} bytes by {} bytes, threadgroup {:?} simdgroup {} lane {}",
                SITES[*site as usize],
                v.count,
                match v.kind {
                    1 => "outside of",
                    2 => "misaligned in",
                    _ => "outside of and misaligned in",
                },
                v.len,
                v.offset,
                v.len,
                v.bytes,
                v.threadgroup,
                v.simdgroup,
                v.lane
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------------------------
// The checked sources
// ---------------------------------------------------------------------------------------------

fn msl_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat",
        _ => "float",
    }
}

/// A library of a checked (or otherwise patched) source for a format, and the pipelines made from it.
struct Patched {
    device: Device,
    source: String,
    defines: String,
    library: crate::Library,
    pipelines: std::cell::RefCell<std::collections::HashMap<String, ComputePipeline>>,
}

impl Patched {
    fn new(device: &Device, source: &str, defines: String) -> Self {
        let options = compile_options();
        let library = device
            .new_library_with_source(&format!("{defines}\n{source}"), Some(&options))
            .unwrap_or_else(|e| panic!("the source does not build: {e}"));
        Self {
            device: device.clone(),
            source: source.to_string(),
            defines,
            library,
            pipelines: Default::default(),
        }
    }

    fn pipeline(&self, name: &str, constants: Vec<(usize, Value)>) -> ComputePipeline {
        let key = format!("{name} {constants:?}");
        if let Some(p) = self.pipelines.borrow().get(&key) {
            return p.clone();
        }
        let function: Function = self
            .library
            .get_function(name, Some(&ConstantValues::new(constants)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let pipeline = self
            .device
            .new_compute_pipeline_state_with_function(&function)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        self.pipelines.borrow_mut().insert(key, pipeline.clone());
        pipeline
    }
}

impl std::fmt::Debug for Patched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Patched({} bytes, {:?})",
            self.source.len(),
            self.defines
        )
    }
}

fn act_constant(act: AffineAct) -> u16 {
    match act {
        AffineAct::None => 0,
        AffineAct::GatedSilu => 1,
        AffineAct::GeluErf => 2,
        AffineAct::Silu => 3,
    }
}

fn compile_options() -> objc2::rc::Retained<MTLCompileOptions> {
    let options = MTLCompileOptions::new();
    // As the library of the host: fast math (the default of `CANDLE_METAL_ENABLE_FAST_MATH`), Metal 4.
    options.setMathMode(MTLMathMode::Fast);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    options
}

/// Everything that a checked run needs from the host: where the buffers are, which kernel.
struct Operands<'a> {
    w: &'a Buffer,
    scales: &'a Buffer,
    biases: &'a Buffer,
    x: &'a Buffer,
    out: &'a Buffer,
    norm_weight: Option<&'a Buffer>,
    bias: Option<&'a Buffer>,
    residual: Option<&'a Buffer>,
    /// Bytes from the start of each buffer to the data (all aligned to 256 bytes, as the allocator of the host
    /// aligns buffers).
    offsets: [usize; 8],
}

fn report_buffer(device: &Device) -> Buffer {
    zero_buffer(device, 4 * REPORT_WORDS)
}

fn read_report(report: &Buffer) -> BTreeMap<u32, Violation> {
    parse_report(&read::<u32>(report, REPORT_WORDS))
}

/// The two kernels that take `AffineQuantSpec`s (vector and tile), checked.
struct CheckedAffine {
    patched: Patched,
    spec: AffineQuantSpec,
    build: Build,
}

impl CheckedAffine {
    fn new(device: &Device, spec: AffineQuantSpec) -> Self {
        Self::with_build(device, spec, CHECKED)
    }

    fn with_build(device: &Device, spec: AffineQuantSpec, build: Build) -> Self {
        let defines = format!(
            "#define AFFINE_BITS {}\n#define AFFINE_GROUP {}\n#define AFFINE_T {}\n#define AFFINE_S {}\n",
            spec.bits,
            spec.group_size,
            msl_name(spec.dtype),
            msl_name(spec.scale_dtype)
        );
        Self {
            patched: Patched::new(device, &affine_source(build), defines),
            spec,
            build,
        }
    }

    fn bounds(
        &self,
        (m, n, k): (usize, usize, usize),
        fusion: &AffineFusion,
        mutant: Option<(u32, i64)>,
    ) -> NaxBounds {
        let spec = self.spec;
        let n_out = fusion.out_columns(n);
        let t = dtype_size(spec.dtype) as u64;
        let s = dtype_size(spec.scale_dtype) as u64;
        let (mut_site, mut_bytes) = mutant.unwrap_or((NO_MUTANT, 0));
        NaxBounds {
            len: [
                (n * k * spec.bits / 8) as u64,
                (n * (k / spec.group_size)) as u64 * s,
                (n * (k / spec.group_size)) as u64 * s,
                (m * k) as u64 * t,
                (m * n_out) as u64 * t,
                k as u64 * t,
                n_out as u64 * t,
                (m * n_out) as u64 * t,
            ],
            mut_site,
            pad: 0,
            mut_bytes,
        }
    }

    /// Encodes a product of the matrix-vector kernel (`plan` = `Plan::Nax`) or the tile kernel (`Plan::NaxTile`)
    /// with every access checked. `norm_first` is the host's `m > 16` unless the test says otherwise.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        enc: &ComputeCommandEncoder,
        plan: Plan,
        (m, n, k): (usize, usize, usize),
        fusion: &AffineFusion,
        norm_first: bool,
        eps: f32,
        ops: &Operands,
        report: &Buffer,
        mutant: Option<(u32, i64)>,
    ) {
        let bounds = self.bounds((m, n, k), fusion, mutant);
        let (ki, ni, mi) = (k as i32, n as i32, m as i32);
        match plan {
            Plan::Nax { wk, bn } => {
                let name = format!("affine_qmv_nax_wk{wk}_bn{bn}");
                let pipeline = self.patched.pipeline(
                    &name,
                    vec![
                        (1, Value::Bool(fusion.norm)),
                        (2, Value::U16(act_constant(fusion.act))),
                        (3, Value::Bool(fusion.bias)),
                        (4, Value::Bool(fusion.residual)),
                        (7, Value::Bool(fusion.norm && norm_first)),
                    ],
                );
                enc.set_compute_pipeline_state(&pipeline);
                enc.set_input_buffer(0, Some(ops.w), ops.offsets[0]);
                enc.set_input_buffer(1, Some(ops.scales), ops.offsets[1]);
                enc.set_input_buffer(2, Some(ops.biases), ops.offsets[2]);
                enc.set_input_buffer(3, Some(ops.x), ops.offsets[3]);
                enc.set_output_buffer(4, Some(ops.out), ops.offsets[4]);
                enc.set_bytes(5, &ki);
                enc.set_bytes(6, &ni);
                enc.set_bytes(7, &mi);
                if let (true, Some(b)) = (fusion.norm, ops.norm_weight) {
                    enc.set_input_buffer(12, Some(b), ops.offsets[5]);
                    enc.set_bytes(13, &eps);
                }
                if let (true, Some(b)) = (fusion.bias, ops.bias) {
                    enc.set_input_buffer(14, Some(b), ops.offsets[6]);
                }
                if let (true, Some(b)) = (fusion.residual, ops.residual) {
                    enc.set_input_buffer(15, Some(b), ops.offsets[7]);
                }
                if self.build.checks {
                    enc.set_bytes(28, &bounds);
                    enc.set_output_buffer(29, Some(report), 0);
                }
                let columns = if fusion.act == AffineAct::GatedSilu {
                    n / 2 / 16
                } else {
                    n / bn
                };
                enc.dispatch_thread_groups(
                    MTLSize {
                        width: columns,
                        height: m.div_ceil(16),
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: wk,
                        depth: 1,
                    },
                );
            }
            Plan::NaxTile { bm } => {
                let name = format!("affine_qmm_t_nax_{bm}x64");
                let pipeline = self.patched.pipeline(
                    &name,
                    vec![
                        (2, Value::U16(act_constant(fusion.act))),
                        (3, Value::Bool(fusion.bias)),
                        (4, Value::Bool(fusion.residual)),
                        (5, Value::Bool(m % bm == 0)),
                        (6, Value::Bool(n % 64 == 0)),
                    ],
                );
                enc.set_compute_pipeline_state(&pipeline);
                enc.set_input_buffer(0, Some(ops.w), ops.offsets[0]);
                enc.set_input_buffer(1, Some(ops.scales), ops.offsets[1]);
                enc.set_input_buffer(2, Some(ops.biases), ops.offsets[2]);
                enc.set_input_buffer(3, Some(ops.x), ops.offsets[3]);
                enc.set_output_buffer(4, Some(ops.out), ops.offsets[4]);
                enc.set_bytes(5, &ki);
                enc.set_bytes(6, &ni);
                enc.set_bytes(7, &mi);
                if let (true, Some(b)) = (fusion.bias, ops.bias) {
                    enc.set_input_buffer(14, Some(b), ops.offsets[6]);
                }
                if let (true, Some(b)) = (fusion.residual, ops.residual) {
                    enc.set_input_buffer(15, Some(b), ops.offsets[7]);
                }
                if self.build.checks {
                    enc.set_bytes(28, &bounds);
                    enc.set_output_buffer(29, Some(report), 0);
                }
                enc.dispatch_thread_groups(
                    MTLSize {
                        width: n.div_ceil(64),
                        height: m.div_ceil(bm),
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 2,
                        depth: 2,
                    },
                );
            }
            other => panic!("not a neural-accelerator plan: {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------

/// A buffer with `lead` bytes of `fill` before the data and `PAD` bytes after it, and the offset of the data.
fn surrounded(device: &Device, data: &[u8], lead: usize, fill: u8) -> (Buffer, usize) {
    let mut bytes = vec![fill; lead + data.len() + PAD];
    bytes[lead..lead + data.len()].copy_from_slice(data);
    (
        device
            .new_buffer_with_data(
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                RESOURCE_OPTIONS,
            )
            .unwrap(),
        lead,
    )
}

/// One product of the matrix-vector or tile kernel with its operands in buffers of the given surroundings.
struct AffineProduct {
    spec: AffineQuantSpec,
    m: usize,
    n: usize,
    k: usize,
    fusion: AffineFusion,
    plan: Plan,
    norm_first: bool,
    q: HostQ,
    p: FusedProblem,
    x: Vec<f64>,
}

impl AffineProduct {
    fn random(
        rng: &mut Rng,
        spec: AffineQuantSpec,
        (m, n, k): (usize, usize, usize),
        fusion: AffineFusion,
        plan: Plan,
        norm_first: bool,
    ) -> Self {
        let n_out = fusion.out_columns(n);
        let q = HostQ::random(rng, spec, n, k);
        let p = FusedProblem::random(rng, spec, m, k, n_out);
        let x = p.x.clone();
        Self {
            spec,
            m,
            n,
            k,
            fusion,
            plan,
            norm_first,
            q,
            p,
            x,
        }
    }

    fn n_out(&self) -> usize {
        self.fusion.out_columns(self.n)
    }

    /// The operands in buffers whose surroundings are `fill`; `leads` are the bytes before w, scales, biases, x,
    /// out, norm weight, bias, residual.
    fn operands(&self, device: &Device, leads: [usize; 8], fill: u8) -> (Vec<Buffer>, [usize; 8]) {
        let spec = self.spec;
        let bytes = [
            as_bytes(&self.q.words),
            dtype_bytes(spec.scale_dtype, &self.q.scales),
            dtype_bytes(spec.scale_dtype, &self.q.biases),
            dtype_bytes(spec.dtype, &self.x),
            vec![0u8; self.m * self.n_out() * dtype_size(spec.dtype)],
            dtype_bytes(spec.dtype, &self.p.norm_weight),
            dtype_bytes(spec.dtype, &self.p.bias),
            dtype_bytes(spec.dtype, &self.p.residual),
        ];
        let mut buffers = Vec::new();
        let mut offsets = [0usize; 8];
        for (i, data) in bytes.iter().enumerate() {
            let (b, o) = surrounded(device, data, leads[i], fill);
            buffers.push(b);
            offsets[i] = o;
        }
        (buffers, offsets)
    }

    /// Runs the shipped kernel; returns the bytes of the result and whether the surroundings of the result are intact.
    fn run_unchecked(
        &self,
        device: &Device,
        kernels: &Kernels,
        leads: [usize; 8],
        fill: u8,
    ) -> (Vec<u8>, bool) {
        let (b, o) = self.operands(device, leads, fill);
        let at = |i: usize| BufferOffset {
            buffer: &b[i],
            offset_in_bytes: o[i],
        };
        let args = AffineFusionArgs {
            norm_weight: self.fusion.norm.then(|| at(5)),
            norm_eps: self.p.eps,
            bias: self.fusion.bias.then(|| at(6)),
            residual: self.fusion.residual.then(|| at(7)),
        };
        run(device, |encoder| {
            dispatch_matmul(
                device,
                &encoder,
                kernels,
                self.spec,
                self.plan,
                (self.m, self.n, self.k),
                at(3),
                (at(0), at(1), at(2)),
                None,
                Some((&self.fusion, &args)),
                at(4),
                None,
            )
        });
        let out_bytes = self.m * self.n_out() * dtype_size(self.spec.dtype);
        let all = read::<u8>(&b[4], o[4] + out_bytes + PAD);
        let intact = all[..o[4]].iter().all(|&v| v == fill)
            && all[o[4] + out_bytes..].iter().all(|&v| v == fill);
        (all[o[4]..o[4] + out_bytes].to_vec(), intact)
    }

    /// Runs the checked kernel (with `mutant` displacing one site); returns the bytes of the result, whether the
    /// surroundings of the result are intact, and the report.
    fn run_checked(
        &self,
        device: &Device,
        checked: &CheckedAffine,
        leads: [usize; 8],
        fill: u8,
        mutant: Option<(u32, i64)>,
    ) -> (Vec<u8>, bool, BTreeMap<u32, Violation>) {
        let (b, o) = self.operands(device, leads, fill);
        let report = report_buffer(device);
        let ops = Operands {
            w: &b[0],
            scales: &b[1],
            biases: &b[2],
            x: &b[3],
            out: &b[4],
            norm_weight: Some(&b[5]),
            bias: Some(&b[6]),
            residual: Some(&b[7]),
            offsets: o,
        };
        run(device, |encoder| {
            let enc: &ComputeCommandEncoder = encoder.as_ref();
            checked.encode(
                enc,
                self.plan,
                (self.m, self.n, self.k),
                &self.fusion,
                self.norm_first,
                self.p.eps,
                &ops,
                &report,
                mutant,
            );
            Ok(())
        });
        let out_bytes = self.m * self.n_out() * dtype_size(self.spec.dtype);
        let all = read::<u8>(&b[4], o[4] + out_bytes + PAD);
        let intact = all[..o[4]].iter().all(|&v| v == fill)
            && all[o[4] + out_bytes..].iter().all(|&v| v == fill);
        (
            all[o[4]..o[4] + out_bytes].to_vec(),
            intact,
            read_report(&report),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------------------------

fn f16_spec(bits: usize, group_size: usize) -> AffineQuantSpec {
    AffineQuantSpec {
        bits,
        group_size,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    }
}

/// A first look: the checked kernels build, give the shipped kernel's results, and report nothing for a few products.
#[test]
fn checked_kernels_smoke() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(0x4A11);
    let none = AffineFusion::default();
    let cases = [
        (
            f16_spec(4, 64),
            (94usize, 1536usize, 384usize),
            Plan::Nax { wk: 8, bn: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (7, 64, 128),
            Plan::Nax { wk: 4, bn: 16 },
            none,
        ),
        (
            f16_spec(8, 128),
            (130, 256, 256),
            Plan::NaxTile { bm: 32 },
            none,
        ),
        (
            f16_spec(3, 32),
            (37, 128, 128),
            Plan::NaxTile { bm: 64 },
            none,
        ),
    ];
    for (spec, mnk, plan, fusion) in cases {
        let checked = CheckedAffine::new(&device, spec);
        let product = AffineProduct::random(&mut rng, spec, mnk, fusion, plan, mnk.0 > 16);
        let leads = [PAD; 8];
        let (want, intact) = product.run_unchecked(&device, &kernels, leads, 0xFF);
        assert!(intact);
        let (got, intact, report) = product.run_checked(&device, &checked, leads, 0xFF, None);
        assert!(
            intact,
            "{plan:?} {mnk:?}: a checked kernel wrote around its output"
        );
        assert!(
            report.is_empty(),
            "{plan:?} {mnk:?}:\n{}",
            describe(&report)
        );
        assert!(
            got == want,
            "{plan:?} {mnk:?}: the checked kernel gives other results"
        );
        eprintln!("[nax_bounds] {plan:?} {mnk:?}: ok");
    }
}

/// Displaced far outside of any buffer: loads read zeros there and stores are dropped (see
/// `gpu_does_not_fault_on_invalid_addresses`), so that a mutant cannot hurt anything.
const FAR: i64 = 1 << 40;

/// The kernels read and write inside of their buffers for the shapes they are given; the planner gives them only shapes
/// that they cover: 50000 random products (any number of rows, any N and K, 1 to 8 bits, every fusion), and wherever it
/// names a kernel of the accelerators, K, N and the format are what that kernel needs (K a multiple of 128 for the
/// matrix-vector kernel, of 64 for the tile kernel, N a multiple of the columns of a threadgroup, 2 to 6 or 8 bits, and
/// for the gated activation N a multiple of 32).
#[test]
fn the_planner_gives_the_kernels_of_the_accelerators_only_shapes_they_cover() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let mut rng = Rng(0x4A80);
    let (mut vectors, mut tiles) = (0, 0);
    for _ in 0..50000 {
        let bits = pick(&mut rng, &[1usize, 2, 3, 4, 5, 6, 8]);
        let group_size = pick(&mut rng, &[32usize, 64, 128]);
        let dtype = pick(&mut rng, &[DType::F16, DType::BF16, DType::F32]);
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let m = 1 + (rng.next_u64() % 600) as usize;
        let n = match rng.next_u64() % 3 {
            0 => 1 + (rng.next_u64() % 5000) as usize,
            1 => 16 * (1 + (rng.next_u64() % 400) as usize),
            _ => 64 * (1 + (rng.next_u64() % 100) as usize),
        };
        let k = match rng.next_u64() % 3 {
            0 => group_size * (1 + (rng.next_u64() % 100) as usize),
            1 => 64 * (1 + (rng.next_u64() % 50) as usize),
            _ => 128 * (1 + (rng.next_u64() % 25) as usize),
        };
        if !k.is_multiple_of(group_size) {
            continue;
        }
        let none = AffineFusion::default();
        let fusion = match rng.next_u64() % 6 {
            0 => none,
            1 => AffineFusion { norm: true, ..none },
            2 => AffineFusion {
                act: AffineAct::GatedSilu,
                residual: rng.next_u64().is_multiple_of(2),
                ..none
            },
            3 => AffineFusion {
                bias: true,
                act: AffineAct::GeluErf,
                ..none
            },
            4 => AffineFusion {
                residual: true,
                act: AffineAct::Silu,
                ..none
            },
            _ => AffineFusion {
                norm: true,
                bias: true,
                residual: true,
                ..none
            },
        };
        // The product the host runs for `fusion` (nothing fused is the plain product).
        let name = if fusion.is_none() {
            affine_matmul_t_kernel_name(&device, spec, (m, n, k))
        } else if affine_fused_matmul_supported(&device, spec, (m, n, k), &fusion) {
            affine_fused_matmul_kernel_name(&device, spec, (m, n, k), &fusion)
        } else {
            continue;
        };
        let what = format!("{name}: {spec:?} m={m} n={n} k={k} {fusion:?}");
        let n_out = fusion.out_columns(n);
        if let Some(rest) = name.strip_prefix("affine_qmv_nax_wk") {
            vectors += 1;
            let bn: usize = rest.split("_bn").nth(1).unwrap().parse().unwrap();
            assert!(matches!(bits, 2..=6 | 8), "{what}");
            assert!(k.is_multiple_of(128), "{what}");
            if fusion.act == AffineAct::GatedSilu {
                assert!(n.is_multiple_of(32) && bn == 32 && !fusion.bias, "{what}");
            } else {
                assert!(n_out.is_multiple_of(bn) && n.is_multiple_of(bn), "{what}");
            }
            assert!(spec.dtype != DType::BF16, "{what}");
            assert!(!fusion.norm || m <= 128, "{what}");
        } else if name.starts_with("affine_qmm_t_nax_") {
            tiles += 1;
            assert!(matches!(bits, 2..=6 | 8), "{what}");
            assert!(k.is_multiple_of(64), "{what}");
            assert!(!fusion.norm && fusion.act != AffineAct::GatedSilu, "{what}");
            assert!(spec.dtype != DType::BF16, "{what}");
        }
    }
    eprintln!("[nax_bounds] planner: {vectors} matrix-vector and {tiles} tile products, every one covered by its kernel");
    assert!(vectors > 1000 && tiles > 1000);
}

/// The arrays of threadgroup memory of the checked build start as NaN, so that a read of what no thread wrote shows in
/// the result: with the read of the partial results displaced into the unused slots of the array (and, for the tile
/// kernel, into the padding of the rows of the decoded tile) the result has NaN where it has none otherwise.
#[test]
fn a_read_of_unwritten_threadgroup_memory_shows_in_the_result() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let mut rng = Rng(0x4A90);
    let spec = f16_spec(4, 64);
    let checked = CheckedAffine::new(&device, spec);
    let nans = |bytes: &[u8]| {
        bytes
            .chunks(2)
            .filter(|c| {
                let v = u16::from_le_bytes([c[0], c[1]]);
                (v & 0x7C00) == 0x7C00 && (v & 0x03FF) != 0
            })
            .count()
    };
    for (site, plan, mnk, displacement) in [
        // 16 rows of 32 columns: the 8 simdgroups' partial results, 512 values each of 32 lanes; displaced by 512 values
        // = the 64 unused slots of each block.
        (
            V_PS_R,
            Plan::Nax { wk: 8, bn: 32 },
            (20usize, 64usize, 256usize),
            2048i64,
        ),
        // The decoded tile: rows of 64 values and 8 of padding (BKp = 72 values of 2 bytes): a read 128 bytes on, past the
        // 64 values of the row, is padding.
        (T_WS_R, Plan::NaxTile { bm: 32 }, (50, 100, 128), 128),
    ] {
        let product =
            AffineProduct::random(&mut rng, spec, mnk, AffineFusion::default(), plan, false);
        let (clean, _, found) = product.run_checked(&device, &checked, [PAD; 8], 0xFF, None);
        assert!(
            found.is_empty() && nans(&clean) == 0,
            "{plan:?}: NaN in the result without the mutant"
        );
        let (mutated, _, _) = product.run_checked(
            &device,
            &checked,
            [PAD; 8],
            0xFF,
            Some((site, displacement)),
        );
        let count = nans(&mutated);
        eprintln!("[nax_bounds] {plan:?}: {count} NaN in the result with the read of site {site} displaced by {displacement} bytes");
        assert!(
            count > 0,
            "{plan:?}: a read of unwritten threadgroup memory does not show in the result"
        );
    }
}

/// Whether `line` (of a kernel source) names a load or a store of device or threadgroup memory: a dereference through
/// a cast to a `device` or `threadgroup` pointer, or an index of one of the pointers of the kernels.
fn touches_memory(line: &str, pointers: &[&str]) -> bool {
    if [
        "*(const device",
        "*(device",
        "*(const threadgroup",
        "*(threadgroup",
    ]
    .iter()
    .any(|c| line.contains(c))
    {
        return true;
    }
    // `name[`, not part of a longer name (`ct_a[`, `sq[`, ...).
    pointers.iter().any(|name| {
        line.match_indices(&format!("{name}[")).any(|(i, _)| {
            line[..i]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
        })
    })
}

/// Every access of device and threadgroup memory of the patched sources goes through a check, but those that are inside
/// of the helpers that take a pointer which the caller has checked (and the accesses to registers that look the same).
/// A new access in a kernel must get a check (a patch in `patches.rs`) or, if its pointer is checked by every caller, a
/// line here.
#[test]
fn every_access_of_the_kernels_is_checked() {
    const CHECKED_BY_THE_CALLER: [&str; 17] = [
        // `nax_load8` and `nax_store8`: x, the norm weight, the decoded tile (sites 0, 1, 2, 30).
        "const vec<T, 4> a = *(const device vec<T, 4>*)p;",
        "const vec<T, 4> b = *(const device vec<T, 4>*)(p + 4);",
        "return *(const device vec<T, 8>*)p;",
        "*(threadgroup vec<T, 4>*)p = a;",
        "*(threadgroup vec<T, 4>*)(p + 4) = b;",
        "*(threadgroup vec<T, 8>*)p = v;",
        // `nax_dequantize8`: the weights of the tile kernel (site 16).
        "const uint word = *(const device uint*)p;",
        "const uint2 words = *(const device uint2*)p;",
        "bits |= ulong(p[i]) << (8 * i);",
        // The fragments in registers.
        "dst[4 * r + j] = v[j];",
        "ct_a[i] = A[i];",
        // The loops that fill the arrays of threadgroup memory with NaN, up to the size of the array (of the build with checks).
        "Ps[i] = NAN;",
        "Ws[i] = static_cast<T>(NAN);",
        // The declarations of the arrays of threadgroup memory.
        "threadgroup float Ps[(WK - 1) * part * 32];",
        "threadgroup T Ws[BN * BKp];",
        // (the two overloads of the load that take a `NaxChk`: the check is in the helper)
        "const vec<T, 4> v = *(const device vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        "const vec<T, 4> v = *(const threadgroup vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
    ];
    let mut unchecked = Vec::new();
    // The names of the pointers of each source (`D` is the result of the dense product and the accumulators of the others).
    const AFFINE_POINTERS: [&str; 19] = [
        "norm_w",
        "bias_v",
        "res",
        "x",
        "y",
        "w",
        "scales",
        "biases",
        "wt",
        "p",
        "Ps",
        "Ws",
        "norm_sums",
        "yp",
        "sp",
        "bp",
        "wd",
        "src",
        "dst",
    ];
    const GEMM_POINTERS: [&str; 8] = ["A", "B", "D", "As", "Bs", "Dp", "src", "dst"];
    for (name, source, pointers) in [
        (
            "affine_quantized_nax.metal",
            affine_source(CHECKED),
            &AFFINE_POINTERS[..],
        ),
        ("gemm_nax.metal", gemm_source(CHECKED), &GEMM_POINTERS[..]),
    ] {
        // (the prelude of the checks is not part of the kernels)
        let kernels = &source[source.find("// ---- bounds-check build").map_or(0, |_| 0)..];
        for (n, line) in kernels.lines().enumerate() {
            let line = line.trim();
            if line.starts_with("//") || !touches_memory(line, pointers) {
                continue;
            }
            let checked = ["NAXD(", "NAXT(", "nax_probe("]
                .iter()
                .any(|c| line.contains(c))
                || CHECKED_BY_THE_CALLER.contains(&line);
            // The check itself writes to the report.
            let in_probe = line.contains("atomic_") || line.contains("c.report");
            if !checked && !in_probe {
                unchecked.push(format!("{name}:{}: {line}", n + 1));
            }
        }
    }
    assert!(
        unchecked.is_empty(),
        "accesses without a check:\n{}",
        unchecked.join("\n")
    );
    // The negative control: the detector finds the accesses of the sources without the patches.
    let in_shipped: usize = [
        (affine_source(SHIPPED), &AFFINE_POINTERS[..]),
        (gemm_source(SHIPPED), &GEMM_POINTERS[..]),
    ]
    .iter()
    .map(|(source, pointers)| {
        source
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && touches_memory(l, pointers))
            .count()
    })
    .sum();
    eprintln!("[nax_bounds] audit: {in_shipped} lines of the shipped sources access memory, none unchecked in the patched ones");
    assert!(
        in_shipped >= 40,
        "the detector sees only {in_shipped} accesses in the shipped sources"
    );
}

/// A product that reaches `site` of the matrix-vector or tile kernel.
fn mutant_case(site: u32) -> (AffineQuantSpec, (usize, usize, usize), Plan, AffineFusion) {
    let none = AffineFusion::default();
    let vec_plan = Plan::Nax { wk: 8, bn: 32 };
    let tile_plan = Plan::NaxTile { bm: 32 };
    match site {
        V_X_NORM => (
            f16_spec(4, 64),
            (40, 64, 256),
            vec_plan,
            AffineFusion { norm: true, ..none },
        ),
        V_X => (f16_spec(4, 64), (20, 64, 256), vec_plan, none),
        V_NORM_W => (
            f16_spec(4, 64),
            (8, 64, 256),
            vec_plan,
            AffineFusion { norm: true, ..none },
        ),
        V_W16 => (f16_spec(4, 64), (20, 64, 256), vec_plan, none),
        V_W_WORDS => (f16_spec(3, 64), (20, 64, 256), vec_plan, none),
        V_SCALES | V_BIASES => (f16_spec(4, 64), (20, 64, 256), vec_plan, none),
        V_RES_GATED => (
            f16_spec(4, 64),
            (20, 64, 256),
            vec_plan,
            AffineFusion {
                act: AffineAct::GatedSilu,
                residual: true,
                ..none
            },
        ),
        V_Y_GATED => (
            f16_spec(4, 64),
            (20, 64, 256),
            vec_plan,
            AffineFusion {
                act: AffineAct::GatedSilu,
                ..none
            },
        ),
        V_BIAS => (
            f16_spec(4, 64),
            (20, 64, 256),
            vec_plan,
            AffineFusion { bias: true, ..none },
        ),
        V_RES => (
            f16_spec(4, 64),
            (20, 64, 256),
            vec_plan,
            AffineFusion {
                residual: true,
                ..none
            },
        ),
        V_Y => (f16_spec(4, 64), (20, 64, 256), vec_plan, none),
        T_X => (f16_spec(4, 64), (64, 128, 128), tile_plan, none),
        T_X_ROWS => (f16_spec(4, 64), (50, 128, 128), tile_plan, none),
        T_SCALES | T_BIASES | T_W | T_Y => (f16_spec(4, 64), (50, 100, 128), tile_plan, none),
        T_BIAS => (
            f16_spec(8, 64),
            (50, 100, 128),
            tile_plan,
            AffineFusion { bias: true, ..none },
        ),
        T_RES => (
            f16_spec(6, 64),
            (50, 100, 128),
            tile_plan,
            AffineFusion {
                residual: true,
                ..none
            },
        ),
        V_PS_W | V_PS_R => (f16_spec(4, 64), (20, 64, 256), vec_plan, none),
        V_SUMS_W | V_SUMS_R => (
            f16_spec(4, 64),
            (40, 64, 256),
            vec_plan,
            AffineFusion { norm: true, ..none },
        ),
        T_WS_W | T_WS_R => (f16_spec(4, 64), (50, 100, 128), tile_plan, none),
        other => panic!("site {other} is not a site of the affine kernels"),
    }
}

/// The negative control of the method: with one access site displaced (far outside of every buffer, or by a few
/// bytes), the check of that site reports it and no other site does, for every site of the matrix-vector and
/// tile kernels. A check that is never reached, or that cannot see, would let the matrix below pass for any kernel.
#[test]
fn displaced_access_sites_are_reported() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let mut rng = Rng(0x4A12);
    let mut checked_for: std::collections::HashMap<AffineQuantSpec, CheckedAffine> =
        Default::default();
    for site in (V_X_NORM..=T_Y).chain(V_PS_W..=T_WS_R) {
        let (spec, mnk, plan, fusion) = mutant_case(site);
        let checked = checked_for
            .entry(spec)
            .or_insert_with(|| CheckedAffine::new(&device, spec));
        let product = AffineProduct::random(&mut rng, spec, mnk, fusion, plan, mnk.0 > 16);
        let leads = [PAD; 8];
        // The control: nothing displaced, nothing reported.
        let (_, _, clean) = product.run_checked(&device, checked, leads, 0xFF, None);
        assert!(
            clean.is_empty(),
            "site {site}: the unmutated kernel reports\n{}",
            describe(&clean)
        );
        for (what, bytes) in [("far outside", FAR), ("far before", -FAR)] {
            let (_, _, report) =
                product.run_checked(&device, checked, leads, 0xFF, Some((site, bytes)));
            assert_eq!(
                report.keys().copied().collect::<Vec<_>>(),
                vec![site],
                "site {site} ({}) displaced {what}: expected exactly this site to be reported, got\n{}",
                SITES[site as usize],
                describe(&report)
            );
            assert!(
                report[&site].kind & 1 != 0,
                "site {site}: not reported as outside of the buffer"
            );
        }
        // A displacement of 2 bytes breaks the alignment of every access that needs more than 2 (the access sites of
        // `scales` and `biases`, 2 bytes wide, move by one element and stay aligned).
        let (_, _, report) = product.run_checked(&device, checked, leads, 0xFF, Some((site, 2)));
        assert!(
            report.keys().all(|s| *s == site),
            "site {site} displaced by 2 bytes: other sites reported\n{}",
            describe(&report)
        );
        eprintln!(
            "[nax_bounds] site {site:2} {:28} reported at {FAR:+} and {:+}; displaced by 2 bytes: {}",
            SITES[site as usize],
            -FAR,
            report
                .get(&site)
                .map_or("nothing (aligned and inside)".to_string(), |v| format!(
                    "{} accesses (kind {})",
                    v.count, v.kind
                ))
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The matrix
// ---------------------------------------------------------------------------------------------

fn pick<T: Copy>(rng: &mut Rng, items: &[T]) -> T {
    items[(rng.next_u64() % items.len() as u64) as usize]
}

/// Rows of the activations: every residue modulo 16 (the tile of the matrix-vector kernel) and 32 and 64 (the tiles of
/// the other kernel) a few times, and sizes that need many tiles.
const ROWS: [usize; 48] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 31, 32, 33, 34,
    40, 47, 48, 49, 55, 63, 64, 65, 80, 94, 96, 100, 127, 128, 129, 160, 200, 255, 256, 257, 300,
    513,
];

/// The formats of the matrix: the production ones (4 and 8 bits, groups of 32 to 128, `f16`) and the others that the
/// kernels have (every width, other dtypes).
fn matrix_specs(full: bool) -> Vec<AffineQuantSpec> {
    let mut specs = Vec::new();
    let widths: &[usize] = if full {
        &[2, 3, 4, 5, 6, 8]
    } else {
        &[3, 4, 8]
    };
    let groups: &[usize] = if full { &[32, 64, 128] } else { &[64] };
    for &bits in widths {
        for &group_size in groups {
            specs.push(f16_spec(bits, group_size));
        }
    }
    let other = |bits, group_size, dtype, scale_dtype| AffineQuantSpec {
        bits,
        group_size,
        dtype,
        scale_dtype,
    };
    if full {
        for bits in [4usize, 8] {
            specs.push(other(bits, 64, DType::BF16, DType::BF16));
            specs.push(other(bits, 64, DType::F16, DType::F32));
            specs.push(other(bits, 64, DType::F32, DType::F32));
        }
        specs.push(other(4, 32, DType::F32, DType::F16));
        specs.push(other(3, 128, DType::BF16, DType::F16));
    } else {
        specs.push(other(4, 64, DType::BF16, DType::BF16));
        specs.push(other(4, 64, DType::F32, DType::F32));
    }
    specs
}

/// Fusions of the matrix-vector kernel: `(fusion, norm_first)`.
fn vector_fusions() -> Vec<(AffineFusion, bool)> {
    let none = AffineFusion::default();
    let all = |a: AffineAct| AffineFusion {
        norm: true,
        bias: a != AffineAct::GatedSilu,
        act: a,
        residual: true,
    };
    vec![
        (none, false),
        (AffineFusion { norm: true, ..none }, false),
        (AffineFusion { norm: true, ..none }, true),
        (AffineFusion { bias: true, ..none }, false),
        (
            AffineFusion {
                act: AffineAct::GeluErf,
                ..none
            },
            false,
        ),
        (
            AffineFusion {
                act: AffineAct::Silu,
                residual: true,
                ..none
            },
            false,
        ),
        (
            AffineFusion {
                residual: true,
                ..none
            },
            false,
        ),
        (
            AffineFusion {
                act: AffineAct::GatedSilu,
                ..none
            },
            false,
        ),
        (
            AffineFusion {
                norm: true,
                act: AffineAct::GatedSilu,
                residual: true,
                ..none
            },
            true,
        ),
        (all(AffineAct::GeluErf), true),
        (all(AffineAct::GeluErf), false),
        (all(AffineAct::GatedSilu), true),
    ]
}

fn tile_fusions() -> Vec<AffineFusion> {
    let none = AffineFusion::default();
    vec![
        none,
        AffineFusion { bias: true, ..none },
        AffineFusion {
            residual: true,
            ..none
        },
        AffineFusion {
            bias: true,
            act: AffineAct::GeluErf,
            residual: true,
            ..none
        },
        AffineFusion {
            act: AffineAct::Silu,
            ..none
        },
    ]
}

/// How many values differ between two results of `dtype`, and the largest difference relative to the rms of the
/// values.
fn compare_bytes(dtype: DType, a: &[u8], b: &[u8]) -> (usize, f64) {
    let width = dtype_size(dtype);
    let value = |bytes: &[u8]| -> f64 {
        match dtype {
            DType::F16 => f16::from_le_bytes([bytes[0], bytes[1]]).to_f64(),
            DType::BF16 => bf16::from_le_bytes([bytes[0], bytes[1]]).to_f64(),
            _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        }
    };
    let n = (a.len() / width).max(1);
    let rms = (a.chunks(width).map(|x| value(x).powi(2)).sum::<f64>() / n as f64)
        .sqrt()
        .max(1e-30);
    let mut count = 0;
    let mut worst = 0f64;
    for (x, y) in a.chunks(width).zip(b.chunks(width)) {
        if x != y {
            count += 1;
            worst = worst.max((value(x) - value(y)).abs() / rms);
        }
    }
    (count, worst)
}

/// What a run of the matrix found.
#[derive(Default, Debug)]
struct MatrixReport {
    products: usize,
    vector: usize,
    tile: usize,
    /// Products whose results differ from the shipped kernel's only by a rounding of the normalization.
    rounding_flips: usize,
    /// Violations (per product description), results that differ, surroundings that were touched.
    problems: Vec<String>,
}

/// Runs `product` with the checked kernel (poisoned and clean surroundings of the operands) and with the shipped one,
/// and adds what is wrong with it to `report`.
fn check_affine_product(
    device: &Device,
    kernels: &Kernels,
    checked: &CheckedAffine,
    product: &AffineProduct,
    leads: [usize; 8],
    report: &mut MatrixReport,
) {
    let (spec, plan, fusion, norm_first) = (
        product.spec,
        product.plan,
        product.fusion,
        product.norm_first,
    );
    let mnk = (product.m, product.n, product.k);
    let what =
        format!("{spec:?} {plan:?} {mnk:?} {fusion:?} norm_first={norm_first} leads={leads:?}");
    // The checked kernel with poisoned and with clean surroundings of its operands, and the shipped
    // kernel (which chooses `norm_first` from the number of rows: the comparison is made where the
    // checked kernel does the same).
    let (poisoned, intact_a, found_a) = product.run_checked(device, checked, leads, 0xFF, None);
    let (clean, intact_b, found_b) = product.run_checked(device, checked, leads, 0x00, None);
    report.products += 1;
    if matches!(plan, Plan::Nax { .. }) {
        report.vector += 1;
    } else {
        report.tile += 1;
    }
    if !(intact_a && intact_b) {
        report.problems.push(format!(
            "WROTE-AROUND {what}: the surroundings of the result were written"
        ));
    }
    if poisoned != clean {
        report.problems.push(format!(
            "DEPENDS {what}: the result depends on the memory around the operands"
        ));
    }
    if !found_a.is_empty() || !found_b.is_empty() {
        report
            .problems
            .push(format!("VIOLATION {what}:\n{}", describe(&found_a)));
    }
    if !fusion.norm || norm_first == (product.m > 16) {
        let (shipped, intact_c) = product.run_unchecked(device, kernels, leads, 0xFF);
        if !intact_c {
            report
                .problems
                .push(format!("WROTE-AROUND(shipped) {what}"));
        }
        // Two compilations of the same arithmetic (the checks change the code around it) can round the
        // normalization differently by an ulp, which flips the rounding of an operand of a multiply to
        // 10 bits (`f32` activations on the accelerators) or to 16 bits: the results agree to within
        // that, relative to their rms. A read of the wrong memory would change them by much more.
        let (count, worst) = compare_bytes(spec.dtype, &shipped, &poisoned);
        let allowed = match spec.dtype {
            DType::F32 => 2.0 * TF32_UNIT,
            dtype => 4.0 * unit_roundoff(dtype),
        };
        if worst > allowed {
            report.problems.push(format!(
                "DIFFERS {what}: the checked kernel gives other results ({count} of {} values, the largest difference {worst:.3e} of the rms of the values, allowed {allowed:.3e})",
                shipped.len() / dtype_size(spec.dtype)
            ));
        } else if count > 0 {
            report.rounding_flips += 1;
        }
    }
}

/// Runs `per_pipeline` random products for every combination of format, kernel and fusion; every product is run by
/// the shipped kernel with poisoned and with clean surroundings, and by the checked kernel with poisoned
/// surroundings: the three results must be the same bits, the surroundings of the result untouched, and the check
/// must report nothing.
fn run_affine_matrix(seed: u64, full: bool, per_pipeline: usize) -> MatrixReport {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(seed);
    let mut report = MatrixReport::default();
    let mut row_cursor = 0usize;
    // (Offsets of the operands in their buffers: 0, and aligned ones behind poison.)
    let leads_choices = [0, 16, PAD, PAD + 16, PAD + 32, PAD + 272, PAD + 1024];
    let vector_fusions = vector_fusions();
    let tile_fusions = tile_fusions();
    for spec in matrix_specs(full) {
        let checked = CheckedAffine::new(&device, spec);
        let k_vector: Vec<usize> = [128usize, 256, 384, 640, 896, 1024, 1536]
            .into_iter()
            .filter(|k| k % spec.group_size == 0)
            .collect();
        let k_tile: Vec<usize> = [64usize, 128, 192, 256, 320, 384, 576, 640, 960, 1024]
            .into_iter()
            .filter(|k| k % spec.group_size == 0)
            .collect();
        let mut one = |rng: &mut Rng,
                       report: &mut MatrixReport,
                       plan: Plan,
                       fusion: AffineFusion,
                       norm_first: bool| {
            let gated = fusion.act == AffineAct::GatedSilu;
            for _ in 0..per_pipeline {
                row_cursor += 1;
                // The rows go through the list in turn, so that every residue is visited for every format.
                let m = if rng.next_u64().is_multiple_of(4) {
                    pick(rng, &ROWS)
                } else {
                    ROWS[row_cursor % ROWS.len()]
                };
                let (n, k) = match plan {
                    Plan::Nax { bn, .. } => {
                        let unit = if gated { 32 } else { bn };
                        let n = unit * pick(rng, &[1usize, 2, 3, 5, 8, 16, 33, 48, 96]);
                        (if gated { n * 2 } else { n }, pick(rng, &k_vector))
                    }
                    _ => (
                        pick(
                            rng,
                            &[
                                1usize, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 47,
                                48, 63, 64, 65, 96, 100, 127, 128, 129, 191, 192, 193, 255, 256,
                                257, 1000, 1536, 2049,
                            ],
                        ),
                        pick(rng, &k_tile),
                    ),
                };
                // The matrix-vector kernel with a gated activation takes the gate rows and the up rows: `n` rows in
                // all, half of them for each.
                let n = if gated { n.max(64) } else { n };
                let mnk = (m, n, k);
                let product = AffineProduct::random(rng, spec, mnk, fusion, plan, norm_first);
                let leads: [usize; 8] = std::array::from_fn(|_| pick(rng, &leads_choices));
                check_affine_product(&device, &kernels, &checked, &product, leads, report);
            }
        };
        for (wk, bn) in [(4usize, 16usize), (4, 32), (8, 16), (8, 32)] {
            for &(fusion, norm_first) in &vector_fusions {
                if fusion.act == AffineAct::GatedSilu && bn != 32 {
                    continue;
                }
                one(
                    &mut rng,
                    &mut report,
                    Plan::Nax { wk, bn },
                    fusion,
                    norm_first,
                );
            }
        }
        for bm in [32usize, 64] {
            for &fusion in &tile_fusions {
                one(&mut rng, &mut report, Plan::NaxTile { bm }, fusion, false);
            }
        }
    }
    report
}

/// The matrix-vector and tile kernels read and write only inside of their buffers (and aligned), and compute the same
/// with the checks and without, and without dependence on what surrounds the operands; a quick run of the matrix.
#[test]
fn affine_kernels_stay_in_bounds_quick() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let report = run_affine_matrix(0x4A20, false, 2);
    eprintln!(
        "[nax_bounds] quick matrix: {} products ({} matrix-vector, {} tile), {} problems, {} with a rounding difference",
        report.products,
        report.vector,
        report.tile,
        report.problems.len(),
        report.rounding_flips
    );
    assert!(
        report.problems.is_empty(),
        "{} problems, the first ones:\n{}",
        report.problems.len(),
        report
            .problems
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The whole matrix (every width and group of 2 to 8 bits and 32 to 128, the dtypes, every fusion, 12 products for each
/// combination: over 30000 products). `CANDLE_METAL_NAX_BOUNDS_SEED` and `CANDLE_METAL_NAX_BOUNDS_PER_PIPELINE` change the seed and the number.
#[test]
#[ignore = "takes several minutes: the whole matrix of the bounds check"]
fn affine_kernels_stay_in_bounds_full() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let seed = std::env::var("CANDLE_METAL_NAX_BOUNDS_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x4A21);
    let per = std::env::var("CANDLE_METAL_NAX_BOUNDS_PER_PIPELINE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let report = run_affine_matrix(seed, true, per);
    eprintln!(
        "[nax_bounds] full matrix (seed {seed}): {} products ({} matrix-vector, {} tile), {} problems, {} with a rounding difference",
        report.products,
        report.vector,
        report.tile,
        report.problems.len(),
        report.rounding_flips
    );
    for p in report.problems.iter().take(30) {
        eprintln!("[nax_bounds] PROBLEM {p}");
    }
    assert!(
        report.problems.is_empty(),
        "{} problems",
        report.problems.len()
    );
}

// ---------------------------------------------------------------------------------------------
// The dense product `gemm_nax.metal`
// ---------------------------------------------------------------------------------------------

/// `NaxGemmParams` of `gemm_nax.metal` (the host's copy is private to `mlx_gemm.rs`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemmParams {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: i64,
    batch_stride_b: i64,
    batch_stride_d: i64,
    swizzle_log: i32,
    pad: i32,
}

/// The tiles of `gemm_nax.metal`: `(bm, bn, wm, wn)`.
const GEMM_TILES: [(usize, usize, usize, usize); 2] = [(32, 64, 1, 2), (64, 32, 2, 1)];

struct GemmProduct {
    dtype: DType,
    tile: (usize, usize, usize, usize),
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    /// Elements between the matrices of consecutive batches (0 for one batch or a matrix shared by all).
    strides: (usize, usize),
    a: Vec<f64>,
    b: Vec<f64>,
}

impl GemmProduct {
    fn random(
        rng: &mut Rng,
        dtype: DType,
        tile: (usize, usize, usize, usize),
        batch: usize,
        (m, n, k): (usize, usize, usize),
        (lda, ldb): (usize, usize),
        shared_b: bool,
    ) -> Self {
        let a_stride = if batch > 1 { m * lda } else { 0 };
        let b_stride = if batch > 1 && !shared_b { n * ldb } else { 0 };
        // The values that the kernel does not read are poison-free here (the surroundings are poisoned by
        // `surrounded`): only what the strides cover exists.
        let a_len = batch.saturating_sub(1) * a_stride + (m.saturating_sub(1)) * lda + k;
        let b_len = batch.saturating_sub(1) * b_stride + (n.saturating_sub(1)) * ldb + k;
        let round = |v: f64| round_to(dtype, v);
        Self {
            dtype,
            tile,
            batch,
            m,
            n,
            k,
            lda,
            ldb,
            strides: (a_stride, b_stride),
            a: (0..a_len).map(|_| round(rng.normal())).collect(),
            b: (0..b_len).map(|_| round(rng.normal())).collect(),
        }
    }

    /// The kernel's source with a compile of its own: `checked` has the checks, otherwise the shipped source.
    fn library(&self, device: &Device, build: Build) -> Patched {
        let defines = format!("#define GEMM_T {}\n", msl_name(self.dtype));
        Patched::new(device, &gemm_source(build), defines)
    }

    /// Runs the kernel from `patched`; returns the result's bytes, whether its surroundings are intact, the report.
    fn run(
        &self,
        device: &Device,
        patched: &Patched,
        checked: bool,
        leads: [usize; 3],
        fill: u8,
        mutant: Option<(u32, i64)>,
    ) -> (Vec<u8>, bool, BTreeMap<u32, Violation>) {
        let (bm, bn, wm, wn) = self.tile;
        let d_len = self.batch * self.m * self.n;
        let (a_buf, a_off) = surrounded(device, &dtype_bytes(self.dtype, &self.a), leads[0], fill);
        let (b_buf, b_off) = surrounded(device, &dtype_bytes(self.dtype, &self.b), leads[1], fill);
        let (d_buf, d_off) = surrounded(
            device,
            &vec![0u8; d_len * dtype_size(self.dtype)],
            leads[2],
            fill,
        );
        let report = report_buffer(device);
        let tiles_n = self.n.div_ceil(bn);
        let tiles_m = self.m.div_ceil(bm);
        let params = GemmParams {
            m: self.m as i32,
            n: self.n as i32,
            k: self.k as i32,
            lda: self.lda as i32,
            ldb: self.ldb as i32,
            ldd: self.n as i32,
            tiles_n: tiles_n as i32,
            tiles_m: tiles_m as i32,
            batch_stride_a: self.strides.0 as i64,
            batch_stride_b: self.strides.1 as i64,
            batch_stride_d: (self.m * self.n) as i64,
            swizzle_log: 0,
            pad: 0,
        };
        let t = dtype_size(self.dtype) as u64;
        let (mut_site, mut_bytes) = mutant.unwrap_or((NO_MUTANT, 0));
        let bounds = NaxBounds {
            len: [
                self.a.len() as u64 * t,
                self.b.len() as u64 * t,
                d_len as u64 * t,
                0,
                0,
                0,
                0,
                0,
            ],
            mut_site,
            pad: 0,
            mut_bytes,
        };
        let name = format!("gemm_nax_nt_{bm}x{bn}_w{wm}x{wn}");
        let pipeline = patched.pipeline(
            &name,
            vec![
                (0, Value::Bool(self.m.is_multiple_of(bm))),
                (1, Value::Bool(self.n.is_multiple_of(bn))),
            ],
        );
        run(device, |encoder| {
            let enc: &ComputeCommandEncoder = encoder.as_ref();
            enc.set_compute_pipeline_state(&pipeline);
            enc.set_input_buffer(0, Some(&a_buf), a_off);
            enc.set_input_buffer(1, Some(&b_buf), b_off);
            enc.set_output_buffer(2, Some(&d_buf), d_off);
            enc.set_bytes(3, &params);
            if checked {
                enc.set_bytes(28, &bounds);
                enc.set_output_buffer(29, Some(&report), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize {
                    width: tiles_n,
                    height: tiles_m,
                    depth: self.batch,
                },
                MTLSize {
                    width: 32,
                    height: wn,
                    depth: wm,
                },
            );
            Ok(())
        });
        let out_bytes = d_len * dtype_size(self.dtype);
        let all = read::<u8>(&d_buf, d_off + out_bytes + PAD);
        let intact = all[..d_off].iter().all(|&v| v == fill)
            && all[d_off + out_bytes..].iter().all(|&v| v == fill);
        (
            all[d_off..d_off + out_bytes].to_vec(),
            intact,
            read_report(&report),
        )
    }
}

/// A product that reaches `site` (20 to 25) of `gemm_nax.metal`.
fn gemm_mutant_case(site: u32) -> GemmShape {
    let (tile, m, n) = match site {
        G_A | G_D_VEC => (GEMM_TILES[0], 64, 128),
        G_A_ROWS => (GEMM_TILES[0], 50, 128),
        G_B => (GEMM_TILES[0], 64, 128),
        G_B_ROWS | G_D_ELEMS => (GEMM_TILES[0], 50, 100),
        other => panic!("site {other} is not a site of gemm_nax"),
    };
    GemmShape {
        tile,
        batch: 1,
        mnk: (m, n, 64),
        ld: (64, 64),
        shared_b: false,
    }
}

#[derive(Clone, Copy, Debug)]
struct GemmShape {
    tile: (usize, usize, usize, usize),
    batch: usize,
    mnk: (usize, usize, usize),
    ld: (usize, usize),
    shared_b: bool,
}

#[test]
fn displaced_gemm_sites_are_reported() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let mut rng = Rng(0x4A30);
    for dtype in [DType::F16, DType::BF16] {
        let probe = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        );
        let checked = probe.library(&device, CHECKED);
        for site in G_A..=G_D_ELEMS {
            let shape = gemm_mutant_case(site);
            let product = GemmProduct::random(
                &mut rng,
                dtype,
                shape.tile,
                shape.batch,
                shape.mnk,
                shape.ld,
                shape.shared_b,
            );
            let leads = [PAD; 3];
            let (_, _, clean) = product.run(&device, &checked, true, leads, 0xFF, None);
            assert!(
                clean.is_empty(),
                "site {site}: the unmutated kernel reports\n{}",
                describe(&clean)
            );
            for bytes in [FAR, -FAR, 2] {
                let (_, _, report) =
                    product.run(&device, &checked, true, leads, 0xFF, Some((site, bytes)));
                assert!(
                    report.contains_key(&site) && report.keys().all(|s| *s == site),
                    "site {site} ({}) displaced by {bytes}: expected exactly this site, got\n{}",
                    SITES[site as usize],
                    describe(&report)
                );
            }
        }
        eprintln!("[nax_bounds] gemm sites 20..=25 are reported when displaced ({dtype:?})");
    }
}

/// The dense product `product` with the checked kernel (poisoned and clean surroundings of the operands) and with the
/// shipped one; adds what is wrong with it to `report`.
fn check_gemm_product(
    device: &Device,
    shipped: &Patched,
    checked: &Patched,
    product: &GemmProduct,
    leads: [usize; 3],
    report: &mut MatrixReport,
) {
    let (dtype, tile, batch) = (product.dtype, product.tile, product.batch);
    let what = format!(
        "{dtype:?} tile {tile:?} batch {batch} {:?} ld {:?} leads={leads:?}",
        (product.m, product.n, product.k),
        (product.lda, product.ldb)
    );
    let (poisoned, intact_a, found_a) = product.run(device, checked, true, leads, 0xFF, None);
    let (clean, intact_b, found_b) = product.run(device, checked, true, leads, 0x00, None);
    let (reference, intact_c, _) = product.run(device, shipped, false, leads, 0xFF, None);
    report.products += 1;
    if !(intact_a && intact_b && intact_c) {
        report.problems.push(format!("WROTE-AROUND {what}"));
    }
    if poisoned != clean {
        report.problems.push(format!("DEPENDS {what}"));
    }
    if !found_a.is_empty() || !found_b.is_empty() {
        report
            .problems
            .push(format!("VIOLATION {what}:\n{}", describe(&found_a)));
    }
    if poisoned != reference {
        let (count, worst) = compare_bytes(dtype, &reference, &poisoned);
        if worst > 4.0 * unit_roundoff(dtype) {
            report.problems.push(format!(
                "DIFFERS {what}: ({count} values, largest difference {worst:.3e} of the rms)"
            ));
        } else {
            report.rounding_flips += 1;
        }
    }
}

fn run_gemm_matrix(seed: u64, per_tile: usize) -> MatrixReport {
    let device = device();
    let mut rng = Rng(seed);
    let mut report = MatrixReport::default();
    // (Offsets of the operands in their buffers: 0, and aligned ones behind poison.)
    let leads_choices = [0, 16, PAD, PAD + 16, PAD + 32, PAD + 272, PAD + 1024];
    let mut cursor = 0usize;
    for dtype in [DType::F16, DType::BF16] {
        let shipped = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        )
        .library(&device, SHIPPED);
        let checked = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        )
        .library(&device, CHECKED);
        for tile in GEMM_TILES {
            for _ in 0..per_tile {
                cursor += 1;
                let m = if rng.next_u64().is_multiple_of(4) {
                    pick(&mut rng, &ROWS)
                } else {
                    ROWS[cursor % ROWS.len()]
                };
                let n = pick(
                    &mut rng,
                    &[
                        1usize, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63,
                        64, 65, 96, 100, 127, 128, 129, 191, 192, 193, 255, 256, 257, 1000, 1024,
                        1536, 2049,
                    ],
                );
                let k = 32 * pick(&mut rng, &[1usize, 2, 3, 4, 5, 8, 16, 33]);
                let batch = pick(&mut rng, &[1usize, 1, 1, 2, 3]);
                let ld = (
                    k + pick(&mut rng, &[0usize, 0, 4, 8, 32]),
                    k + pick(&mut rng, &[0usize, 0, 4, 8]),
                );
                let shared_b = rng.next_u64().is_multiple_of(3);
                let product =
                    GemmProduct::random(&mut rng, dtype, tile, batch, (m, n, k), ld, shared_b);
                let leads: [usize; 3] = std::array::from_fn(|_| pick(&mut rng, &leads_choices));
                check_gemm_product(&device, &shipped, &checked, &product, leads, &mut report);
            }
        }
    }
    report
}

#[test]
fn gemm_nax_stays_in_bounds_quick() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let report = run_gemm_matrix(0x4A31, 40);
    eprintln!(
        "[nax_bounds] gemm quick matrix: {} products, {} problems, {} with a rounding difference",
        report.products,
        report.problems.len(),
        report.rounding_flips
    );
    assert!(
        report.problems.is_empty(),
        "{} problems, the first ones:\n{}",
        report.problems.len(),
        report
            .problems
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
#[ignore = "takes a few minutes: the whole matrix of the bounds check"]
fn gemm_nax_stays_in_bounds_full() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let seed = std::env::var("CANDLE_METAL_NAX_BOUNDS_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x4A32);
    let per = std::env::var("CANDLE_METAL_NAX_BOUNDS_PER_TILE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500);
    let report = run_gemm_matrix(seed, per);
    eprintln!(
        "[nax_bounds] gemm full matrix (seed {seed}): {} products, {} problems, {} with a rounding difference",
        report.products,
        report.problems.len(),
        report.rounding_flips
    );
    for p in report.problems.iter().take(30) {
        eprintln!("[nax_bounds] PROBLEM {p}");
    }
    assert!(
        report.problems.is_empty(),
        "{} problems",
        report.problems.len()
    );
}

// ---------------------------------------------------------------------------------------------
// Every number of rows and of columns
// ---------------------------------------------------------------------------------------------

/// Every number of rows from 1 to `max`, and (for the tile kernel and the dense product) every number of columns, for
/// representative formats and kernels: each residue of the tiles (16 rows of the matrix-vector kernel, 32 and 64 of the
/// tile kernel, 4, 8, 16, 32 and 64 columns) many times, and the sizes that have fewer rows or columns than a tile.
fn run_sweeps(max: usize) -> MatrixReport {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0x4A70);
    let mut report = MatrixReport::default();
    let none = AffineFusion::default();
    let all = AffineFusion {
        bias: true,
        act: AffineAct::GeluErf,
        residual: true,
        ..none
    };
    // (format, kernel, columns, K, fusion) for the sweep of the rows.
    let rows_of = [
        (
            f16_spec(4, 64),
            Plan::Nax { wk: 8, bn: 32 },
            64usize,
            128usize,
            none,
        ),
        (f16_spec(8, 64), Plan::Nax { wk: 4, bn: 16 }, 48, 256, none),
        (f16_spec(3, 32), Plan::Nax { wk: 8, bn: 16 }, 32, 384, all),
        (f16_spec(4, 64), Plan::NaxTile { bm: 32 }, 100, 192, none),
        (
            f16_spec(8, 64),
            Plan::NaxTile { bm: 64 },
            70,
            64,
            AffineFusion { bias: true, ..none },
        ),
        (
            f16_spec(6, 128),
            Plan::NaxTile { bm: 32 },
            33,
            128,
            AffineFusion {
                residual: true,
                ..none
            },
        ),
    ];
    let mut checked: std::collections::HashMap<AffineQuantSpec, CheckedAffine> = Default::default();
    let leads_of = |rng: &mut Rng| -> [usize; 8] {
        std::array::from_fn(|_| pick(rng, &[0usize, 16, PAD, PAD + 272]))
    };
    for &(spec, plan, n, k, fusion) in &rows_of {
        let checked = checked
            .entry(spec)
            .or_insert_with(|| CheckedAffine::new(&device, spec));
        for m in 1..=max {
            let product = AffineProduct::random(&mut rng, spec, (m, n, k), fusion, plan, m > 16);
            let leads = leads_of(&mut rng);
            check_affine_product(&device, &kernels, checked, &product, leads, &mut report);
        }
    }
    // Every number of columns of the tile kernel, for 40 rows (one tile of 64 and of 32 and a bit) and 70 rows.
    for (spec, bm, m, k) in [
        (f16_spec(4, 64), 32usize, 40usize, 64usize),
        (f16_spec(8, 64), 64, 70, 128),
        (f16_spec(3, 32), 32, 70, 64),
    ] {
        let checked = checked
            .entry(spec)
            .or_insert_with(|| CheckedAffine::new(&device, spec));
        for n in 1..=max {
            let product =
                AffineProduct::random(&mut rng, spec, (m, n, k), none, Plan::NaxTile { bm }, false);
            let leads = leads_of(&mut rng);
            check_affine_product(&device, &kernels, checked, &product, leads, &mut report);
        }
    }
    // The dense product: every number of rows (100 columns) and of columns (70 rows), both tiles, both dtypes.
    for dtype in [DType::F16, DType::BF16] {
        let probe = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        );
        let (shipped, checked) = (
            probe.library(&device, SHIPPED),
            probe.library(&device, CHECKED),
        );
        for tile in GEMM_TILES {
            for i in 1..=max {
                for (m, n) in [(i, 100usize), (70, i)] {
                    let product =
                        GemmProduct::random(&mut rng, dtype, tile, 1, (m, n, 64), (64, 64), false);
                    let leads: [usize; 3] =
                        std::array::from_fn(|_| pick(&mut rng, &[0usize, 16, PAD, PAD + 272]));
                    check_gemm_product(&device, &shipped, &checked, &product, leads, &mut report);
                }
            }
        }
    }
    report
}

/// Every number of rows and columns up to 70 (all residues of the tiles): a quick run of the sweeps.
#[test]
fn every_row_and_column_count_stays_in_bounds_quick() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let report = run_sweeps(70);
    eprintln!(
        "[nax_bounds] sweeps up to 70: {} products, {} problems, {} with a rounding difference",
        report.products,
        report.problems.len(),
        report.rounding_flips
    );
    assert!(
        report.problems.is_empty(),
        "{} problems, the first ones:\n{}",
        report.problems.len(),
        report
            .problems
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Every number of rows and columns up to `CANDLE_METAL_NAX_BOUNDS_SWEEP` (300).
#[test]
#[ignore = "takes a few minutes: the sweeps up to 300 rows and columns"]
fn every_row_and_column_count_stays_in_bounds_full() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let max = std::env::var("CANDLE_METAL_NAX_BOUNDS_SWEEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let report = run_sweeps(max);
    eprintln!(
        "[nax_bounds] sweeps up to {max}: {} products, {} problems, {} with a rounding difference",
        report.products,
        report.problems.len(),
        report.rounding_flips
    );
    for p in report.problems.iter().take(30) {
        eprintln!("[nax_bounds] PROBLEM {p}");
    }
    assert!(
        report.problems.is_empty(),
        "{} problems",
        report.problems.len()
    );
}

// ---------------------------------------------------------------------------------------------
// The shader validation layer
// ---------------------------------------------------------------------------------------------

/// The products that the runs under the validation layer make, on one build of the kernels: the matrix-vector and tile
/// kernels with and without fusions, the dense product; some of them with many threadgroups.
fn run_validation_products(build: Build, per_pipeline: usize) -> usize {
    let device = device();
    let mut rng = Rng(0x4A50);
    let mut products = 0;
    let none = AffineFusion::default();
    let fusions = [
        (none, false),
        (AffineFusion { norm: true, ..none }, false),
        (AffineFusion { norm: true, ..none }, true),
        (
            AffineFusion {
                bias: true,
                act: AffineAct::GeluErf,
                residual: true,
                ..none
            },
            false,
        ),
        (
            AffineFusion {
                act: AffineAct::GatedSilu,
                residual: true,
                ..none
            },
            false,
        ),
    ];
    let mut cursor = 0;
    for spec in [
        f16_spec(4, 64),
        f16_spec(8, 64),
        f16_spec(3, 32),
        f16_spec(6, 128),
    ] {
        let kernels = CheckedAffine::with_build(&device, spec, build);
        for (wk, bn) in [(4usize, 16usize), (4, 32), (8, 16), (8, 32)] {
            for &(fusion, norm_first) in &fusions {
                if fusion.act == AffineAct::GatedSilu && bn != 32 {
                    continue;
                }
                for _ in 0..per_pipeline {
                    cursor += 1;
                    let m = ROWS[cursor % ROWS.len()];
                    let unit = if fusion.act == AffineAct::GatedSilu {
                        64
                    } else {
                        bn
                    };
                    let n = unit * pick(&mut rng, &[1usize, 3, 8, 33, 96, 160]);
                    // (multiples of 128: of every group size too)
                    let k = pick(&mut rng, &[128usize, 384, 1024]);
                    let product = AffineProduct::random(
                        &mut rng,
                        spec,
                        (m, n, k),
                        fusion,
                        Plan::Nax { wk, bn },
                        norm_first,
                    );
                    let _ = product.run_checked(&device, &kernels, [PAD; 8], 0xFF, None);
                    products += 1;
                }
            }
        }
        for bm in [32usize, 64] {
            for (fusion, _) in &fusions[..4] {
                if fusion.norm {
                    continue;
                }
                for _ in 0..per_pipeline {
                    cursor += 1;
                    let m = ROWS[cursor % ROWS.len()];
                    let n = pick(&mut rng, &[1usize, 15, 64, 100, 1000, 1536]);
                    let k = pick(&mut rng, &[128usize, 192, 1024]);
                    let k = if k.is_multiple_of(spec.group_size) {
                        k
                    } else {
                        128
                    };
                    let product = AffineProduct::random(
                        &mut rng,
                        spec,
                        (m, n, k),
                        *fusion,
                        Plan::NaxTile { bm },
                        false,
                    );
                    let _ = product.run_checked(&device, &kernels, [PAD; 8], 0xFF, None);
                    products += 1;
                }
            }
        }
    }
    // The dense product.
    for dtype in [DType::F16, DType::BF16] {
        let probe = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        );
        let library = probe.library(&device, build);
        for tile in GEMM_TILES {
            for _ in 0..per_pipeline * 12 {
                cursor += 1;
                let m = ROWS[cursor % ROWS.len()];
                let n = pick(&mut rng, &[1usize, 17, 64, 100, 1000, 1536]);
                let k = 32 * pick(&mut rng, &[1usize, 4, 8, 33]);
                let product =
                    GemmProduct::random(&mut rng, dtype, tile, 1, (m, n, k), (k, k), false);
                let _ = product.run(&device, &library, build.checks, [PAD; 3], 0xFF, None);
                products += 1;
            }
        }
    }
    products
}

fn under_validation() -> bool {
    std::env::var("MTL_SHADER_VALIDATION").is_ok_and(|v| v != "0")
}

/// Child of `nax_kernels_under_shader_validation`: the products on the build without the multiplies of the
/// accelerators. The layer reports on stderr.
#[test]
#[ignore = "run by nax_kernels_under_shader_validation, under MTL_SHADER_VALIDATION=1"]
fn layer_child_no_mma() {
    let device = device();
    if !nax_here(&device) || !under_validation() {
        eprintln!("[nax_bounds child] skipped: needs the accelerators and MTL_SHADER_VALIDATION=1");
        return;
    }
    let n = run_validation_products(
        Build {
            checks: false,
            no_mma: true,
        },
        3,
    );
    eprintln!("[nax_bounds child] no-mma: {n} products done");
}

/// Child: the same products on the shipped kernels (the multiplies of the accelerators included).
#[test]
#[ignore = "run by nax_kernels_under_shader_validation, under MTL_SHADER_VALIDATION=1"]
fn layer_child_shipped() {
    let device = device();
    if !nax_here(&device) || !under_validation() {
        eprintln!("[nax_bounds child] skipped: needs the accelerators and MTL_SHADER_VALIDATION=1");
        return;
    }
    let n = run_validation_products(SHIPPED, 3);
    eprintln!("[nax_bounds child] shipped: {n} products done");
}

/// Child: the negative control of the runs under the layer: one access site displaced outside of its buffer, on the
/// build without the multiplies. The layer must report it.
#[test]
#[ignore = "run by nax_kernels_under_shader_validation, under MTL_SHADER_VALIDATION=1"]
fn layer_child_displaced() {
    let device = device();
    if !nax_here(&device) || !under_validation() {
        eprintln!("[nax_bounds child] skipped: needs the accelerators and MTL_SHADER_VALIDATION=1");
        return;
    }
    let mut rng = Rng(0x4A51);
    let build = Build {
        checks: true,
        no_mma: true,
    };
    let mut cache: std::collections::HashMap<AffineQuantSpec, CheckedAffine> = Default::default();
    for site in [V_X, V_W16, V_SCALES, V_Y, T_X, T_W, T_Y] {
        let (spec, mnk, plan, fusion) = mutant_case(site);
        let kernels = cache
            .entry(spec)
            .or_insert_with(|| CheckedAffine::with_build(&device, spec, build));
        let product = AffineProduct::random(&mut rng, spec, mnk, fusion, plan, mnk.0 > 16);
        let (_, _, own) = product.run_checked(&device, kernels, [PAD; 8], 0xFF, Some((site, FAR)));
        eprintln!(
            "[nax_bounds child] site {site} ({}) displaced by 2^40 bytes: the own check reports {}",
            SITES[site as usize],
            own.get(&site).map_or(0, |v| v.count)
        );
    }
}

/// KNOWN ISSUE of the validation layer, not of the kernel: with `MTL_SHADER_VALIDATION=1` (and with
/// `MTL_SHADER_VALIDATION_RESOURCE_USAGE=0` most of the time) the layer's instrumented build of the matrix-vector kernel
/// writes its result to wrong addresses, and the results differ from run to run. This runs the product of the
/// reproduction for Apple (see `NAX_BOUNDS.md`) and prints how many of the runs differ from the first; it asserts nothing
/// (without the layer, none differs).
///
/// `MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_RESOURCE_USAGE=0 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 cargo test
/// --lib -- --ignored --nocapture nax_vector_kernel_under_shader_validation`
#[test]
#[ignore = "known issue of the validation layer: prints, asserts nothing"]
fn nax_vector_kernel_under_shader_validation() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(0x4A54);
    let spec = f16_spec(4, 64);
    let product = AffineProduct::random(
        &mut rng,
        spec,
        (94, 1536, 1024),
        AffineFusion::default(),
        Plan::Nax { wk: 8, bn: 32 },
        false,
    );
    let first = product.run_unchecked(&device, &kernels, [PAD; 8], 0xFF).0;
    let differing = (0..19)
        .filter(|_| product.run_unchecked(&device, &kernels, [PAD; 8], 0xFF).0 != first)
        .count();
    eprintln!(
        "[nax_bounds] {differing} of 19 runs differ from the first (validation layer {}; 0 expected without it)",
        if under_validation() { "ON" } else { "off" }
    );
}

/// Child: the dense product `gemm_nax.metal` (shipped, with the multiplies of the accelerators) with many threadgroups,
/// every product run eight times: counts the products whose results differ from run to run. The layer reports on
/// stderr.
#[test]
#[ignore = "run by nax_kernels_under_shader_validation, under MTL_SHADER_VALIDATION=1"]
fn layer_child_gemm() {
    let device = device();
    if !nax_here(&device) || !under_validation() {
        eprintln!("[nax_bounds child] skipped: needs the accelerators and MTL_SHADER_VALIDATION=1");
        return;
    }
    let mut rng = Rng(0x4A53);
    let (mut products, mut unstable) = (0, Vec::new());
    for dtype in [DType::F16, DType::BF16] {
        let probe = GemmProduct::random(
            &mut rng,
            dtype,
            GEMM_TILES[0],
            1,
            (8, 8, 32),
            (32, 32),
            false,
        );
        let library = probe.library(&device, SHIPPED);
        for tile in GEMM_TILES {
            for (m, n, k) in [
                (33usize, 4096usize, 3072usize),
                (100, 1536, 1024),
                (257, 1000, 192),
                (513, 1000, 192),
                (1500, 1024, 1024),
                (1500, 4096, 512),
                (64, 8192, 1024),
                (2048, 2048, 256),
                (31, 12288, 1024),
                (96, 16384, 128),
            ] {
                let product =
                    GemmProduct::random(&mut rng, dtype, tile, 1, (m, n, k), (k, k), false);
                let first = product
                    .run(&device, &library, false, [PAD; 3], 0xFF, None)
                    .0;
                let differing = (0..7)
                    .filter(|_| {
                        product
                            .run(&device, &library, false, [PAD; 3], 0xFF, None)
                            .0
                            != first
                    })
                    .count();
                products += 1;
                if differing > 0 {
                    unstable.push(format!(
                        "{dtype:?} tile {tile:?} {:?}: {differing} of 8 runs differ",
                        (m, n, k)
                    ));
                }
            }
        }
    }
    eprintln!(
        "[nax_bounds child] gemm_nax: {products} products, {} unstable",
        unstable.len()
    );
    for u in &unstable {
        eprintln!("[nax_bounds child] UNSTABLE {u}");
    }
}

/// Child: the control, the kernels that every GPU runs (the simdgroup-matrix and scalar kernels, the accelerators
/// switched off): the same product run eight times must give the same bits. The layer reports on stderr.
#[test]
#[ignore = "run by nax_kernels_under_shader_validation, under MTL_SHADER_VALIDATION=1"]
fn layer_child_without_the_accelerators() {
    let device = device();
    if !nax_here(&device) || !under_validation() {
        eprintln!("[nax_bounds child] skipped: needs the accelerators and MTL_SHADER_VALIDATION=1");
        return;
    }
    set_nax_override(Some(false));
    let kernels = Kernels::new();
    let mut rng = Rng(0x4A52);
    let none = AffineFusion::default();
    let fusions = [
        none,
        AffineFusion { norm: true, ..none },
        AffineFusion {
            bias: true,
            act: AffineAct::GeluErf,
            residual: true,
            ..none
        },
        AffineFusion {
            act: AffineAct::GatedSilu,
            ..none
        },
    ];
    let (mut products, mut unstable) = (0, Vec::new());
    for spec in [
        f16_spec(4, 64),
        f16_spec(8, 64),
        f16_spec(3, 32),
        AffineQuantSpec {
            bits: 8,
            group_size: 64,
            dtype: DType::F32,
            scale_dtype: DType::F32,
        },
        AffineQuantSpec {
            bits: 3,
            group_size: 64,
            dtype: DType::F32,
            scale_dtype: DType::F32,
        },
    ] {
        for (n, k) in [(1024usize, 1024usize), (1536, 896)] {
            let q = HostQ::random(&mut rng, spec, n, k);
            for m in [
                1usize, 2, 5, 8, 12, 16, 17, 28, 30, 32, 33, 48, 64, 100, 256,
            ] {
                // The plain product (every kernel of the planner for this number of rows).
                let x: Vec<f64> = (0..m * k)
                    .map(|_| round_to(spec.dtype, rng.normal()))
                    .collect();
                let first = run_plain_matmul(&device, &kernels, &q, &x, m, None);
                let differing = (0..7)
                    .filter(|_| run_plain_matmul(&device, &kernels, &q, &x, m, None) != first)
                    .count();
                products += 1;
                if differing > 0 {
                    unstable.push(format!(
                        "{spec:?} m={m} n={n} k={k} plain: {differing} of 8 runs differ"
                    ));
                }
                // With fused work (the simdgroup-matrix kernel, up to 48 rows).
                for fusion in fusions {
                    if m > 48 || (fusion.act == AffineAct::GatedSilu && m > 24) {
                        continue;
                    }
                    let p = FusedProblem::random(&mut rng, spec, m, k, fusion.out_columns(n));
                    let (first, _) = run_fused(&device, &kernels, &q, m, &fusion, false, None, &p);
                    let differing = (0..7)
                        .filter(|_| {
                            run_fused(&device, &kernels, &q, m, &fusion, false, None, &p).0 != first
                        })
                        .count();
                    products += 1;
                    if differing > 0 {
                        unstable.push(format!(
                            "{spec:?} m={m} n={n} k={k} {fusion:?}: {differing} of 8 runs differ"
                        ));
                    }
                }
            }
        }
    }
    eprintln!(
        "[nax_bounds child] without the accelerators: {products} products, {} unstable",
        unstable.len()
    );
    for u in &unstable {
        eprintln!("[nax_bounds child] UNSTABLE {u}");
    }
}

fn run_child(name: &str, extra_env: &[(&str, &str)]) -> (bool, String) {
    let exe = std::env::current_exe().unwrap();
    let mut command = std::process::Command::new(exe);
    command
        .args([
            &format!("affine_quantized_tests::nax_bounds::{name}"),
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("MTL_SHADER_VALIDATION", "1")
        .env("MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1");
    for (k, v) in extra_env {
        command.env(k, v);
    }
    let output = command.output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).to_string()
            + &String::from_utf8_lossy(&output.stdout),
    )
}

/// The reports of the layer in a child's output: "Invalid device load/store", "Invalid threadgroup load/store", ...
fn count_reports(text: &str) -> usize {
    text.lines().filter(|l| l.starts_with("Invalid ")).count()
}

/// `kernel function: line` of the reports, with how many there were.
fn summarize_reports(text: &str) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut kernel = String::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Invalid ") {
            let what = rest.split(" at offset").next().unwrap_or("").to_string();
            kernel = rest
                .split("executing kernel function: ")
                .nth(1)
                .unwrap_or("")
                .trim()
                .trim_matches('"')
                .to_string();
            kernel = format!("{what} in {kernel}");
        } else if let Some(frame) = line.trim().strip_prefix("* frame #0: ") {
            *counts.entry(format!("{kernel}: {frame}")).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(|(k, v)| format!("{v} x {k}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// What the shader validation layer says about the neural-accelerator kernels, re-checkable: runs the products of
/// children with `MTL_SHADER_VALIDATION=1` (the layer's most aggressive setting, `RESOURCE_USAGE=0`, as well as the
/// default).
///
/// * On the build without the multiplies of the accelerators (the same addresses, loads, stores and control flow),
///   the layer reports nothing: it finds no access outside of a buffer in any kernel.
/// * With one access site displaced outside of its buffer the layer does report it (the negative control: it can see).
/// * On the shipped kernels the layer's instrumented build of the matrix-vector (and now and then the tile) kernel is
///   known to give wrong addresses (offsets of gigabytes in a buffer of 300 KB) and wrong results: reported, not
///   asserted (see the module documentation of `nax_bounds`, and `NAX_VALIDATION.md`).
///
/// Run: `cargo test --lib -- --ignored nax_kernels_under_shader_validation --nocapture`.
#[test]
#[ignore = "runs children under MTL_SHADER_VALIDATION=1"]
fn nax_kernels_under_shader_validation() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    for (what, env) in [
        ("default checks", vec![]),
        (
            "RESOURCE_USAGE=0",
            vec![("MTL_SHADER_VALIDATION_RESOURCE_USAGE", "0")],
        ),
    ] {
        let (ok, text) = run_child("layer_child_no_mma", &env);
        let device = text
            .lines()
            .filter(|l| l.starts_with("Invalid device"))
            .count();
        eprintln!(
            "[nax_bounds] build without the multiplies, layer with {what}: child ok={ok}, {device} reports of device memory, {} of other memory\n{}",
            count_reports(&text) - device,
            summarize_reports(&text)
        );
        assert!(ok, "the child failed:\n{text}");
        // (The layer reports now and then an "Invalid threadgroup store" at the store of the partial results of the kernel
        // with 8 simdgroups and 32 columns, which has 16 KB of threadgroup memory: at offsets of 37124 and 20451620 in an
        // array of 16128 bytes whose index the checks of this module see inside of the array every time. The same artifact
        // as in the kernels of every GPU, see NAX_BOUNDS.md.)
        assert_eq!(
            device, 0,
            "the layer reports accesses of device memory outside of buffers on the build without the multiplies:\n{}",
            summarize_reports(&text)
        );
        let (ok, text) = run_child("layer_child_shipped", &env);
        eprintln!(
            "[nax_bounds] shipped kernels, layer with {what}: child ok={ok}, {} reports\n{}",
            count_reports(&text),
            summarize_reports(&text)
        );
    }
    for (what, env) in [
        ("default checks", vec![]),
        (
            "RESOURCE_USAGE=0",
            vec![("MTL_SHADER_VALIDATION_RESOURCE_USAGE", "0")],
        ),
    ] {
        let (ok, text) = run_child("layer_child_without_the_accelerators", &env);
        eprintln!(
            "[nax_bounds] kernels of every GPU (accelerators off), layer with {what}: child ok={ok}, {} reports\n{}\n{}",
            count_reports(&text),
            summarize_reports(&text),
            text.lines()
                .filter(|l| l.contains("[nax_bounds child]"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    for (what, env) in [
        ("default checks", vec![]),
        (
            "RESOURCE_USAGE=0",
            vec![("MTL_SHADER_VALIDATION_RESOURCE_USAGE", "0")],
        ),
    ] {
        let (ok, text) = run_child("layer_child_gemm", &env);
        eprintln!(
            "[nax_bounds] gemm_nax (shipped), layer with {what}: child ok={ok}, {} reports\n{}\n{}",
            count_reports(&text),
            summarize_reports(&text),
            text.lines()
                .filter(|l| l.contains("[nax_bounds child]"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    let (ok, text) = run_child("layer_child_displaced", &[]);
    let reports = count_reports(&text);
    eprintln!(
        "[nax_bounds] displaced sites, layer with default checks: child ok={ok}, {reports} reports"
    );
    assert!(ok, "the child failed:\n{text}");
    assert!(
        reports >= 7,
        "the layer does not report accesses that are displaced outside of their buffers ({reports} reports):\n{text}"
    );
}

// ---------------------------------------------------------------------------------------------
// The platform
// ---------------------------------------------------------------------------------------------

/// A "guard page" cannot be the ground truth on a system with these accelerators: an access of a GPU kernel to memory
/// that no buffer covers does not fault. It reads zeros (a load) or is dropped (a store); the command buffer completes
/// without error, for addresses just behind a buffer and for wild ones alike. (macOS 26.7, Apple M5 Max, Metal 4.0.)
/// This test shows it: if it ever fails, the GPU of the system faults on such accesses, and a guard-page test
/// (buffers made with `newBufferWithBytesNoCopy` over `mmap`ed pages, the page behind them unmapped) can be added to
/// the checks of this module.
#[test]
#[ignore = "documents the behavior of the GPU for accesses outside of every buffer"]
fn gpu_does_not_fault_on_invalid_addresses() {
    let device = device();
    let source = r#"
#include <metal_stdlib>
using namespace metal;
kernel void load_at(const device uchar* base [[buffer(0)]], device uint* out [[buffer(1)]], constant long& off [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid == 0) { out[0] = uint(base[off]); }
}
kernel void store_at(device uchar* base [[buffer(0)]], constant long& off [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid == 0) { base[off] = 7; }
}
kernel void load_absolute(device uint* out [[buffer(1)]], constant ulong& addr [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid == 0) { out[0] = uint(*(const device uchar*)addr); }
}
"#;
    let library = device
        .new_library_with_source(source, Some(&compile_options()))
        .unwrap();
    let pipeline = |name: &str| {
        let f = library.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let (load_at, store_at, load_absolute) = (
        pipeline("load_at"),
        pipeline("store_at"),
        pipeline("load_absolute"),
    );
    let page = 16384usize;
    let data = new_buffer(&device, &vec![0xABu8; 4 * page]);
    let out = zero_buffer(&device, 16);
    let mut faulted = Vec::new();
    // `status`: whether the command buffer completed without an error.
    let mut attempt = |what: &str, f: &dyn Fn(&ComputeCommandEncoder)| -> Option<u32> {
        let result = COMMANDS.with(|commands| {
            {
                let encoder = commands.command_encoder().unwrap();
                let enc: &ComputeCommandEncoder = encoder.as_ref();
                f(enc);
            }
            commands.wait_until_completed()
        });
        if result.is_err() {
            faulted.push(what.to_string());
        }
        let value = read::<u32>(&out, 1)[0];
        eprintln!(
            "[nax_bounds platform] {what}: {}, value read {value:#x}",
            if result.is_ok() { "no error" } else { "ERROR" }
        );
        Some(value)
    };
    for off in [
        4 * page as i64 - 1,
        4 * page as i64,
        4 * page as i64 + 1,
        5 * page as i64,
        4 * page as i64 + (1 << 20),
        1 << 40,
        -1,
        -(1 << 40),
    ] {
        let at_end = |enc: &ComputeCommandEncoder| {
            enc.set_compute_pipeline_state(&load_at);
            enc.set_input_buffer(0, Some(&data), 0);
            enc.set_output_buffer(1, Some(&out), 0);
            enc.set_bytes(2, &off);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        };
        attempt(&format!("load at buffer + {off}"), &at_end);
    }
    // (Not just behind the buffer: a store that lands in another buffer would corrupt it.)
    for off in [1i64 << 40, -(1 << 40)] {
        let st = |enc: &ComputeCommandEncoder| {
            enc.set_compute_pipeline_state(&store_at);
            enc.set_output_buffer(0, Some(&data), 0);
            enc.set_bytes(2, &off);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        };
        attempt(&format!("store at buffer + {off}"), &st);
    }
    for addr in [0u64, 8, 0xdead_0000_0000, 0xffff_ffff_0000_0000] {
        let ld = |enc: &ComputeCommandEncoder| {
            enc.set_compute_pipeline_state(&load_absolute);
            enc.set_output_buffer(1, Some(&out), 0);
            enc.set_bytes(2, &addr);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        };
        attempt(&format!("load at the address {addr:#x}"), &ld);
    }
    assert!(
        faulted.is_empty(),
        "the GPU now faults on accesses outside of every buffer ({faulted:?}): guard pages can be used, see the documentation of this test"
    );
}

// ---------------------------------------------------------------------------------------------
// A large arena
// ---------------------------------------------------------------------------------------------

const MB: usize = 1 << 20;

/// The operands of a product placed inside of ONE buffer of 96 MB that is filled with 0xFF, a megabyte or more
/// apart: a store of the shipped kernel (with the multiplies of the accelerators and without any check) that lands
/// anywhere inside of the arena but in the result is seen afterwards. The poison windows of the other tests see a
/// store within 4 KB of an operand; this one sees a wild store of up to 90 MB (the offsets that the validation layer
/// reports are gigabytes). Returns the number of bytes outside of the result that changed.
fn wild_stores_in_arena(
    device: &Device,
    kernels: &Kernels,
    product: &AffineProduct,
) -> (usize, Vec<u8>) {
    let arena_len = 96 * MB;
    let arena = device.new_buffer(arena_len, RESOURCE_OPTIONS).unwrap();
    // The operands at these offsets (all multiples of 256 bytes); the result 64 MB in.
    let at = [
        16 * MB,
        32 * MB,
        40 * MB,
        48 * MB,
        64 * MB,
        80 * MB,
        84 * MB,
        88 * MB,
    ];
    unsafe { std::ptr::write_bytes(arena.contents(), 0xFF, arena_len) };
    let spec = product.spec;
    let operands = [
        as_bytes(&product.q.words),
        dtype_bytes(spec.scale_dtype, &product.q.scales),
        dtype_bytes(spec.scale_dtype, &product.q.biases),
        dtype_bytes(spec.dtype, &product.x),
        vec![0u8; product.m * product.n_out() * dtype_size(spec.dtype)],
        dtype_bytes(spec.dtype, &product.p.norm_weight),
        dtype_bytes(spec.dtype, &product.p.bias),
        dtype_bytes(spec.dtype, &product.p.residual),
    ];
    for (i, bytes) in operands.iter().enumerate() {
        assert!(
            at[i] + bytes.len() < arena_len
                && (i + 1 == at.len() || at[i] + bytes.len() < at[i + 1])
        );
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), arena.contents().add(at[i]), bytes.len())
        };
    }
    let before = read::<u8>(&arena, arena_len);
    let off = |i: usize| BufferOffset {
        buffer: &arena,
        offset_in_bytes: at[i],
    };
    let args = AffineFusionArgs {
        norm_weight: product.fusion.norm.then(|| off(5)),
        norm_eps: product.p.eps,
        bias: product.fusion.bias.then(|| off(6)),
        residual: product.fusion.residual.then(|| off(7)),
    };
    run(device, |encoder| {
        dispatch_matmul(
            device,
            &encoder,
            kernels,
            spec,
            product.plan,
            (product.m, product.n, product.k),
            off(3),
            (off(0), off(1), off(2)),
            None,
            Some((&product.fusion, &args)),
            off(4),
            None,
        )
    });
    let after = read::<u8>(&arena, arena_len);
    let out_len = operands[4].len();
    let mut changed = 0;
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        if a != b && !(at[4]..at[4] + out_len).contains(&i) {
            changed += 1;
        }
    }
    (changed, after[at[4]..at[4] + out_len].to_vec())
}

/// No shipped kernel stores anywhere but in the result (checked over 96 MB around the operands), for products with
/// many threadgroups where the validation layer's instrumented build writes to wild addresses.
#[test]
fn shipped_kernels_store_only_in_the_result() {
    let device = device();
    if !nax_here(&device) {
        eprintln!("[nax_bounds] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(0x4A60);
    let none = AffineFusion::default();
    let cases = [
        (
            f16_spec(4, 64),
            (94usize, 1536usize, 1024usize),
            Plan::Nax { wk: 8, bn: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (256, 1536, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (16, 12288, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (200, 4096, 1024),
            Plan::Nax { wk: 4, bn: 32 },
            none,
        ),
        (
            f16_spec(8, 64),
            (256, 1536, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (100, 3072, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            AffineFusion {
                residual: true,
                bias: true,
                act: AffineAct::GeluErf,
                ..none
            },
        ),
        (
            f16_spec(4, 64),
            (96, 3072, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            AffineFusion {
                act: AffineAct::GatedSilu,
                residual: true,
                ..none
            },
        ),
        (
            f16_spec(4, 64),
            (96, 1536, 1024),
            Plan::Nax { wk: 8, bn: 32 },
            AffineFusion { norm: true, ..none },
        ),
        (
            f16_spec(8, 64),
            (513, 1000, 192),
            Plan::NaxTile { bm: 32 },
            none,
        ),
        (
            f16_spec(8, 64),
            (33, 4096, 3072),
            Plan::NaxTile { bm: 32 },
            none,
        ),
        (
            f16_spec(4, 64),
            (1500, 1536, 1024),
            Plan::NaxTile { bm: 64 },
            none,
        ),
    ];
    for (spec, mnk, plan, fusion) in cases {
        let product = AffineProduct::random(&mut rng, spec, mnk, fusion, plan, mnk.0 > 16);
        let (changed, result) = wild_stores_in_arena(&device, &kernels, &product);
        let (reference, intact) = product.run_unchecked(&device, &kernels, [PAD; 8], 0xFF);
        assert!(intact);
        eprintln!(
            "[nax_bounds] arena: {spec:?} {plan:?} {mnk:?} {fusion:?}: {changed} bytes outside of the result changed, result {} the one in its own buffers",
            if result == reference { "equals" } else { "DIFFERS from" }
        );
        assert_eq!(
            changed, 0,
            "a shipped kernel stored outside of its result: {plan:?} {mnk:?}"
        );
        assert!(
            result == reference,
            "{plan:?} {mnk:?}: another result with the operands in one arena"
        );
    }
}

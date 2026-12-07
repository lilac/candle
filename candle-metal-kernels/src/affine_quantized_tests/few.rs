//! The few-vector kernel `affine_qmv_few_*` (`affine_quantized.metal`): one to three activation rows with the work
//! of a decode step (the norm of the activations, a bias, an activation, the gated activation of a feed-forward
//! block, a residual) fused around the product.
//!
//! * `few_kernels_match_the_reference`: against the f64 reference of the fused work over a matrix of formats
//!   (bits 3, 4, 6, 8 by group sizes 32, 64, 128 by the three dtypes of the activations), the K of the models
//!   (896, 1024, 2048, 3072), numbers of columns that are not a multiple of any tile, 1 to 4 rows (the host's
//!   choice, and the kernel by name for 1 to 3) and every fusion; `few_kernels_match_the_reference_everywhere` is
//!   the complete product of all of them (ignored: minutes);
//! * `few_kernels_stay_in_bounds`: every operand and the result in exact windows of poisoned memory: the same bits
//!   as with clean surroundings, nothing written outside of the result, and the negative control that cutting a
//!   window short changes the result;
//! * `few_kernels_planner_choices`: which products the host gives the kernel (and which it does not);
//! * `precompiled_few_kernels_give_bit_identical_products`: the libraries compiled ahead of time against the ones
//!   compiled from source;
//! * `few_kernels_give_the_same_bits_run_after_run`: the same product gives the same bits every time, which is what
//!   the validation layers' instrumented build of the kernel did not (the products that the host gives the kernel:
//!   the contract), `few_kernels_by_name_give_the_same_bits_run_after_run` the same for the products that only a caller
//!   that names the kernel runs (one of them is known to differ under the layers, see its docs) and
//!   `few_kernels_give_the_same_bits_when_compiled_anew` (ignored) for a pipeline compiled for every run.
//!
//! The activations beyond the range of the dtype are in `fused_norm_of_activations_beyond_the_range_of_the_dtype`,
//! and the binding of every buffer to the encoder in `every_buffer_of_a_fused_product_is_known_to_the_encoder`
//! (both name the kernel as one of their plans).

use super::*;
use crate::kernels::affine_quantized::{set_few_override, FewOverride};

/// The plan of the kernel the host uses for `m` rows (1 to 3).
fn few(m: usize) -> Plan {
    Plan::Few {
        mt: m,
        r: 1,
        nsg: 2,
    }
}

fn is_few(
    device: &Device,
    spec: AffineQuantSpec,
    mnk: (usize, usize, usize),
    f: &AffineFusion,
) -> bool {
    affine_fused_matmul_kernel_name(device, spec, mnk, f).starts_with("affine_qmv_few_")
}

/// Runs the fusion `fusion` of `q` for `m` rows with the planner's choice and, for 1 to 3 rows, with the kernel
/// by name, against the f64 reference. Returns the number of products and the worst ratio of error to allowed error.
#[allow(clippy::too_many_arguments)]
fn check_few(
    rng: &mut Rng,
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    fusion: &AffineFusion,
) -> (usize, f64) {
    let spec = q.spec;
    let n_out = fusion.out_columns(q.n);
    let p = FusedProblem::random(rng, spec, m, q.k, n_out);
    let mut plans: Vec<Option<Plan>> = Vec::new();
    // (when the host chooses the kernel anyway the second run would be the same one)
    let by_planner_is_few = is_few(device, spec, (m, q.n, q.k), fusion);
    if affine_fused_matmul_supported(device, spec, (m, q.n, q.k), fusion) && !by_planner_is_few {
        plans.push(None);
    }
    if m <= 3 {
        plans.push(Some(few(m)));
    }
    // The reference of the kernels that compute with the weights as they are, and (for the neural accelerators,
    // which the host chooses for 4 rows) the one with the larger bound of the kernels that round them.
    let mut references: [Option<(Vec<f64>, Vec<f64>)>; 2] = [None, None];
    let (mut products, mut worst) = (0, 0f64);
    for forced in plans {
        let (got, rounds) = run_fused(device, kernels, q, m, fusion, false, forced, &p);
        let (want, acc_err) = references[usize::from(rounds)].get_or_insert_with(|| {
            let rounding = if rounds {
                nax_rounding(spec.dtype)
            } else {
                0.0
            };
            reference_fused(q, &p, m, fusion, rounding)
        });
        let what = format!("{forced:?}");
        worst = worst.max(compare_fused(q, &p, m, fusion, &got, want, acc_err, &what));
        products += 1;
    }
    (products, worst)
}

/// Formats, shapes and rows against the f64 reference, rotating through the dimensions that the products of a
/// decoder have (so that every K meets every dtype, every group size and every number of bits) instead of taking
/// their complete product, which `few_kernels_match_the_reference_everywhere` does.
#[test]
fn few_kernels_match_the_reference() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xF3);
    let all = fusions();
    let (mut products, mut worst) = (0, 0f64);
    let mut kernel_names = std::collections::BTreeSet::new();
    let mut case = 0usize;
    for (bi, bits) in [3usize, 4, 6, 8].into_iter().enumerate() {
        for (gi, group_size) in [32usize, 64, 128].into_iter().enumerate() {
            for (di, dtype) in DTYPES.into_iter().enumerate() {
                case += 1;
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype: dtype,
                };
                let k = [896usize, 1024, 2048, 3072][(bi + gi + di) % 4];
                // Odd numbers of columns for 1 to 3 rows, so that no tile of any kernel is complete: 37 and 257 (for
                // the gated activation 74 and 514 rows of the matrix: the same numbers of columns of the result);
                // the kernels that the host chooses for 4 rows take multiples of 8: 40 and 264.
                let wide = (bi + 2 * gi + di) % 2;
                let n_few = [37usize, 257][wide];
                let n_four = [40usize, 264][wide];
                let q_of = |n_out: usize, rng: &mut Rng| {
                    (
                        HostQ::random(rng, spec, n_out, k),
                        HostQ::random(rng, spec, 2 * n_out, k),
                    )
                };
                let (plain, gated) = q_of(n_few, &mut rng);
                let (plain4, gated4) = q_of(n_four, &mut rng);
                for m in 1..=4usize {
                    for pick in 0..2usize {
                        let fusion = all[(case * 5 + m * 3 + pick * 4 + 1) % all.len()];
                        let (plain, gated) = if m == 4 {
                            (&plain4, &gated4)
                        } else {
                            (&plain, &gated)
                        };
                        let q = if fusion.act == AffineAct::GatedSilu {
                            gated
                        } else {
                            plain
                        };
                        kernel_names.insert(affine_fused_matmul_kernel_name(
                            &device,
                            spec,
                            (m, q.n, k),
                            &fusion,
                        ));
                        let (count, w) = check_few(&mut rng, &device, &kernels, q, m, &fusion);
                        assert!(count > 0, "m={m} {fusion:?}: nothing ran");
                        products += count;
                        worst = worst.max(w);
                    }
                }
            }
        }
    }
    assert!(products > 250, "{products}");
    eprintln!(
        "[few kernels] {products} products, worst error / allowed {worst:.3}, the host chose: {kernel_names:?}"
    );
}

/// The complete product of the formats (bits 2 to 8 but 7, the three group sizes, the three dtypes), the K of the
/// models, narrow and wide matrices, 1 to 4 rows and every fusion. Minutes in a release build.
#[test]
#[ignore = "the complete matrix takes minutes: cargo test --release -- --ignored few_kernels_match_the_reference_everywhere"]
fn few_kernels_match_the_reference_everywhere() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xF4);
    let all = fusions();
    let (mut products, mut worst) = (0, 0f64);
    for bits in [1usize, 2, 3, 4, 5, 6, 8] {
        for group_size in [32usize, 64, 128] {
            for dtype in DTYPES {
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype: dtype,
                };
                for k in [896usize, 1024, 2048, 3072] {
                    for n_out in [5usize, 37, 130, 1021] {
                        let plain = HostQ::random(&mut rng, spec, n_out, k);
                        let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
                        for m in 1..=4usize {
                            for fusion in &all {
                                let q = if fusion.act == AffineAct::GatedSilu {
                                    &gated
                                } else {
                                    &plain
                                };
                                let (count, w) =
                                    check_few(&mut rng, &device, &kernels, q, m, fusion);
                                products += count;
                                worst = worst.max(w);
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("[few kernels, everywhere] {products} products, worst error / allowed {worst:.3}");
}

/// Scales and biases of another dtype than the activations (the scales of a model are often `f16` while the
/// activations are `bf16` or `f32`).
#[test]
fn few_kernels_with_scales_of_another_dtype() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xF5);
    let all = fusions();
    let mut products = 0;
    for (dtype, scale_dtype) in [
        (DType::F32, DType::F16),
        (DType::BF16, DType::F16),
        (DType::F16, DType::F32),
        (DType::F16, DType::BF16),
    ] {
        let spec = AffineQuantSpec {
            bits: 4,
            group_size: 64,
            dtype,
            scale_dtype,
        };
        let (n_out, k) = (101usize, 896usize);
        let plain = HostQ::random(&mut rng, spec, n_out, k);
        let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
        for m in 1..=3usize {
            for fusion in &all {
                let q = if fusion.act == AffineAct::GatedSilu {
                    &gated
                } else {
                    &plain
                };
                products += check_few(&mut rng, &device, &kernels, q, m, fusion).0;
            }
        }
    }
    assert!(products > 100, "{products}");
}

/// What the operands of a fused product are cut short by: `x` values off the end of the window of the activations,
/// and so on (the negative controls of `few_kernels_stay_in_bounds`).
#[derive(Clone, Copy, Default)]
struct Cut {
    x: usize,
    norm_weight: usize,
    bias: usize,
    residual: usize,
}

/// Runs `fusion` of the operands `p` with every operand and the result in exact-size windows of larger buffers
/// whose surroundings are poisoned (`poisoned`), or in plain buffers of their own size. Returns the bytes of the
/// result and whether the poison around it is untouched.
#[allow(clippy::too_many_arguments)]
fn run_few_windowed(
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    p: &FusedProblem,
    m: usize,
    fusion: &AffineFusion,
    forced: Option<Plan>,
    poisoned: bool,
    cut: Cut,
) -> (Vec<u8>, bool) {
    let spec = q.spec;
    let n_out = fusion.out_columns(q.n);
    let operand = |bytes: &[u8]| -> (Buffer, usize) {
        if poisoned {
            windowed(device, bytes)
        } else {
            (new_buffer(device, bytes), 0)
        }
    };
    let values =
        |dtype: DType, v: &[f64], missing: usize| dtype_bytes(dtype, &v[..v.len() - missing]);
    let (wb, wo) = operand(&as_bytes(&q.words));
    let (sb, so) = operand(&dtype_bytes(spec.scale_dtype, &q.scales));
    let (bb, bo_) = operand(&dtype_bytes(spec.scale_dtype, &q.biases));
    let (xb, xo) = operand(&values(spec.dtype, &p.x, cut.x));
    let (nb, no) = operand(&values(spec.dtype, &p.norm_weight, cut.norm_weight));
    let (biasb, biaso) = operand(&values(spec.dtype, &p.bias, cut.bias));
    let (rb, ro) = operand(&values(spec.dtype, &p.residual, cut.residual));
    let out_bytes = m * n_out * dtype_size(spec.dtype);
    let (ob, oo) = operand(&vec![0u8; out_bytes]);
    let at = |buffer, offset_in_bytes| BufferOffset {
        buffer,
        offset_in_bytes,
    };
    let args = AffineFusionArgs {
        norm_weight: fusion.norm.then(|| at(&nb, no)),
        norm_eps: p.eps,
        bias: fusion.bias.then(|| at(&biasb, biaso)),
        residual: fusion.residual.then(|| at(&rb, ro)),
    };
    run(device, |encoder| match forced {
        None => call_affine_matmul_t_fused(
            device,
            encoder,
            kernels,
            spec,
            (m, q.n, q.k),
            at(&xb, xo),
            (at(&wb, wo), at(&sb, so), at(&bb, bo_)),
            at(&ob, oo),
            fusion,
            &args,
        ),
        Some(plan) => dispatch_matmul(
            device,
            &encoder,
            kernels,
            spec,
            plan,
            (m, q.n, q.k),
            at(&xb, xo),
            (at(&wb, wo), at(&sb, so), at(&bb, bo_)),
            None,
            Some((fusion, &args)),
            at(&ob, oo),
            None,
        ),
    });
    let all = if poisoned {
        read::<u8>(&ob, PAD + out_bytes + PAD)
    } else {
        read::<u8>(&ob, out_bytes)
    };
    if !poisoned {
        return (all, true);
    }
    let intact =
        all[..PAD].iter().all(|&b| b == 0xFF) && all[PAD + out_bytes..].iter().all(|&b| b == 0xFF);
    (all[PAD..PAD + out_bytes].to_vec(), intact)
}

/// The kernel neither reads nor writes outside of the buffers it is given: with the weights, the scales, the
/// biases, the activations, the norm weight, the bias, the residual and the result in exact windows of poisoned
/// buffers (NaN for every float dtype, all ones for packed values) the result is bit for bit the one with clean
/// buffers, and the poison around the result is intact. K = 896 is not a multiple of any block of the other
/// kernels and the number of columns is odd. The negative control: cutting a few values off the end of one
/// operand's window makes the kernel read poison, which must reach the result.
#[test]
fn few_kernels_stay_in_bounds() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xF6);
    let all = fusions();
    let mut products = 0;
    for bits in [3usize, 4, 6, 8] {
        for dtype in DTYPES {
            let spec = AffineQuantSpec {
                bits,
                group_size: 64,
                dtype,
                scale_dtype: dtype,
            };
            let (n_out, k) = (37usize, 896usize);
            let plain = HostQ::random(&mut rng, spec, n_out, k);
            let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
            for m in 1..=3usize {
                for fusion in &all {
                    let q = if fusion.act == AffineAct::GatedSilu {
                        &gated
                    } else {
                        &plain
                    };
                    let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                    // (the host's own choice when it has a kernel for this: not for the norm with 2 or 3 rows
                    // and the odd number of columns, where the composition runs)
                    let planned = affine_fused_matmul_supported(&device, spec, (m, q.n, k), fusion);
                    for forced in [planned.then_some(None), Some(Some(few(m)))]
                        .into_iter()
                        .flatten()
                    {
                        let what = format!("{bits} bits {dtype:?} m={m} {fusion:?} {forced:?}");
                        let (clean, _) = run_few_windowed(
                            &device,
                            &kernels,
                            q,
                            &p,
                            m,
                            fusion,
                            forced,
                            false,
                            Cut::default(),
                        );
                        let (got, intact) = run_few_windowed(
                            &device,
                            &kernels,
                            q,
                            &p,
                            m,
                            fusion,
                            forced,
                            true,
                            Cut::default(),
                        );
                        assert!(intact, "{what}: the kernel wrote outside of its result");
                        assert!(
                            got == clean,
                            "{what}: the result depends on the memory around the operands"
                        );
                        // Cutting an operand short: the poison must reach the result.
                        let cuts = [
                            (
                                "activations",
                                Cut {
                                    x: 8,
                                    ..Cut::default()
                                },
                                true,
                            ),
                            (
                                "norm weight",
                                Cut {
                                    norm_weight: 8,
                                    ..Cut::default()
                                },
                                fusion.norm,
                            ),
                            (
                                "bias",
                                Cut {
                                    bias: 8,
                                    ..Cut::default()
                                },
                                fusion.bias,
                            ),
                            (
                                "residual",
                                Cut {
                                    residual: 8,
                                    ..Cut::default()
                                },
                                fusion.residual,
                            ),
                        ];
                        for (name, cut, used) in cuts {
                            if !used {
                                continue;
                            }
                            let (short, _) = run_few_windowed(
                                &device, &kernels, q, &p, m, fusion, forced, true, cut,
                            );
                            assert!(
                                short != clean,
                                "{what}: the poison of the {name} does not reach the result"
                            );
                        }
                        products += 1;
                    }
                }
            }
        }
    }
    assert!(products > 400, "{products}");
}

/// Which products the host gives the kernel: one row with any fusion, two rows when the fused work is the bias, an
/// activation or a residual (not the norm, not the gated activation, where the other kernels are faster), three
/// of them only where the simdgroup-matrix kernel cannot take the product, never four or more; a `k` that is a
/// multiple of 32 and not of 128 only here; and the override that turns the kernel off, or gives it another shape.
#[test]
fn few_kernels_planner_choices() {
    // (the override is process-wide: a guard puts it back whatever happens, and nothing else sets it)
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            set_few_override(FewOverride::Planner);
        }
    }
    let _restore = Restore;
    let device = device();
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let name = |mnk, f: &AffineFusion| affine_fused_matmul_kernel_name(&device, spec, mnk, f);
    let none = AffineFusion::default();
    let all = fusions();
    for fusion in &all {
        let norm_or_gated = fusion.norm || fusion.act == AffineAct::GatedSilu;
        let n = if fusion.act == AffineAct::GatedSilu {
            256
        } else {
            128
        };
        for (m, few_expected) in [
            (1usize, true),
            (2, !norm_or_gated),
            (3, false),
            (4, false),
            (8, false),
            (48, false),
        ] {
            let got = name((m, n, 1024), fusion);
            assert_eq!(
                got.starts_with("affine_qmv_few_"),
                few_expected,
                "m={m} {fusion:?}: {got}"
            );
            if few_expected {
                assert_eq!(got, format!("affine_qmv_few_m{m}_r1_s2"));
            }
        }
    }
    // The rule that the determinism tests use to split their matrix into the products of the host and the ones that
    // only a caller that names the kernel runs is the planner's, for every product of that matrix.
    let mut by_planner = 0;
    for dtype in DTYPES {
        for (bits, group_size) in DETERMINISM_FORMATS {
            let spec = AffineQuantSpec {
                bits,
                group_size,
                dtype,
                scale_dtype: dtype,
            };
            for (n_out, k) in DETERMINISM_SHAPES {
                for m in DETERMINISM_ROWS {
                    for fusion in &all {
                        let n = if fusion.act == AffineAct::GatedSilu {
                            2 * n_out
                        } else {
                            n_out
                        };
                        let got = affine_fused_matmul_kernel_name(&device, spec, (m, n, k), fusion);
                        let expected = planner_gives_the_few_kernel(spec, m, n_out, k, fusion);
                        assert_eq!(
                            got.starts_with("affine_qmv_few_"),
                            expected,
                            "{bits} bits g{group_size} {dtype:?} n={n_out} k={k} m={m} {fusion:?}: {got}"
                        );
                        by_planner += usize::from(expected);
                    }
                }
            }
        }
    }
    // (324 of the 648 products of the matrix: 216 of one row, 72 of two, 36 of three)
    assert_eq!(by_planner, 324);
    // A k that the simdgroup-matrix kernels cannot take (not a multiple of 128), or a number of columns that is not
    // a multiple of 8: only the kernel has up to three rows of it (not with a norm, and not four).
    let residual = AffineFusion {
        residual: true,
        ..none
    };
    assert!(name((1, 64, 192), &residual).starts_with("affine_qmv_few_"));
    assert!(!name((8, 64, 192), &residual).starts_with("affine_qmv_few_"));
    for odd in [(3, 64, 192), (3, 37, 1024), (3, 100, 3072 + 64)] {
        assert_eq!(name(odd, &residual), "affine_qmv_few_m3_r1_s2", "{odd:?}");
        assert_eq!(
            name(
                odd,
                &AffineFusion {
                    norm: true,
                    ..residual
                }
            ),
            "none",
            "{odd:?} with a norm"
        );
    }
    assert!(!name((4, 37, 1024), &residual).starts_with("affine_qmv_few_"));
    // k a multiple of the group size and of 32 only.
    let spec32 = AffineQuantSpec {
        group_size: 32,
        ..spec
    };
    assert!(
        affine_fused_matmul_kernel_name(&device, spec32, (1, 64, 96), &residual)
            .starts_with("affine_qmv_few_")
    );
    assert_eq!(
        affine_fused_matmul_kernel_name(&device, spec32, (1, 64, 80), &residual),
        "none"
    );
    // k a multiple of 32 and not of the group size (64): not this kernel either
    assert!(!name((1, 64, 96), &residual).starts_with("affine_qmv_few_"));
    // The gated activation takes an even number of rows of the matrix and no bias.
    let gated = AffineFusion {
        act: AffineAct::GatedSilu,
        ..none
    };
    assert!(name((1, 130, 256), &gated).starts_with("affine_qmv_few_"));
    assert_eq!(name((1, 131, 256), &gated), "none");
    assert_eq!(
        name(
            (1, 130, 256),
            &AffineFusion {
                bias: true,
                ..gated
            }
        ),
        "none"
    );
    // The override: off, and another shape (only the shapes of the build exist).
    set_few_override(FewOverride::Off);
    for m in 1..=3 {
        assert!(!name((m, 128, 1024), &residual).starts_with("affine_qmv_few_"));
    }
    set_few_override(FewOverride::Shape { r: 1, nsg: 2 });
    assert_eq!(name((2, 128, 1024), &residual), "affine_qmv_few_m2_r1_s2");
    set_few_override(FewOverride::Planner);
    assert_eq!(name((2, 128, 1024), &residual), "affine_qmv_few_m2_r1_s2");
}

/// Whether the Metal shader validation layer is on (`MTL_SHADER_VALIDATION=1`): the kernels that run are then the
/// layer's instrumented builds of the sources, compiled for every pipeline.
fn under_shader_validation() -> bool {
    crate::utils::get_env_bool("MTL_SHADER_VALIDATION", false)
}

/// The kernel that was compiled ahead of time gives bit for bit the results of the one compiled from source, for
/// every fusion and for 1 to 3 rows, whether the host chooses it or not (without precompiled libraries in the build
/// both sides are the same compile and there is nothing to check). Under `MTL_SHADER_VALIDATION=1` the two are
/// two instrumented builds, and a bit-for-bit comparison would hold the layer to more than it promises: both are
/// compared with the f64 reference instead (`few_kernels_give_the_same_bits_run_after_run` is the test that asks
/// for the same bits under the layer).
#[test]
fn precompiled_few_kernels_give_bit_identical_products() {
    let device = device();
    let precompiled = Kernels::with_aot(true);
    let compiled = Kernels::with_aot(false);
    let mut rng = Rng(0xF7);
    let all = fusions();
    let mut compared = 0;
    for (bits, group_size, dtype) in [
        (4usize, 64usize, DType::F16),
        (8, 64, DType::F16),
        (4, 32, DType::BF16),
        (3, 128, DType::F32),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n_out, k) = (131usize, 1024usize);
        let plain = HostQ::random(&mut rng, spec, n_out, k);
        let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
        for m in 1..=3usize {
            for fusion in &all {
                let q = if fusion.act == AffineAct::GatedSilu {
                    &gated
                } else {
                    &plain
                };
                let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                let (a, _) =
                    run_fused(&device, &precompiled, q, m, fusion, false, Some(few(m)), &p);
                let (b, _) = run_fused(&device, &compiled, q, m, fusion, false, Some(few(m)), &p);
                if under_shader_validation() {
                    let (want, acc_err) = reference_fused(q, &p, m, fusion, 0.0);
                    for (got, what) in [(&a, "precompiled"), (&b, "compiled")] {
                        compare_fused(q, &p, m, fusion, got, &want, &acc_err, what);
                    }
                } else {
                    assert!(
                        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{bits} bits g{group_size} {dtype:?} m={m} {fusion:?}"
                    );
                }
                compared += 1;
            }
        }
    }
    eprintln!(
        "[few precompiled] {compared} products compared, {} libraries from precompiled data, {} compiled",
        precompiled.stats().aot_libraries,
        compiled.stats().source_libraries
    );
}

/// How many times the tests that compare runs of one product with each other run it: `CANDLE_METAL_TEST_RUNS`, `default`
/// when it is not set (the matrix under the validation layers asks for more: what the layer's build of a kernel does
/// wrong happens in a few runs of a hundred).
fn runs_per_product(default: usize) -> usize {
    std::env::var("CANDLE_METAL_TEST_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(default)
}

/// The formats `(bits, group size)`, the shapes `(columns of the result, k)` and the numbers of rows of the matrix of
/// the determinism tests (by the three dtypes and the nine fusions of `fusions()`).
const DETERMINISM_FORMATS: [(usize, usize); 4] = [(3, 64), (4, 64), (6, 32), (8, 128)];
const DETERMINISM_SHAPES: [(usize, usize); 2] = [(131, 1024), (1536, 1024)];
const DETERMINISM_ROWS: [usize; 3] = [1, 2, 3];

/// Whether the host gives a product of the matrix above to the few-vector kernel (`few_plan`): one row with any
/// fusion, two rows without a norm and without the gated activation, three rows only for a product that the
/// simdgroup-matrix kernel cannot take (here: a number of columns that is not a multiple of 8, 131 of the shapes).
/// `few_kernels_planner_choices` compares the rule with the planner for every product of the matrix.
fn planner_gives_the_few_kernel(
    spec: AffineQuantSpec,
    m: usize,
    n_out: usize,
    k: usize,
    fusion: &AffineFusion,
) -> bool {
    let norm_or_gated = fusion.norm || fusion.act == AffineAct::GatedSilu;
    let mma_takes = spec.bits >= 2 && k.is_multiple_of(128) && n_out.is_multiple_of(8);
    m <= if norm_or_gated {
        1
    } else if mma_takes {
        2
    } else {
        3
    }
}

/// The one kind of product of the matrix that is known to give different bits from run to run under the validation
/// layers although nothing in the kernel differs between the runs: three rows with a norm and the gated activation,
/// `f32` activations, 3 bits (with and without a residual; seen at 1536 columns). In some runs the layers'
/// instrumented build of the kernel gives a wrong value in one of the 4608 of the result: a few runs in ten thousand
/// while other processes run big matmuls on the GPU, none without the layers (the README, "The few-vector kernel
/// under the validation layers", has what was measured). The host never gives the kernel more than one row with a
/// norm or the gated activation, so only a caller that names the kernel can run it.
fn known_unstable_by_name(dtype: DType, bits: usize, m: usize, fusion: &AffineFusion) -> bool {
    dtype == DType::F32 && bits == 3 && m == 3 && fusion.norm && fusion.act == AffineAct::GatedSilu
}

/// Which products of the matrix a determinism test runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scope {
    /// The products that the host gives the kernel (`planner_gives_the_few_kernel`): what a model runs.
    Planner,
    /// The others: only a caller that names the kernel runs them (the crate's own tests: a forced plan is crate-private).
    ByName,
    /// All of them.
    All,
}

impl Scope {
    fn takes(self, by_planner: bool) -> bool {
        match self {
            Scope::Planner => by_planner,
            Scope::ByName => !by_planner,
            Scope::All => true,
        }
    }
}

/// What `same_bits_run_after_run` found.
struct Determinism {
    products: usize,
    runs: usize,
    /// A description of every product whose results differ in any bit between two of its runs, with whether it is the
    /// known one (`known_unstable_by_name`).
    differing: Vec<(bool, String)>,
}

impl Determinism {
    /// The descriptions of the products that differ and are not the known one.
    fn unexpected(&self) -> Vec<&str> {
        self.differing
            .iter()
            .filter(|(known, _)| !known)
            .map(|(_, what)| what.as_str())
            .collect()
    }

    fn print(&self, label: &str) {
        let known = self.differing.iter().filter(|(known, _)| *known).count();
        eprintln!(
            "[few determinism{label}] {} products, {} runs, {} products whose bits differ between runs ({known} of them \
             the known by-name instance)",
            self.products,
            self.runs,
            self.differing.len()
        );
    }
}

/// Runs every product of the `scope` of the formats, shapes and rows `runs` times, with the kernel of the host's
/// choice for the rows (by name: whatever the planner would pick) and every fusion, and reports the number of
/// products, the number of runs, and a description of every product whose results differ in any bit between two of its
/// runs. With `fresh` every run takes a pipeline of its own, compiled anew; without it all the runs of a product share
/// one. Every product of the matrix gets its operands from the same stream of random numbers whatever the scope, so
/// the scopes together are the matrix of the tests that had no scope.
fn same_bits_run_after_run(
    formats: &[(usize, usize)],
    shapes: &[(usize, usize)],
    rows: &[usize],
    scope: Scope,
    fresh: bool,
    runs: usize,
) -> Determinism {
    let device = device();
    let mut rng = Rng(0xF9);
    let all = fusions();
    let mut found = Determinism {
        products: 0,
        runs: 0,
        differing: Vec::new(),
    };
    for dtype in DTYPES {
        for &(bits, group_size) in formats {
            let spec = AffineQuantSpec {
                bits,
                group_size,
                dtype,
                scale_dtype: dtype,
            };
            for &(n_out, k) in shapes {
                let plain = HostQ::random(&mut rng, spec, n_out, k);
                let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
                for &m in rows {
                    for fusion in &all {
                        let q = if fusion.act == AffineAct::GatedSilu {
                            &gated
                        } else {
                            &plain
                        };
                        let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                        if !scope.takes(planner_gives_the_few_kernel(spec, m, n_out, k, fusion)) {
                            continue;
                        }
                        let shared = (!fresh).then(Kernels::new);
                        let mut first: Option<Vec<f64>> = None;
                        found.products += 1;
                        for run_index in 0..runs {
                            let anew;
                            let kernels = match &shared {
                                Some(shared) => shared,
                                None => {
                                    anew = Kernels::new();
                                    &anew
                                }
                            };
                            let (got, _) =
                                run_fused(&device, kernels, q, m, fusion, false, Some(few(m)), &p);
                            found.runs += 1;
                            let Some(first) = &first else {
                                first = Some(got);
                                continue;
                            };
                            let width = fusion.out_columns(q.n);
                            let bad: Vec<usize> = (0..got.len())
                                .filter(|&i| first[i].to_bits() != got[i].to_bits())
                                .collect();
                            if let Some(&i) = bad.first() {
                                found.differing.push((
                                    known_unstable_by_name(dtype, bits, m, fusion),
                                    format!(
                                        "{bits} bits g{group_size} {dtype:?} n={n_out} k={k} m={m} {fusion:?}: run {run_index} differs \
                                         from the first in {} of {} values, e.g. row {} column {}: {} then {}",
                                        bad.len(),
                                        got.len(),
                                        i / width,
                                        i % width,
                                        first[i],
                                        got[i]
                                    ),
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    found
}

/// The same product gives the same bits, run after run, for the products that the host gives the kernel (one row with
/// any fusion, two without a norm and without the gated activation, three of them only where no other kernel takes the
/// product: 324 of the 648 of the matrix): the kernel has no atomics, no threadgroup memory and no race, so a
/// difference between two runs would be a read of memory that nobody wrote, or a compiler at fault (the validation
/// layer's instrumented build of the kernel is the compiler that runs under `MTL_SHADER_VALIDATION=1`: the first
/// versions of this kernel gave a few wrong values in a few percent of their products there, only for 2 or 3 rows
/// and for the gated activation, see the README). Every dtype, a number of columns that no tile divides and a wide
/// product with many threadgroups, `CANDLE_METAL_TEST_RUNS` runs of each (3 by default; the matrix under the layers
/// takes 100). The products that only a caller that names the kernel runs are in
/// `few_kernels_by_name_give_the_same_bits_run_after_run`.
#[test]
fn few_kernels_give_the_same_bits_run_after_run() {
    let runs = runs_per_product(3);
    let found = same_bits_run_after_run(
        &DETERMINISM_FORMATS,
        &DETERMINISM_SHAPES,
        &DETERMINISM_ROWS,
        Scope::Planner,
        false,
        runs,
    );
    found.print(", the products of the host");
    assert!(found.products > 300, "{} products", found.products);
    assert!(
        found.differing.is_empty(),
        "{} of {} products that the host gives the kernel give different bits from run to run, e.g. {:?}",
        found.differing.len(),
        found.products,
        found
            .differing
            .iter()
            .take(3)
            .map(|(_, what)| what)
            .collect::<Vec<_>>()
    );
}

/// The same for the products that the host never gives the kernel and that only a caller that names it runs (two or
/// three rows with a norm or the gated activation, three rows at a number of columns that the simdgroup-matrix kernel
/// takes: the other 324 products of the matrix). One kind of them is known to give a wrong value in a few runs of ten
/// thousand under the validation layers while other processes run big matmuls on the GPU (`known_unstable_by_name`:
/// three rows, a norm, the gated activation, `f32`, 3 bits, with and without a residual; the README has what was
/// measured): it is reported and does not fail the test; every other one must give the same bits in every run (a
/// kernel that were unrolled again would not: the mutant that unrolls every step fails this test and not the host's).
#[test]
fn few_kernels_by_name_give_the_same_bits_run_after_run() {
    let runs = runs_per_product(3);
    let found = same_bits_run_after_run(
        &DETERMINISM_FORMATS,
        &DETERMINISM_SHAPES,
        &DETERMINISM_ROWS,
        Scope::ByName,
        false,
        runs,
    );
    found.print(", the products that only a caller that names the kernel runs");
    assert!(found.products > 300, "{} products", found.products);
    let unexpected = found.unexpected();
    assert!(
        unexpected.is_empty(),
        "{} of {} products that only a caller that names the kernel runs give different bits from run to run (besides \
         the known one), e.g. {:?}",
        unexpected.len(),
        found.products,
        &unexpected[..unexpected.len().min(3)]
    );
}

/// The same with a pipeline compiled anew for every run (under the validation layer the instrumented build is part
/// of what is compiled), for the formats and rows where the layer used to show what it does wrong (the known
/// by-name product may differ). Slow (the library of a format is compiled for every run: minutes under the layers).
#[test]
#[ignore = "compiles the kernel for every run: cargo test --release -- --ignored few_kernels_give_the_same_bits_when_compiled_anew"]
fn few_kernels_give_the_same_bits_when_compiled_anew() {
    let runs = runs_per_product(3);
    let found = same_bits_run_after_run(
        &[(3, 64), (6, 32)],
        &[(1536, 1024)],
        &[1, 3],
        Scope::All,
        true,
        runs,
    );
    found.print(", compiled anew");
    let unexpected = found.unexpected();
    assert!(
        unexpected.is_empty(),
        "{} of {} products give different bits from run to run (besides the known one), e.g. {:?}",
        unexpected.len(),
        found.products,
        &unexpected[..unexpected.len().min(3)]
    );
}

/// Dispatching the kernel allocates nothing once its pipeline exists, for every combination of the four function
/// constants of the kernel (`few_constants` has a table entry for each: 28 of the 32 are valid, the gated
/// activation takes no bias) and 1 to 3 rows (the host's choice for them is covered by
/// `dispatching_the_products_allocates_nothing`; this names the kernel, which the host does not choose for a norm
/// or a gated activation with 2 or 3 rows). (Not in a debug build, where the Objective-C
/// bindings allocate for every message they send: `cargo test --release -- --ignored dispatching_`.)
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the Objective-C bindings allocate in debug builds: run with --release"
)]
fn dispatching_the_few_kernels_allocates_nothing() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xF8);
    let mut all = Vec::new();
    for norm in [false, true] {
        for act in [
            AffineAct::None,
            AffineAct::GatedSilu,
            AffineAct::GeluErf,
            AffineAct::Silu,
        ] {
            for bias in [false, true] {
                for residual in [false, true] {
                    if act == AffineAct::GatedSilu && bias {
                        continue;
                    }
                    all.push(AffineFusion {
                        norm,
                        bias,
                        act,
                        residual,
                    });
                }
            }
        }
    }
    assert_eq!(all.len(), 28);
    for (bits, group_size, dtype) in [(4usize, 64usize, DType::F16), (3, 32, DType::F32)] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n_out, k) = (96usize, 256usize);
        let plain = HostQ::random(&mut rng, spec, n_out, k);
        let gated = HostQ::random(&mut rng, spec, 2 * n_out, k);
        for m in 1..=3usize {
            for fusion in &all {
                let q = if fusion.act == AffineAct::GatedSilu {
                    &gated
                } else {
                    &plain
                };
                let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                let (w, s, b) = q.buffers(&device);
                let xb = from_f64(dtype, &device, &p.x);
                let nwb = from_f64(dtype, &device, &p.norm_weight);
                let biasb = from_f64(dtype, &device, &p.bias);
                let resb = from_f64(dtype, &device, &p.residual);
                let outb = zero_buffer(&device, m * n_out * dtype_size(dtype));
                let args = AffineFusionArgs {
                    norm_weight: fusion.norm.then(|| bo(&nwb)),
                    norm_eps: p.eps,
                    bias: fusion.bias.then(|| bo(&biasb)),
                    residual: fusion.residual.then(|| bo(&resb)),
                };
                let per_call = allocations_per_call(&device, 100, 8, |encoder| {
                    dispatch_matmul(
                        &device,
                        &encoder,
                        &kernels,
                        spec,
                        few(m),
                        (m, q.n, k),
                        bo(&xb),
                        (bo(&w), bo(&s), bo(&b)),
                        None,
                        Some((fusion, &args)),
                        bo(&outb),
                        None,
                    )
                });
                assert_eq!(per_call, 0.0, "{bits} bits m={m} {fusion:?}");
            }
        }
    }
}

//! The CPU kernels give the same bits whatever the number of threads of the pool.
//!
//! The kernels that run on several threads (the quantized products, the row kernels of the norm, the
//! gated activation and the rotary embedding, the attention) split their work along rows and
//! columns, and none of them may let the split change what a result is made of: a program that
//! computes on the CPU must get the same numbers on a laptop and on a server with another number of
//! cores (and the same numbers whether the work was big enough to be split or not, and whether it
//! ran on the barrier pool or, for the products of many milliseconds, on every core of rayon). The
//! size of the barrier pool is fixed when it is first used (`CANDLE_NUM_THREADS`), so a test cannot
//! change it in its own process: the parent test runs a child (itself, with `CANDLE_CPU_DIGEST_CHILD`
//! set) for several thread counts and compares the digests of the results that the children print.
//! The children also print how many threads the pool really has, so that a count that was ignored is
//! a failure and not an agreement of identical runs. One more child sets neither variable: its pool
//! is the default one (the performance cores) and its big products take the wide path where the
//! machine has more cores than that.
//!
//! (The test of the same name in `affine_tests.rs` used to vary the size of a rayon pool, which the
//! products no longer run on, so it could not fail.)

use candle::{DType, Device, Result, Tensor};
use candle_nn::affine::AffineQTensor;
use std::collections::BTreeMap;
use std::process::Command;

const CHILD: &str = "CANDLE_CPU_DIGEST_CHILD";

/// A deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `[-scale, scale)`.
    fn noise(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }

    fn tensor(&mut self, dims: &[usize], dtype: DType, scale: f32) -> Result<Tensor> {
        let n: usize = dims.iter().product();
        let v: Vec<f32> = (0..n).map(|_| self.noise(scale)).collect();
        Tensor::from_vec(v, dims, &Device::Cpu)?.to_dtype(dtype)
    }
}

/// FNV-1a over the bits of the values, as `f32`.
fn digest(t: &Tensor) -> Result<u64> {
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Ok(h)
}

/// The digests of the quantized products, the selection of rows and the lookup, with sizes below
/// and above what a kernel splits among threads (and above what goes to every core).
fn affine_digests(rng: &mut Rng, out: &mut Vec<(String, u64)>) -> Result<()> {
    for (bits, group) in [(4usize, 64usize), (3, 32), (8, 128), (6, 64)] {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let (n, k) = (1536usize, 1024usize);
            let w = rng.tensor(&[n, k], dtype, 0.5)?;
            let q = AffineQTensor::quantize(&w, bits, group)?;
            // 256 rows of 1536 columns with 1024 inputs are about 16 ms of work for one thread
            for m in [1usize, 5, 33, 128, 256] {
                let x = rng.tensor(&[m, k], dtype, 1.0)?;
                out.push((
                    format!("matmul_t {bits}b g{group} {dtype:?} m={m}"),
                    digest(&q.matmul_t(&x)?)?,
                ));
            }
            let x = rng.tensor(&[8, k], dtype, 1.0)?;
            let selected: Vec<u32> = (0..n as u32).step_by(13).collect();
            let ids = Tensor::from_vec(selected.clone(), selected.len(), &Device::Cpu)?;
            out.push((
                format!("matmul_t_rows {bits}b g{group} {dtype:?}"),
                digest(&q.matmul_t_rows(&x, &ids)?)?,
            ));
            out.push((
                format!("gather_dequantize {bits}b g{group} {dtype:?}"),
                digest(&q.gather_dequantize(&ids)?)?,
            ));
        }
    }
    Ok(())
}

/// The row kernels (a few rows: one thread, many: all of them) and the attention.
fn row_kernel_digests(rng: &mut Rng, out: &mut Vec<(String, u64)>) -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        for rows in [1usize, 3, 64, 600] {
            let x = rng.tensor(&[rows, 1024], dtype, 3.0)?;
            let alpha = rng.tensor(&[1024], dtype, 1.0)?;
            out.push((
                format!("rms_norm {dtype:?} rows={rows}"),
                digest(&candle_nn::ops::rms_norm(&x, &alpha, 1e-6)?)?,
            ));
            let up = rng.tensor(&[rows, 1024], dtype, 3.0)?;
            out.push((
                format!("silu_mul {dtype:?} rows={rows}"),
                digest(&candle_nn::ops::silu_mul(&x, &up)?)?,
            ));
            // [batch, heads, tokens, head_dim] with a position per batch row
            let (heads, head_dim, max_pos) = (8usize, 64usize, 512usize);
            let xs = rng.tensor(&[rows, heads, 1, head_dim], dtype, 2.0)?;
            let cos = rng.tensor(&[max_pos, head_dim / 2], dtype, 1.0)?;
            let sin = rng.tensor(&[max_pos, head_dim / 2], dtype, 1.0)?;
            let pos: Vec<u32> = (0..rows as u32).map(|i| (i * 7) % max_pos as u32).collect();
            let pos = Tensor::from_vec(pos, rows, &Device::Cpu)?;
            out.push((
                format!("rope_rows {dtype:?} rows={rows}"),
                digest(&candle_nn::rotary_emb::rope_rows(&xs, &pos, &cos, &sin)?)?,
            ));
        }
    }
    // The attention: one query and several, short and long caches, equal and grouped heads.
    for dtype in [DType::F16, DType::F32] {
        for (heads, kv_heads, q_len, kv_len) in [
            (8usize, 8usize, 1usize, 64usize),
            (16, 8, 1, 300),
            (8, 8, 12, 300),
            (16, 8, 8, 1500),
            // many queries: the tiled kernel
            (16, 8, 96, 200),
            (6, 2, 70, 70),
        ] {
            let d = 128;
            let q = rng.tensor(&[2, heads, q_len, d], dtype, 1.0)?;
            let k = rng.tensor(&[2, kv_heads, kv_len, d], dtype, 1.0)?;
            let v = rng.tensor(&[2, kv_heads, kv_len, d], dtype, 1.0)?;
            let name = format!("sdpa {dtype:?} heads={heads}/{kv_heads} q={q_len} kv={kv_len}");
            // (a combination that the kernel refuses is refused for every thread count)
            let scale = (d as f32).sqrt().recip();
            let result =
                candle_nn::ops::sdpa(&q, &k, &v, None, false, scale, 1.0).and_then(|y| digest(&y));
            out.push((name, result.unwrap_or(0)));
        }
    }
    Ok(())
}

fn digests() -> Result<Vec<(String, u64)>> {
    let mut rng = Rng(0x7EA7);
    let mut out = Vec::new();
    affine_digests(&mut rng, &mut out)?;
    row_kernel_digests(&mut rng, &mut out)?;
    Ok(out)
}

/// The child: prints the digests and the number of threads of the pool.
#[test]
fn print_the_digests_of_the_cpu_kernels() -> Result<()> {
    if std::env::var_os(CHILD).is_none() {
        return Ok(());
    }
    println!("POOL {}", candle::utils::barrier_pool().n_workers() + 1);
    for (name, d) in digests()? {
        println!("DIGEST {d:016x} {name}");
    }
    Ok(())
}

/// Runs the child with `threads` threads (`None`: the default, neither variable set) and returns
/// the number of threads of its pool and its digests.
fn run_child(threads: Option<usize>) -> (usize, BTreeMap<String, String>) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "print_the_digests_of_the_cpu_kernels",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1");
    match threads {
        Some(t) => {
            cmd.env("CANDLE_NUM_THREADS", t.to_string())
                .env("RAYON_NUM_THREADS", t.to_string());
        }
        None => {
            cmd.env_remove("CANDLE_NUM_THREADS")
                .env_remove("RAYON_NUM_THREADS");
        }
    }
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{threads:?} threads: the child failed:\n{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut pool = 0;
    let mut digests = BTreeMap::new();
    for line in text.lines() {
        // (the harness starts the line of the test with its name, so the pool is found anywhere)
        if let Some((_, n)) = line.split_once("POOL ") {
            pool = n.trim().parse().unwrap();
        } else if let Some(rest) = line.strip_prefix("DIGEST ") {
            let (d, name) = rest.split_once(' ').unwrap();
            digests.insert(name.to_string(), d.to_string());
        }
    }
    (pool, digests)
}

#[test]
fn the_cpu_kernels_give_the_same_bits_whatever_the_number_of_threads() {
    let counts = [Some(1usize), Some(2), Some(3), Some(7), Some(18), None];
    let runs: Vec<_> = counts.iter().map(|&t| (t, run_child(t))).collect();
    let (first_threads, (first_pool, first)) = &runs[0];
    assert!(!first.is_empty());
    for (threads, (pool, digests)) in &runs {
        // the setting was honoured: this is a test of different splits, not of the same one
        if let Some(t) = threads {
            assert_eq!(
                pool, t,
                "the pool of the child has {pool} threads, asked for {t}"
            );
        }
        assert_eq!(digests.len(), first.len());
        for (name, d) in digests {
            assert_eq!(
                Some(d),
                first.get(name),
                "{name}: {threads:?} threads against {first_threads:?} (pools of {pool} and {first_pool} threads)"
            );
        }
    }
    eprintln!(
        "{} results, identical for {:?} threads (pool sizes {:?})",
        first.len(),
        counts,
        runs.iter().map(|(_, (p, _))| *p).collect::<Vec<_>>()
    );
}

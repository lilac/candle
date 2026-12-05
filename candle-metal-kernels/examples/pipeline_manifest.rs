//! Tool for the manifests of compute pipelines (see `candle_metal_kernels::pipeline_spec`).
//!
//! A program records the pipelines it creates in a file with
//! `CANDLE_METAL_RECORD_PIPELINES=pipelines.txt`; the files of several runs make one manifest
//! (`merge`), and `check` creates all the pipelines of a manifest on a GPU, which tells whether
//! it is still current (a kernel that was renamed or removed is reported) and how long a cold
//! start of that program spends in the Metal compiler.
//!
//! ```text
//! cargo run --release --example pipeline_manifest -- merge run1.txt run2.txt > manifest.txt
//! cargo run --release --example pipeline_manifest -- check manifest.txt --threads 8
//! ```

use anyhow::{bail, Context, Result};
use candle_metal_kernels::metal::Device;
use candle_metal_kernels::source::Source;
use candle_metal_kernels::{merge_manifests, nax_supported, parse_manifest, Kernels};
use clap::{Parser, Subcommand};
use std::collections::HashSet;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prints one manifest with every pipeline of the given ones once.
    Merge { files: Vec<PathBuf> },
    /// Creates every pipeline of a manifest and fails if one cannot be created.
    Check {
        file: PathBuf,
        /// Threads that create pipelines at the same time.
        #[arg(long, default_value_t = 1)]
        threads: usize,
    },
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Merge { files } => {
            let texts = files
                .iter()
                .map(|f| std::fs::read_to_string(f).with_context(|| f.display().to_string()))
                .collect::<Result<Vec<_>>>()?;
            print!("{}", merge_manifests(texts.iter().map(String::as_str)));
        }
        Command::Check { file, threads } => {
            let text =
                std::fs::read_to_string(&file).with_context(|| file.display().to_string())?;
            let (specs, rejected) = parse_manifest(&text);
            for line in &rejected {
                eprintln!("cannot read: {line}");
            }
            let device = Device::system_default().context("no Metal device")?;
            let kernels = Kernels::new();
            let report = kernels.prewarm(&device, &specs, threads);
            let stats = kernels.stats();
            println!(
                "{} pipelines, {} created, {} failed, {} skipped (for neural accelerators that \
                 this GPU or system does not have), {} lines unreadable; {:.0} ms wall with \
                 {threads} threads ({} libraries from source in {:.0} ms, {} from precompiled \
                 data in {:.1} ms, pipelines {:.0} ms in total)",
                report.requested,
                report.created,
                report.failed,
                report.skipped,
                rejected.len(),
                report.elapsed.as_secs_f64() * 1e3,
                stats.source_libraries,
                stats.source_library_time.as_secs_f64() * 1e3,
                stats.aot_libraries,
                stats.aot_library_time.as_secs_f64() * 1e3,
                stats.pipeline_time.as_secs_f64() * 1e3,
            );
            if report.failed > 0 {
                // which lines, and why: a kernel that was renamed or removed, a line that gives no
                // value to a function constant that its function needs (a manifest that was
                // recorded for another version of the kernels, or written by hand: record it again)
                let made: HashSet<_> = kernels.used_pipelines().into_iter().collect();
                for spec in &specs {
                    let accelerators =
                        matches!(spec.source, Source::AffineQuantizedNax | Source::GemmNax);
                    if made.contains(spec) || (accelerators && !nax_supported(&device)) {
                        continue;
                    }
                    let reason = match kernels.check_pipeline_spec(&device, spec) {
                        Err(e) => e.to_string(),
                        Ok(()) => "the pipeline could not be created".to_string(),
                    };
                    eprintln!("failed: {spec}: {reason}");
                }
            }
            if report.failed > 0 || !rejected.is_empty() {
                bail!("the manifest is not current");
            }
        }
    }
    Ok(())
}

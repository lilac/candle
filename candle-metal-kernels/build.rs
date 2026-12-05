//! Ahead-of-time compilation of the Metal kernel libraries (`CANDLE_METAL_AOT`, or the cargo
//! feature `aot`).
//!
//! Unless it is asked to, this script does nothing but write an empty table, and every kernel
//! library is compiled from source when it is first used, as it always was. Asked to, it compiles
//! the `.metal` sources in `src/metal_src` with Apple's offline compiler (`xcrun metal`, part of
//! Xcode or its Metal toolchain component) into `.metallib` files, one per source and one per
//! specialization of `affine_quantized.metal`, and embeds them in the crate. At run time a library
//! is then created from the embedded data (about 1 ms) instead of being compiled (30 ms to 3 s
//! each); see `src/aot.rs` and the crate documentation.
//!
//! It is asked by the environment of the build, so that a workspace can have the libraries without
//! naming a cargo feature that the upstream crates do not have (a manifest that names one does not
//! resolve against them): `CANDLE_METAL_AOT=on` (or `1`, `true`, `yes`) in the environment, in the
//! `[env]` table of a `.cargo/config.toml` for instance, and builds of crates that do not know the
//! variable ignore it. The cargo feature `aot` (`metal-aot` of `candle-core` and `candle-nn`) is an
//! alias of `on` for the users who want it in their manifest.
//!
//! Nothing here is required for the crate to work: when the compiler is not there the build
//! prints a warning and the libraries are compiled at run time. Environment variables:
//!
//! * `CANDLE_METAL_AOT`: `on` (also `1`, `true`, `yes`) compiles the libraries when the compiler is
//!   available, whatever the features are; `require` turns a missing compiler or a failed
//!   compilation into a build error (use it for release builds); `off` (also `0`, `false`, `no`)
//!   skips the compilation even with the feature. Not set: nothing is compiled, unless the feature
//!   `aot` is on, which makes it `on`. A value that is none of these is reported (a warning) and
//!   counts as not set.
//! * `CANDLE_METAL_AOT_SOURCES`: comma separated list of the sources to compile, by file name
//!   without extension (`unary,reduce,...`); all of them by default. A source that is left out
//!   is compiled at run time when it is needed, and makes the binary smaller.
//! * `CANDLE_METAL_AOT_AFFINE`: the specializations of `affine_quantized.metal` to compile, as a
//!   comma separated list of `bits:group_size[:dtype[:scale_dtype]]` where each field can be `*`
//!   (any of `1,2,3,4,5,6,8`, `32,64,128` and `f16,bf16,f32`), the scale type is the
//!   activation type when it is left out, `none` compiles no specialization and `all` is
//!   `*:*:*:*`. The default is `4:*:*,8:*:*` (4 and 8 bits, every group size and type, 18
//!   specializations of 0.2 MB each). A specialization that is not compiled here is compiled at
//!   run time when it is used.
//! * `CANDLE_METAL_AOT_STD`: the Metal language version (default `metal3.1`, the oldest that has
//!   `bfloat`; it makes the libraries load on macOS 14 and iOS 17 and later).
//!
//! # The second table: Metal 4
//!
//! A source that needs a newer Metal than that (the kernels for the neural accelerators of the
//! newest GPUs, `*_nax.metal`: Metal 4, macOS 26) cannot be in that table: it does not compile with
//! those options, and a library for macOS 26 does not load on macOS 14. It has a table of its own,
//! compiled with `-std=metal4.0 -mmacosx-version-min=26.2` (see `src/aot_spec.rs` for why not
//! 26.0), which the library looks into only where the accelerators can be used. It is built for
//! macOS only (the accelerators are not used on other systems), when the Metal compiler of the build
//! machine can compile it (Xcode 26 or later: a smaller compiler gives a warning, and the sources are
//! compiled when they are first used as before; with `CANDLE_METAL_AOT=require` it is an error, see
//! `CANDLE_METAL_AOT_NAX`):
//!
//! * `CANDLE_METAL_AOT_NAX`: `off` (also `0`, `false`, `no`) leaves the table out, silently, also with
//!   `CANDLE_METAL_AOT=require` (a product build whose machine has an older Xcode).
//! * `CANDLE_METAL_AOT_AFFINE_NAX`: the specializations of `affine_quantized_nax.metal`, as
//!   `CANDLE_METAL_AOT_AFFINE`, which is the default; whatever the list says, only what the kernels
//!   serve is compiled (2 to 6 and 8 bits, `f16` activations, `f32` ones for the TF32 opt in; not
//!   `bf16`, which the host never sends to them). `gemm_nax.metal` is compiled for `half` and `bfloat`.
//! * `CANDLE_METAL_AOT_SOURCES` selects the sources of this table as of the other one: name
//!   `affine_quantized_nax` and `gemm_nax`.
//!
//! The libraries are compiled with the default floating point options of the Metal compiler
//! (fast math), which are also the default of the run time compiler, see
//! `CANDLE_METAL_ENABLE_FAST_MATH` in `src/kernel.rs`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::{env, fs};

#[path = "src/aot_spec.rs"]
mod aot_spec;
use aot_spec::{
    aot_policy, aot_request, gemm_nax_defines, nax_serves, needs_metal4, parse_affine_list_for,
    AotPolicy, AotRequest, DEFAULT_AFFINE, METAL4_MACOS_MIN, METAL4_STD,
};

const DEFAULT_STD: &str = "metal3.1";
const MACOS_MIN: &str = "14.0";
const IOS_MIN: &str = "17.0";

/// One library to compile: a source and the definitions that specialize it.
struct Job {
    /// Source file name without extension (the key of the library).
    stem: String,
    /// The specialization, empty for the sources that have none.
    defines: String,
    /// Name of the output files.
    name: String,
    /// Compiled with Metal 4 for macOS 26.2, into the second table (see the module documentation).
    metal4: bool,
}

/// What was compiled: `(source, defines, path of the metallib)`.
type Compiled = Vec<(String, String, PathBuf)>;

/// The two tables of precompiled libraries.
#[derive(Default)]
struct Libraries {
    /// For Metal 3.1 and macOS 14: every system the crate runs on can load them.
    default: Compiled,
    /// For Metal 4 and macOS 26.2: used where the neural accelerators are.
    metal4: Compiled,
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/aot_spec.rs");
    println!("cargo:rerun-if-changed=src/source.rs");
    println!("cargo:rerun-if-changed=src/metal_src");
    for var in [
        "CANDLE_METAL_AOT",
        "CANDLE_METAL_AOT_SOURCES",
        "CANDLE_METAL_AOT_AFFINE",
        "CANDLE_METAL_AOT_AFFINE_NAX",
        "CANDLE_METAL_AOT_NAX",
        "CANDLE_METAL_AOT_STD",
        "DEVELOPER_DIR",
        "SDKROOT",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let libraries = build(&out_dir);
    let mut table = String::from("// Generated by build.rs\n");
    let _ = writeln!(
        table,
        "/// Identifies the kernels of this build: their sources and how they were compiled.\n\
         pub(crate) const KERNELS_ID: &str = {:?};",
        kernels_id(&libraries)
    );
    for (name, doc, compiled) in [
        (
            "LIBRARIES",
            "Compiled for Metal 3.1 and macOS 14 (loads wherever the crate runs).",
            &libraries.default,
        ),
        (
            "LIBRARIES_METAL4",
            "Compiled for Metal 4 and macOS 26.2 (the sources of the neural accelerators).",
            &libraries.metal4,
        ),
    ] {
        let _ = writeln!(
            table,
            "/// {doc}\npub(crate) static {name}: &[(&str, &str, &[u8])] = &["
        );
        for (stem, defines, path) in compiled {
            let _ = writeln!(
                table,
                "    ({stem:?}, {defines:?}, include_bytes!({:?})),",
                path.display().to_string()
            );
        }
        table.push_str("];\n");
    }
    fs::write(out_dir.join("aot_libraries.rs"), table).expect("write the table of libraries");
}

/// Whether the second table is wanted at all (`CANDLE_METAL_AOT_NAX`).
fn metal4_wanted() -> bool {
    !matches!(
        env::var("CANDLE_METAL_AOT_NAX")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "off" | "0" | "false" | "no"
    )
}

/// What the environment (`CANDLE_METAL_AOT`) and the cargo feature `aot` ask for, see
/// [`aot_spec::aot_request`].
fn mode() -> AotRequest {
    let feature = env::var_os("CARGO_FEATURE_AOT").is_some();
    let value = env::var("CANDLE_METAL_AOT").unwrap_or_default();
    let (request, known) = aot_request(feature, &value);
    if !known {
        println!(
            "cargo:warning=candle-metal-kernels: CANDLE_METAL_AOT={value:?} is not one of `on`, \
             `require` and `off`; it is taken as not set, so the libraries are {}",
            if request == AotRequest::Off {
                "not compiled ahead of time"
            } else {
                "compiled ahead of time (the feature `aot` is on)"
            }
        );
    }
    request
}

/// Compiles what there is to compile, returns the two tables.
fn build(out_dir: &Path) -> Libraries {
    let mode = mode();
    if mode == AotRequest::Off {
        return Libraries::default();
    }
    let skip = |reason: String| -> Libraries {
        if mode == AotRequest::Require {
            panic!("candle-metal-kernels: CANDLE_METAL_AOT=require, but {reason}");
        }
        println!(
            "cargo:warning=candle-metal-kernels: the Metal libraries are to be compiled ahead of \
             time (CANDLE_METAL_AOT or the feature `aot`), but {reason}; the Metal kernels are \
             compiled when they are first used"
        );
        Libraries::default()
    };
    let cfg = |name: &str| env::var(format!("CARGO_CFG_TARGET_{name}")).unwrap_or_default();
    let (sdk, min_flag) = match (cfg("OS").as_str(), cfg("ABI").as_str()) {
        ("macos", _) => ("macosx", format!("-mmacosx-version-min={MACOS_MIN}")),
        ("ios", "sim") => (
            "iphonesimulator",
            format!("-mios-simulator-version-min={IOS_MIN}"),
        ),
        ("ios", _) => ("iphoneos", format!("-mios-version-min={IOS_MIN}")),
        (os, _) => return skip(format!("the target OS `{os}` is not supported")),
    };
    // `xcrun` finds the compiler of the selected Xcode (or of DEVELOPER_DIR) and fails when the
    // Metal toolchain is not installed.
    for tool in ["metal", "metallib"] {
        let found = Command::new("xcrun")
            .args(["--sdk", sdk, "-f", tool])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !found {
            return skip(format!(
                "`xcrun --sdk {sdk} -f {tool}` does not find the tool (it comes with Xcode, whose \
                 recent versions install the Metal toolchain as a component of its own: \
                 `xcodebuild -downloadComponent MetalToolchain`; select Xcode with `xcode-select \
                 -s` or DEVELOPER_DIR, and `cargo clean -p candle-metal-kernels` when it was \
                 installed or selected after this crate was built: cargo does not notice)"
            ));
        }
    }
    let std = env::var("CANDLE_METAL_AOT_STD").unwrap_or_else(|_| DEFAULT_STD.to_string());
    let mut jobs = match jobs() {
        Ok(jobs) => jobs,
        Err(e) => panic!("candle-metal-kernels: {e}"),
    };
    let work_dir = out_dir.join("aot");
    fs::create_dir_all(&work_dir).expect("create the work directory");
    let src_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"))
        .join("src/metal_src");
    // The second table: for macOS only (the accelerators are not used on the other systems), and only
    // when this compiler can compile Metal 4 for macOS 26.2.
    if jobs.iter().any(|job| job.metal4) {
        let unsupported = if sdk != "macosx" {
            // (nothing to warn about: the host never uses those sources on this target)
            Some(None)
        } else {
            probe_metal4(&work_dir).err().map(Some)
        };
        if let Some(reason) = unsupported {
            jobs.retain(|job| !job.metal4);
            if let Some(reason) = reason {
                if mode == AotRequest::Require {
                    panic!(
                        "candle-metal-kernels: CANDLE_METAL_AOT=require, but {reason}; set \
                         CANDLE_METAL_AOT_NAX=off to build without the libraries for the neural \
                         accelerators (they are then compiled when they are first used)"
                    );
                }
                println!(
                    "cargo:warning=candle-metal-kernels: the libraries for the neural accelerators \
                     (`*_nax`, Metal 4) are not compiled ahead of time: {reason}; they are compiled \
                     when they are first used (set CANDLE_METAL_AOT_NAX=off to silence this)"
                );
            }
        }
    }

    let queue = Mutex::new(jobs.iter());
    let done = Mutex::new(Vec::new());
    let failures = Mutex::new(Vec::new());
    let workers = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(4)
        .clamp(1, jobs.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let job = queue.lock().expect("queue").next();
                let Some(job) = job else { break };
                let (job_std, job_min) = if job.metal4 {
                    (
                        METAL4_STD,
                        format!("-mmacosx-version-min={METAL4_MACOS_MIN}"),
                    )
                } else {
                    (std.as_str(), min_flag.clone())
                };
                match compile(job, &src_dir, &work_dir, sdk, &job_min, job_std) {
                    Ok(path) => done.lock().expect("results").push((
                        job.stem.clone(),
                        job.defines.clone(),
                        path,
                    )),
                    Err(e) => failures.lock().expect("failures").push(e),
                }
            });
        }
    });
    let failures = failures.into_inner().expect("failures");
    if !failures.is_empty() {
        if mode == AotRequest::Require {
            panic!(
                "candle-metal-kernels: CANDLE_METAL_AOT=require, but {} libraries failed to \
                 compile:\n{}",
                failures.len(),
                failures.join("\n")
            );
        }
        // One warning with the cause (the start of the first failure: when the compiler is not
        // usable they are all the same, and its message says what to do), not one per library
        // with the cause cut off.
        let mut first = failures[0]
            .trim()
            .lines()
            .take(3)
            .collect::<Vec<_>>()
            .join(" | ");
        if first.len() > 500 {
            first.truncate(500);
            first.push_str("...");
        }
        println!(
            "cargo:warning=candle-metal-kernels: {} of {} libraries could not be compiled ahead of \
             time (they are compiled when first used). The first error: {first}. If the Metal \
             compiler is not installed or not selected: install Xcode's Metal toolchain \
             (`xcodebuild -downloadComponent MetalToolchain`) and select Xcode (`xcode-select -s` \
             or DEVELOPER_DIR), then `cargo clean -p candle-metal-kernels` (cargo does not notice \
             that a toolchain was installed)",
            failures.len(),
            jobs.len()
        );
    }
    let mut done = done.into_inner().expect("results");
    done.sort();
    let (metal4, default) = done
        .into_iter()
        .partition(|(stem, _, _)| needs_metal4(stem));
    Libraries { default, metal4 }
}

/// Whether this compiler compiles Metal 4 for macOS 26.2 with the header of the tensor operations
/// that the sources of the neural accelerators include (Xcode 26 or later with its Metal
/// toolchain): a source that does not compile after that is a mistake of the source, which the
/// build reports like any other failure. The error is the reason, in one line.
fn probe_metal4(work_dir: &Path) -> Result<(), String> {
    let source = work_dir.join("probe_metal4.metal");
    fs::write(
        &source,
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
         #include <metal_stdlib>\n\
         using namespace metal;\n\
         kernel void probe(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0.0f; }\n",
    )
    .map_err(|e| format!("{}: {e}", source.display()))?;
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "metal", "-c"])
        .arg(format!("-std={METAL4_STD}"))
        .arg(format!("-mmacosx-version-min={METAL4_MACOS_MIN}"))
        .arg("-o")
        .arg(work_dir.join("probe_metal4.air"))
        .arg(&source)
        .output()
        .map_err(|e| format!("cannot run xcrun: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    let first = String::from_utf8_lossy(&output.stderr)
        .lines()
        .find(|line| line.contains("error"))
        .unwrap_or("no message")
        .trim()
        .to_string();
    Err(format!(
        "this Metal compiler cannot compile for `-std={METAL4_STD} -mmacosx-version-min={METAL4_MACOS_MIN}` \
         (it comes with Xcode 26 and later): {first}"
    ))
}

/// The sources of the crate: the files that `src/source.rs` includes (`metal_src` also holds a
/// file that is not a library of its own).
fn source_stems() -> Result<BTreeSet<String>, String> {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let source_rs = fs::read_to_string(manifest_dir.join("src/source.rs"))
        .map_err(|e| format!("src/source.rs: {e}"))?;
    let mut stems = BTreeSet::new();
    for part in source_rs.split("metal_src/").skip(1) {
        if let Some((stem, _)) = part.split_once(".metal\"") {
            stems.insert(stem.to_string());
        }
    }
    if stems.is_empty() {
        return Err("no `metal_src/*.metal` in src/source.rs".to_string());
    }
    Ok(stems)
}

/// A 64 bit FNV-1a hash (in hexadecimal) of what makes the kernels of this build what they are:
/// the version of the crate, the text of every source and the libraries that were compiled ahead
/// of time, with the options. Files that cache what is derived from the kernels (see
/// `pipeline_cache.rs`) are named after it.
fn kernels_id(libraries: &Libraries) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for b in bytes.iter().chain(&[0xff]) {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(env!("CARGO_PKG_VERSION").as_bytes());
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    for stem in source_stems().unwrap_or_default() {
        feed(stem.as_bytes());
        let path = manifest_dir.join(format!("src/metal_src/{stem}.metal"));
        feed(&fs::read(path).unwrap_or_default());
    }
    if libraries.default.is_empty() && libraries.metal4.is_empty() {
        feed(b"source");
    } else {
        feed(
            env::var("CANDLE_METAL_AOT_STD")
                .unwrap_or_else(|_| DEFAULT_STD.to_string())
                .as_bytes(),
        );
        for (stem, defines, _) in &libraries.default {
            feed(stem.as_bytes());
            feed(defines.as_bytes());
        }
        if !libraries.metal4.is_empty() {
            feed(b"metal4");
            feed(METAL4_STD.as_bytes());
            feed(METAL4_MACOS_MIN.as_bytes());
            for (stem, defines, _) in &libraries.metal4 {
                feed(stem.as_bytes());
                feed(defines.as_bytes());
            }
        }
    }
    format!("{hash:016x}")
}

/// The specializations of `affine_quantized_nax.metal` to compile: `CANDLE_METAL_AOT_AFFINE_NAX`, or
/// the list of the other affine kernels, without what the kernels do not serve (see `nax_serves`).
fn nax_affine_specs() -> Result<Vec<(usize, usize, &'static str, &'static str)>, String> {
    let (var, list) = match env::var("CANDLE_METAL_AOT_AFFINE_NAX") {
        Ok(list) => ("CANDLE_METAL_AOT_AFFINE_NAX", list),
        Err(_) => (
            "CANDLE_METAL_AOT_AFFINE",
            env::var("CANDLE_METAL_AOT_AFFINE").unwrap_or_else(|_| DEFAULT_AFFINE.to_string()),
        ),
    };
    let mut specs = parse_affine_list_for(var, &list)?;
    specs.retain(|&(bits, _, t, _)| nax_serves(bits, t));
    Ok(specs)
}

/// The libraries to compile: every source (or those of `CANDLE_METAL_AOT_SOURCES`) that is to be
/// compiled ahead of time, and the specializations of the affine kernels. The ones of the sources
/// for the neural accelerators are marked `metal4`.
fn jobs() -> Result<Vec<Job>, String> {
    let mut stems = source_stems()?;
    if let Ok(list) = env::var("CANDLE_METAL_AOT_SOURCES") {
        let wanted: BTreeSet<String> = list
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if let Some(unknown) = wanted.difference(&stems).next() {
            return Err(format!(
                "CANDLE_METAL_AOT_SOURCES names `{unknown}`, which is not a source in \
                 src/source.rs (the sources are {stems:?})"
            ));
        }
        if !metal4_wanted() {
            for stem in wanted.iter().filter(|stem| needs_metal4(stem)) {
                println!(
                    "cargo:warning=candle-metal-kernels: CANDLE_METAL_AOT_SOURCES names `{stem}`, \
                     but CANDLE_METAL_AOT_NAX=off: it is compiled when it is first used"
                );
            }
        }
        stems = wanted;
    }
    let metal4 = metal4_wanted();
    stems.retain(|stem| match aot_policy(stem) {
        AotPolicy::Default => true,
        // (the second table)
        AotPolicy::RuntimeOnly => metal4,
    });
    let mut jobs = Vec::new();
    for stem in stems {
        let metal4 = needs_metal4(&stem);
        if stem == "affine_quantized" {
            let list =
                env::var("CANDLE_METAL_AOT_AFFINE").unwrap_or_else(|_| DEFAULT_AFFINE.to_string());
            for (bits, group, t, s) in parse_affine_list_for("CANDLE_METAL_AOT_AFFINE", &list)? {
                jobs.push(Job {
                    name: format!("{stem}_b{bits}_g{group}_{t}_{s}"),
                    defines: aot_spec::affine_defines(bits, group, t, s),
                    stem: stem.clone(),
                    metal4,
                });
            }
        } else if stem == "affine_quantized_nax" {
            for (bits, group, t, s) in nax_affine_specs()? {
                jobs.push(Job {
                    name: format!("{stem}_b{bits}_g{group}_{t}_{s}"),
                    defines: aot_spec::affine_defines(bits, group, t, s),
                    stem: stem.clone(),
                    metal4,
                });
            }
        } else if stem == "gemm_nax" {
            for t in ["half", "bfloat"] {
                jobs.push(Job {
                    name: format!("{stem}_{t}"),
                    defines: gemm_nax_defines(t),
                    stem: stem.clone(),
                    metal4,
                });
            }
        } else if metal4 {
            // A source for the accelerators that this script does not know how to specialize: it
            // would be compiled without definitions and never found again (the host asks with
            // them), so it is left to the run time compiler, with a warning.
            println!(
                "cargo:warning=candle-metal-kernels: `{stem}` needs Metal 4 but the build script has no \
                 specialization for it; it is compiled when it is first used"
            );
        } else {
            jobs.push(Job {
                name: stem.clone(),
                defines: String::new(),
                stem,
                metal4,
            });
        }
    }
    Ok(jobs)
}

/// Compiles one library to `<work_dir>/<name>.metallib`.
fn compile(
    job: &Job,
    src_dir: &Path,
    work_dir: &Path,
    sdk: &str,
    min_flag: &str,
    std: &str,
) -> Result<PathBuf, String> {
    let source = src_dir.join(format!("{}.metal", job.stem));
    // A specialized library is compiled from the very text that the run time compiler gets: the
    // definitions, a newline, the source.
    let input = if job.defines.is_empty() {
        source
    } else {
        let text = fs::read_to_string(&source).map_err(|e| format!("{}: {e}", source.display()))?;
        let path = work_dir.join(format!("{}.metal", job.name));
        fs::write(&path, format!("{}\n{text}", job.defines))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        path
    };
    let air = work_dir.join(format!("{}.air", job.name));
    let metallib = work_dir.join(format!("{}.metallib", job.name));
    run(
        Command::new("xcrun")
            .args(["--sdk", sdk, "metal", "-c"])
            .arg(format!("-std={std}"))
            .arg(min_flag)
            .arg("-o")
            .arg(&air)
            .arg(&input),
        &job.name,
    )?;
    run(
        Command::new("xcrun")
            .args(["--sdk", sdk, "metallib"])
            .arg(&air)
            .arg("-o")
            .arg(&metallib),
        &job.name,
    )?;
    Ok(metallib)
}

fn run(command: &mut Command, name: &str) -> Result<(), String> {
    let output = command
        .output()
        .map_err(|e| format!("{name}: cannot run xcrun: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{name}: {:?} failed ({}):\n{}",
        command.get_program(),
        output.status,
        String::from_utf8_lossy(&output.stderr)
    ))
}

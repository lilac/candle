# candle-metal-kernels

This crate contains Metal kernels used from candle.

## What the first use of a program costs, and how to avoid it

Everything below is about the *first* time a program runs a kernel: once a kernel exists, a program
that created it from a precompiled library runs the same code, compiled for an older language version
of Metal than the run time compiler of a new system uses by default (see [Steady state](#steady-state)
for what that costs, measured).

A Metal kernel goes through two compilers before it runs:

1. **Library**: the `.metal` source becomes AIR (Apple's intermediate representation). This takes
   30 ms to 3 s per source (`reduce.metal` 3 s, `scaled_dot_product_attention.metal` 2 s) and a
   transformer step needs 8 to 10 of them; it is where more than 90 % of a cold start goes. Until
   now it happened in every process that used a kernel, at its first use.
2. **Pipeline**: the AIR of one function becomes GPU code. 0.2 to 140 ms per pipeline (10 to 20 ms
   on average), 35 to 75 of them for a transformer.

The system keeps the results in a shader cache of its own (`~/Library/Caches/com.apple.metal`, in
directories named after the version of the compiler). It is shared by every program of the user and has
a size limit, so a program cannot count on it: on a machine that compiles a lot an entry is gone after a
minute (measured here), and an update that changes the compiler starts with an empty one.

### Compile when the crate is built: cargo feature `aot`

```toml
candle-metal-kernels = { version = "...", features = ["aot"] }
# or candle-core / candle-nn with the feature metal-aot
```

`build.rs` compiles every source with `xcrun metal` and `metallib` (Xcode, or its Metal toolchain
component) and embeds the `.metallib` files; at run time a library is created from that data in about
a millisecond. Without the feature nothing changes. With it and without the compiler the build prints
a warning and everything is compiled at run time as before, so the same manifest builds on machines
and CI jobs without Xcode.

The libraries are compiled for Metal 3.1 with the default floating point options, which are the
options of the run time compiler (fast math): the kernels give bit for bit the same results (tests
compare a kernel of every common source, the three kernels of the ragged decode attention, 88 quantized
products, and the 184,304 values of a forward pass of a 12 layer transformer). They load on macOS 14 and iOS 17 and later; a library that the
system rejects is compiled from source instead, and counted in `KernelsStats::aot_rejected`.

| Variable (build time) | Meaning |
|---|---|
| `CANDLE_METAL_AOT` | `off` skips the compilation even with the feature, `require` makes a missing compiler or a failed compilation a build error (use it for release builds), anything else compiles when the compiler is there |
| `CANDLE_METAL_AOT_SOURCES` | comma separated sources to compile, by file name without extension (default: all of them but the ones below: 19 files, 13.0 MB, the 16 of the common kernels and `sdpa_ragged`, `qk_norm_rope`, `qk_rope_sdpa_ragged` of the ragged decode attention); a source that is left out is compiled at run time when it is needed |
| `CANDLE_METAL_AOT_AFFINE` | the specializations of `affine_quantized.metal` (one library of 0.2 MB each) as `bits:group[:dtype[:scale_dtype]]`, `*` for any, `none`, `all`; default `4:*:*,8:*:*` (18 libraries). Others are compiled at run time when they are used. **A program that knows the formats it computes with should list exactly those** (see below) |
| `CANDLE_METAL_AOT_STD` | the Metal language version (default `metal3.1`) |

Sources for the neural accelerators of the newest GPUs (`*_nax.metal`: Metal 4 tensor operations, macOS
26) are never compiled ahead of time, whatever these variables say: they do not compile with the
language version and deployment target (macOS 14, iOS 17) that keep the other libraries loadable on
older systems. They are compiled when they are first used, on the systems that can run them. To
compile them ahead of time too, give them a policy of their own in `src/aot_spec.rs`
(`aot_policy`), compile them with `-std=metal4.0 -mmacosx-version-min=26.0` into a second table, and
look them up only when the system and the GPU have what they need.

**Say which formats a program uses.** The first product of a format that was not compiled ahead of
time makes the process compile its kernels (0.1 to 0.5 s each). `candle_nn::affine::precompiled_metal_formats()`
lists `(bits, group size, activation dtype, scale dtype)` of what a binary has (and
`candle_metal_kernels::aot::precompiled_affine_specs()` the same with the kernels' types), so that a
test of the program can fail when a format of the models it ships is missing. Put the list where
every build of the program picks it up, so that it cannot be forgotten: `[env]` of the
`.cargo/config.toml` of the workspace (`CANDLE_METAL_AOT_AFFINE = "3:64:f16,4:64:f16,..."`), and make
release builds fail instead of falling back when the compiler is not there: `CANDLE_METAL_AOT=require`.
The compiler comes with Xcode, whose recent versions install the Metal toolchain as a component of
its own (`xcodebuild -downloadComponent MetalToolchain`); select Xcode with `xcode-select -s` or
`DEVELOPER_DIR`. Cargo does not notice that a toolchain was installed or selected after the crate
was built: `cargo clean -p candle-metal-kernels` then.

| Variable (run time) | Meaning |
|---|---|
| `CANDLE_METAL_ENABLE_AOT` | `0` compiles every library from source even if there are precompiled ones (also when `CANDLE_METAL_ENABLE_FAST_MATH=0`) |
| `CANDLE_METAL_LOG_COMPILE` | `1` prints a line per library and per pipeline with the time it took |

`Kernels::stats()` (and `MetalDevice::kernel_stats()` in candle-core) counts the libraries by origin,
the pipelines and the time; `candle_metal_kernels::aot::embedded_libraries()` says what is in the
binary.

### Create the pipelines a program needs before it needs them

`Kernels::manifest()` lists the pipelines that were created, as text (`pipeline_spec`);
`CANDLE_METAL_RECORD_PIPELINES=<file>` appends them to a file as they are created, so that a
benchmark run can record them. `Kernels::prewarm(device, specs, threads)` (`MetalDevice::prewarm_kernels`
in candle-core) creates the ones that do not exist yet on several threads, the biggest libraries
first: call it on a background thread while the weights load. The Metal compiler works for all the
threads at once, so what takes the sum of the pipelines when the first forward pass creates them one
by one takes the time of the slowest one. Lookups of kernels that exist do not wait for a prewarm
or for a compile that is going on (every key is created under a lock of its own).

```text
CANDLE_METAL_RECORD_PIPELINES=run1.txt my-program ...
cargo run --release --example pipeline_manifest -- merge run1.txt run2.txt > manifest.txt
cargo run --release --example pipeline_manifest -- check manifest.txt --threads 8
```

### Keep the GPU code between runs: `CANDLE_METAL_PIPELINE_CACHE`

`Kernels::enable_pipeline_cache(device, directory)` (or `CANDLE_METAL_PIPELINE_CACHE=1`, or a
directory) keeps the compiled pipelines in a `MTLBinaryArchive` file per GPU architecture, OS build
and set of kernels, in `candle-metal` in the user's caches directory by default. The next run, and
the first run of a new build of the program, creates its pipelines from the file (1 to 5 ms each)
instead of having the system compile them, whatever the state of the system's shader cache. It is
off unless asked for. It does not help with libraries compiled from source (the AIR comes first),
which is why it complements the `aot` feature and does not replace it.

### What it buys

All numbers: Apple M5 Max, every run in a process of its own started from a freshly copied binary,
`with-bench-lock` (load 6 to 27 when the session started, GPU quiet gate passed at the start of every
repetition). "Cold" is `MTL_SHADER_CACHE_SIZE=0`: the process does not use the system's shader cache at
all (the first launch after an update, or after the cache was emptied); "warm" is the cache as it is,
filled by a run of the same variant 8 s earlier. Medians of 3 runs (2 for the engines other than the
Pinyin model).

First forward passes of the 12 layer Pinyin model of Chime (`kit_bench cold`: a prefill and beam steps
of 1, 8 and 12 beams, the exact head, a candidate pass; 8 libraries, 34 pipelines):

| variant | cold | warm |
|---|---:|---:|
| libraries compiled at first use (before) | 5941 ms | 17 ms (but one run of three: 5623 ms, the entry had gone) |
| `aot` | 359 ms | 17 ms |
| `aot` + pipelines created on 8 threads before they are needed (`prewarm`) | 104 ms | 7.5 ms |
| `aot` + file of GPU code (second launch) | 90 ms | 19.5 ms |
| `aot` + `prewarm` + file of GPU code (second launch) | 24 ms | 10.9 ms |
| no `aot`, `prewarm` | 3918 ms | 7.8 ms |
| no `aot`, file of GPU code (second launch) | 5702 ms | 16.5 ms |

The other engines of Chime, cold, before / `aot` / `aot` + `prewarm` / + file of GPU code:

| engine (what is timed) | before | `aot` | + `prewarm` | + file |
|---|---:|---:|---:|---:|
| Pinyin LM, `chime bench` of one query, process start to result | 6665 ms | 1401 ms | 806 ms | 705 ms |
| (its first query alone) | 166 ms | 166 ms | 32 ms | 32 ms |
| edit tagger, test process | 10991 ms | 1476 ms | 964 ms | 883 ms |
| rewrite 1.7B, load | 7137 ms | 614 ms | 377 ms | 338 ms |
| (its first request, time to first token) | 103 ms | 99 ms | 43 ms | 41 ms |
| audio tower, libraries + pipelines (sum of the times) | 9597 ms | 823 ms | | 115 ms (`aot` + file) |

(The process times include about half a second that the system needs to start a binary it has not seen
before, 0.1 s more for the 14 MB of libraries in it, and the loading of the models.) With the system's
shader cache in the state it happens to be in, a run that finds everything in it is the same in every
variant (the first row's warm column); the precompiled libraries make a start independent of that
state.

A Metal System Trace of the cold start of the Pinyin model shows where the time goes: 6.0 s of library
compiles (`reduce.metal` 3.09 s, `scaled_dot_product_attention.metal` 1.67 s, `binary.metal` 0.38 s, the
five others 0.04 to 0.16 s) and 0.32 s for the GPU code of the 34 pipelines; the process itself uses 61
ms of CPU in the 5.9 s (a Time Profiler run), the rest is waiting for the system's compiler service. With
the precompiled libraries the compile of the libraries is gone and the pipelines remain, one after the
other (0.36 s), on 8 threads (0.10 s) or from the file (0.09 s). Without them `prewarm` can only run the
compiles of the libraries at the same time (3.9 s: `reduce.metal` takes 3.2 s by itself), and the file
does nothing, because a library has to exist before a pipeline can be looked up in it.

### What still compiles at run time

* every library, when the crate was built without the feature or without the Metal compiler, or
  with `CANDLE_METAL_ENABLE_AOT=0` or `CANDLE_METAL_ENABLE_FAST_MATH=0`;
* the specializations of the affine kernels, and the sources, that the build was told not to
  compile;
* the GPU code of a pipeline that is neither in the system's shader cache nor in the file of the
  pipeline cache, when it is first created (use `prewarm` to take it off the critical path).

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

### Compile when the crate is built: `CANDLE_METAL_AOT=on`

```toml
# .cargo/config.toml of the workspace that builds the program (or any environment of the build)
[env]
CANDLE_METAL_AOT = "on"   # "require" for release builds: a missing compiler is a build error
```

`build.rs` compiles every source with `xcrun metal` and `metallib` (Xcode, or its Metal toolchain
component) and embeds the `.metallib` files; at run time a library is created from that data in about
a millisecond. The environment decides, not a cargo feature: no manifest has to name a feature that only
this fork has (the upstream crates do not have one, and a manifest that names it does not resolve against
them), and a build of a crate that does not know the variable, the upstream `candle-metal-kernels`
for instance, ignores it. The cargo feature `aot` of this crate (`metal-aot` of `candle-core` and
`candle-nn`) is an alias of `on` that stays for the users who want it in their manifest.
Without the variable and without the feature nothing changes: no compiler runs and nothing is embedded.
With them and without the compiler the build prints a warning and everything is compiled at run time as
before, so the same manifest builds on machines and CI jobs without Xcode.

The libraries are compiled for Metal 3.1 with the default floating point options, which are the
options of the run time compiler (fast math): the kernels give bit for bit the same results (tests
compare a kernel of every common source, the three kernels of the ragged decode attention, 88 quantized
products, and the 184,304 values of a forward pass of a 12 layer transformer). They load on macOS 14 and iOS 17 and later; a library that the
system rejects is compiled from source instead, and counted in `KernelsStats::aot_rejected`.

| Variable (build time) | Meaning |
|---|---|
| `CANDLE_METAL_AOT` | `on` (also `1`, `true`, `yes`) compiles when the compiler is there, with or without the cargo feature; `require` makes a missing compiler or a failed compilation a build error (use it for release builds); `off` (`0`, `false`, `no`) skips the compilation even with the feature; not set: nothing is compiled unless the feature `aot` is on (then it is `on`); any other value is a build warning and counts as not set |
| `CANDLE_METAL_AOT_SOURCES` | comma separated sources to compile, by file name without extension (default: all of them but the ones below: 19 files, 13.0 MB, the 16 of the common kernels and `sdpa_ragged`, `qk_norm_rope`, `qk_rope_sdpa_ragged` of the ragged decode attention); a source that is left out is compiled at run time when it is needed |
| `CANDLE_METAL_AOT_AFFINE` | the specializations of `affine_quantized.metal` (one library of 0.27 MB each) as `bits:group[:dtype[:scale_dtype]]`, `*` for any, `none`, `all`; default `4:*:*,8:*:*` (18 libraries). Others are compiled at run time when they are used. **A program that knows the formats it computes with should list exactly those** (see below) |
| `CANDLE_METAL_AOT_STD` | the Metal language version (default `metal3.1`) |
| `CANDLE_METAL_AOT_NAX` | `off` leaves out the second table (below), silently, also with `CANDLE_METAL_AOT=require` |
| `CANDLE_METAL_AOT_AFFINE_NAX` | the specializations of `affine_quantized_nax.metal` for the second table, in the format of `CANDLE_METAL_AOT_AFFINE`, which is the default; whatever the list says only what the kernels serve is compiled (2 to 6 and 8 bits, `f16` activations, `f32` for the TF32 opt in; not `bf16`) |

#### The sources for the neural accelerators: a second table

The sources for the neural accelerators of the newest GPUs (`affine_quantized_nax.metal`,
`gemm_nax.metal`: Metal 4 tensor operations, macOS 26.2) cannot be in the table above: they do not
compile with the language version and deployment target (macOS 14, iOS 17) that keep its libraries
loadable on older systems, and a library for macOS 26 does not load on an older one. They have a
table of their own, compiled with `-std=metal4.0 -mmacosx-version-min=26.2`: 12 libraries of the quantized
product (4 and 8 bits, every group size, `f16` and `f32` activations; 0.1 MB each) and 2 of the dense product
(`half`, `bfloat`; 0.03 MB each), 1.3 MB with the default settings. (**Not 26.0**: a library for 26.0
loads and runs and computes wrong results, an error as large as the values of the result, without a
warning; 26.2 gives bit for bit what the run time compiler gives, which the tests
`precompiled_nax_kernels_give_bit_identical_products` and `precompiled_nax_gemm_gives_bit_identical_products` check.)

* **It is looked into only where the accelerators are used**: a GPU of generation 17 or later (M5)
  on macOS 26.2 or later, not switched off (`CANDLE_METAL_DISABLE_NAX=1`) and without an earlier failure to
  build their kernels. Everywhere else (an M4, macOS 26.1, a virtual GPU, iOS) the table is never looked at
  (the decision is tested with the inputs of those machines; this crate was tried on an M5 with macOS 26.7 only),
  the sources are compiled as they always were if something asks for them, and
  `Kernels::prewarm` skips the pipelines of those sources in a manifest that was recorded on a GPU that has
  them (`PrewarmReport::skipped`): a manifest can be shared by all the machines of a product.
* **It is built when the Metal compiler of the build machine can**: a probe compiles a few lines that include the
  header of the tensor operations with the options of the table (Xcode 26 or later), and macOS
  targets only. A compiler that cannot is one warning that says why, and the sources compile when they are first used
  as before; with `CANDLE_METAL_AOT=require` it is a build error that names `CANDLE_METAL_AOT_NAX=off`, the way to
  build on a machine with an older Xcode (and without these libraries).
* Name `affine_quantized_nax` and `gemm_nax` in `CANDLE_METAL_AOT_SOURCES` when that variable restricts the sources.
  `candle_nn::affine::precompiled_metal_nax_formats()` (and `aot::precompiled_nax_affine_specs()` with the types of
  the kernels) lists the formats of the second table, as `precompiled_metal_formats()` does for the first.
* What it buys (M5 Max, macOS 26.7, a process of its own for every figure whose system shader cache is off,
  `MTL_SHADER_CACHE_SIZE=0`, run from a fresh copy of the binary; medians of 4 launches, which agree within 3 %;
  under `with-bench-lock` at a load of 55 at the start of the hold, on AC power, the GPU quiet probe passed before 14
  of the 24 launches): the first product of 4 rows of a 4-bit matrix, which creates the library of its format and
  the pipeline of the matrix-vector kernel, takes 166 ms with the library compiled from source and 36 ms with the
  precompiled one: the libraries then cost about a millisecond each (`Kernels::stats()` of the probe: 4 libraries from
  precompiled data in 3.7 ms, none compiled from source) and what is left is the system compiling the GPU code of the
  pipeline. The
  file of GPU code (`CANDLE_METAL_PIPELINE_CACHE`, second launch) takes that away too: 5.8 ms. The first uses of the
  12 products of a probe (4 to 1500 rows of a 4096 x 1024 matrix, three of them with fused work) add up to 407 ms
  from source, 269 ms with the precompiled libraries and 40 ms with the file of GPU code as well (from source with the
  file: 170 ms). Every library that the program needs and that is not in the table is a 130 ms compile at the first
  product of its format. (Measured before the final form of the norm of the matrix-vector kernel was merged: the
  products of the probe do not use a norm except in the three with fused work, and a library from precompiled data
  costs about a millisecond whatever is in it; the first-use figures were not repeated with the final kernel.)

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

**Record a manifest, do not write one.** A kernel that is specialized by function constants
(`Sdpa`, the affine and the accelerator kernels, the dense `Gemm`, ...) is only a pipeline once
every constant that it needs has a value, and a line has to say them all: `GemmNax gemm_nax_nt_32x64_w1x2
0=b:1,1=b:1` and not the name of the kernel alone. (Metal does not report a function without
values as an error, it aborts the process when a pipeline is made of it.) `prewarm` and `check` look
at every line first with `Kernels::check_pipeline_spec`: a line that gives no value to a function constant
that its function declares and needs (a manifest that was recorded before the kernel gained one, or
that was written by hand) is counted in `PrewarmReport::failed`, the tool names the line and the
constants, nothing is built from it and nothing ends. The same holds for `Kernels::load_pipeline`
without constants for such a function: an error. A line that gives more than the function declares is
harmless and is created as before, as long as its index is one that Metal has: Metal aborts the process
for a function constant at an index above 65535 (`failed assertion: Constant index (N) must be smaller
than 65536`) just as it does for a function without its values, so such a line cannot be read
(`parse_manifest` lists it as unreadable, `pipeline_manifest check` names it and fails, and
`MetalDevice::prewarm_kernels` counts it in `PrewarmReport::failed` but not in `requested`, which
is the number of lines that can be read: a text of three damaged lines is `requested: 0, failed: 3`),
`Kernels::check_pipeline_spec` refuses a `PipelineSpec`
that was made in code with one, and the creation of the function constant values (`Library::get_function`,
so every `load_pipeline*` of this crate) is an error for one: every value that this crate gives a function
constant goes through that check.

### Keep the GPU code between runs: `CANDLE_METAL_PIPELINE_CACHE`

`Kernels::enable_pipeline_cache(device, directory)` (or `CANDLE_METAL_PIPELINE_CACHE=1`, or a
directory) keeps the compiled pipelines in a `MTLBinaryArchive` file per GPU architecture, OS build
and set of kernels, in `candle-metal` in the user's caches directory by default. The next run, and
the first run of a new build of the program, creates its pipelines from the file (1 to 5 ms each)
instead of having the system compile them, whatever the state of the system's shader cache. It is
off unless asked for. It does not help with libraries compiled from source (the AIR comes first),
which is why it complements the libraries that are compiled ahead of time (`CANDLE_METAL_AOT`) and does not replace them.

Any number of `Kernels` (every `Device::new_metal` of candle makes one) can have the cache on the same
directory in one process:

* Metal cannot write two binary archives at the same time in one process: it fails, and with four
  writers or more it crashes in `objc_retain` inside `-[_MTLBinaryArchive airntSerializeToURL:...]`,
  whether the files are the same or not. Everything that adds to an archive, loads one or writes one
  is done under one lock for the whole process, and one thread writes the archives of all the caches
  (when the additions pause, when a `Kernels` is dropped, when the process exits normally); it sleeps
  while nothing is pending. The caches of several devices on one file end up as the file of the one
  that wrote last (what they have in common is in it).
* Asking again for the cache of the directory that is open (`enable_pipeline_cache` again, which a
  program with several parts that want the cache on can do without knowing about each other) changes
  nothing; another directory replaces the cache after the replaced one has been written; the
  environment's choice never replaces a cache that was chosen explicitly.
* Metal drops pipelines from an archive object that it serializes again and again (126 pipelines,
  written after every 3: 73 to 89 of them left after 42 writes), so the cache replaces its archive
  after every write by one that it loads from the file that was written. A write of an archive that
  has nothing new in it is not an error (Metal then moves its last file, which is gone: "no such file").
* A write works in a directory of its own, `pipelines-<...>.writing-<pid>-<n>` next to the archive: the temporary
  file that is renamed to the archive when it is complete, and the `<uuid>.metallib` that Metal makes next to the file
  it serializes (and deletes when it is done). A write that was interrupted leaves that directory; a cache that is
  opened deletes the ones that are 10 minutes old, and nothing else: the cache only deletes what it made, recognized
  by the exact form of the name and by the kind: the archives `pipelines-*.metalar` beyond the 4 most recently used,
  the directories `pipelines-<...>.writing-<pid>-<n>` (with what is in them: the only thing that is removed
  recursively) and, from an earlier form of the code, the files `pipelines-<...>.tmp<pid>-<n>`, the last two when they
  are 10 minutes old and with digits for the pid and the number. The directory can be shared with other files: a
  `<uuid>.metallib` of another program, a directory `pipelines-ci.tmp-cache` or a file `pipelines-deploy.tmpl` of
  somebody else are never touched, whatever their age.
* A write that fails loses nothing. A directory that cannot be written (read-only, full) fails the write before Metal
  is asked for anything, which matters because Metal clears the archive object of a serialization that fails (the
  next one finds "Nothing to serialize" and a later one has only what was added after it: a later run found 10 of 20
  pipelines). A write that fails after that (inside Metal, or when the finished file is moved to its place) makes the
  archive again from the file and the descriptors of the pipelines that were not written, and the next write that is
  asked for writes them.
* The retry rule: **a failed write sets no timer.** The pipelines stay unwritten and are written by the next write that
  is asked for: `flush`, the end of the cache (when the `Kernels` is dropped), the exit of the program, or the writer
  thread when another pipeline has been added after the failure and the additions pause (after 300 ms without one, or
  3 s after the first of them). A program that goes on creating pipelines therefore tries again once per burst of
  additions, and one that has everything it needs does not wake up, also when its directory stays read-only for as
  long as it runs (a failed write used to be due again at once, so the writer thread spun on a directory that could
  not be made: 0.9 of a core and 14,500 lines of messages a second). The writer thread prints the message of a
  failure once for a cache, and again only after a write of that cache worked; `flush` and `close` return it every
  time.
* Opening the file takes about 1.8 ms per MB (8 to 10 ms for 5 MB, 37 to 44 ms for the 23 MB that a
  program with many kernels ends up with: `MetalDevice::enable_pipeline_cache` of a fresh process, M5 Max,
  loaded machine, indicative). A program that has other work to do while it starts (reading a model, creating
  buffers) calls `MetalDevice::enable_pipeline_cache_in_background(directory)` instead: it returns at once,
  and every pipeline that is created before the thread is done waits for it
  (`Kernels::begin_pipeline_cache_opening`, a counter that is taken on the calling thread before the other
  one starts, so that no pipeline is compiled without the cache and left out of the file); the path, the
  counters and the flush of the cache wait as well.

### What it buys

All numbers: Apple M5 Max, every run in a process of its own started from a freshly copied binary,
`with-bench-lock` (load 6 to 27 when the session started, GPU quiet gate passed at the start of every
repetition). "Cold" is `MTL_SHADER_CACHE_SIZE=0`: the process does not use the system's shader cache at
all (the first launch after an update, or after the cache was emptied); "warm" is the cache as it is,
filled by a run of the same variant 8 s earlier. Medians of 3 runs (2 for the engines other than the
first model).

First forward passes of a 12 layer Qwen3 type model (1024 wide, 16 and 8 heads, 4 bit weights, f16; the
first forward passes of its benchmark: a prefill of 11 tokens, beam steps of 1, 8 and 12 rows, the
exact head, a candidate pass; 8 libraries, 34 pipelines):

| variant | cold | warm |
|---|---:|---:|
| libraries compiled at first use (before) | 5941 ms | 17 ms (but one run of three: 5623 ms, the entry had gone) |
| `aot` | 359 ms | 17 ms |
| `aot` + pipelines created on 8 threads before they are needed (`prewarm`) | 104 ms | 7.5 ms |
| `aot` + file of GPU code (second launch) | 90 ms | 19.5 ms |
| `aot` + `prewarm` + file of GPU code (second launch) | 24 ms | 10.9 ms |
| no `aot`, `prewarm` | 3918 ms | 7.8 ms |
| no `aot`, file of GPU code (second launch) | 5702 ms | 16.5 ms |

A paired run of the final build against the previous revision of this work (interleaved, cold, four
repetitions, the GPU quiet probe passed before each, M5 Max, `with-bench-lock`) gives the first forward passes
in 400 ms against 495 ms with `aot`, 129 against 126 with `prewarm` as well, 126 against 135 with the file of GPU code
(second launch) and 25.6 against 29.1 with all three: the writer that writes the pipeline caches of all the devices of a
process one at a time did not make anything slower. An earlier measurement of the final build, at a time when every
phase of a run took about twice as long (reading and uploading the weights, which compiles nothing, 101 to 148 ms
instead of 75 to 102), gave 837 ms, 326 ms, 181 ms and 61 ms for the four variants above and 15.2 s for the libraries compiled
at first use (`CANDLE_METAL_ENABLE_AOT=0`, 6.0 to 15.7 s): the ratios are those of the table, the absolute times
depend on what else the machine is doing. The first launch with the file costs more than the following ones when the
system's cache is not used, as in this cold state: 1.9 s instead of 0.84 s with `aot` alone, because every pipeline is
compiled twice, once for the process and once more when it is added to the file; a cache that works serves the
second one (+6 ms in the measurement with the system's cache as it is).

A product of a quantized format that the build did not compile ahead of time compiles its libraries when it
is first computed: 187 to 273 ms with 2 or 3 libraries from source, instead of 20 to 25 ms with none, for each of seven
formats on a fresh device (cold, medians of 3).

The other models of the same program, cold, before / `aot` / `aot` + `prewarm` / + file of GPU code:

| engine (what is timed) | before | `aot` | + `prewarm` | + file |
|---|---:|---:|---:|---:|
| 12 layer model, a command line run of one query, process start to result | 6665 ms | 1401 ms | 806 ms | 705 ms |
| (its first query alone) | 166 ms | 166 ms | 32 ms | 32 ms |
| 6 layer bidirectional tagger (f32), test process | 10991 ms | 1476 ms | 964 ms | 883 ms |
| 1.7B decoder (bf16 scales, f32), load | 7137 ms | 614 ms | 377 ms | 338 ms |
| (its first request, time to first token) | 103 ms | 99 ms | 43 ms | 41 ms |
| 24 layer audio encoder (convolutions and transformer), libraries + pipelines (sum of the times) | 9597 ms | 823 ms | | 115 ms (`aot` + file) |

(The process times include about half a second that the system needs to start a binary it has not seen
before, 0.1 s more for the 14 MB of libraries in it, and the loading of the models.) With the system's
shader cache in the state it happens to be in, a run that finds everything in it is the same in every
variant (the first row's warm column); the precompiled libraries make a start independent of that
state.

A Metal System Trace of the cold start of the first model shows where the time goes: 6.0 s of library
compiles (`reduce.metal` 3.09 s, `scaled_dot_product_attention.metal` 1.67 s, `binary.metal` 0.38 s, the
five others 0.04 to 0.16 s) and 0.32 s for the GPU code of the 34 pipelines; the process itself uses 61
ms of CPU in the 5.9 s (a Time Profiler run), the rest is waiting for the system's compiler service. With
the precompiled libraries the compile of the libraries is gone and the pipelines remain, one after the
other (0.36 s), on 8 threads (0.10 s) or from the file (0.09 s). Without them `prewarm` can only run the
compiles of the libraries at the same time (3.9 s: `reduce.metal` takes 3.2 s by itself), and the file
does nothing, because a library has to exist before a pipeline can be looked up in it.

### Steady state

The libraries that the build compiles are for Metal 3.1 and macOS 14, which is what makes them load on
every system the crate runs on, while the run time compiler of a newer system uses its newest language
version by default. The AIR of the two differs in one operand: the scope of `air.simdgroup.barrier`
is written 1 by Metal 3.1 and 4 by Metal 4.0 for the same source line (`simdgroup_barrier(mem_flags::mem_none)`
gives `(0, 1)` and `(0, 4)`; an earlier analysis found 509 call sites, in `reduce.metal` and `scaled_dot_product_attention.metal`, and
nothing else that differs). Whether that costs anything once the kernels exist was measured with one
binary, run with its precompiled libraries (A) and with `CANDLE_METAL_ENABLE_AOT=0` (B: the same
libraries compiled from the same sources when they are first used), alternating A and B in
every repetition, on the step of a 12 layer transformer (4 bit weights, f16, 12 layers, a head over 32
rows, one readback: 300 timed steps after 40 warm-up, KV length 16 and 64, 1 row, 8 rows of one
parent, 12 and 18 rows of different parents). Five repetitions that the GPU quiet probe passed before
and after (37 were discarded: the machine was busy), M5 Max, under `with-bench-lock`:

| rows of the step (KV 16 / KV 64) | A/B of the p50 | A/B of the p10 |
|---|---|---|
| 1 row | 1.011 / 1.044 | 1.011 / 1.034 |
| 8 rows, one parent | 1.078 / 0.982 | 1.082 / 0.993 |
| 12 rows | 0.938 / 0.914 | 0.995 / 0.926 |
| 18 rows | 0.969 / 0.883 | 0.908 / 0.914 |

The median over the rows is 0.975 (p50) and 0.994 (p10): there is no systematic difference between the
two, and none at all in the quietest repetition (load 2.9, probe 141 / 154 us), where every row is within
0.989 to 1.011. The other four repetitions scatter by 10 to 30 % in both directions (another program was
using the GPU), which is also what puts the 1 row cells of the table 1 to 4 % above 1: from repetition
to repetition they range from 0.92 to 1.06 (KV 16) and from 0.90 to 1.10 (KV 64). An in-process
comparison of single kernels (reductions, softmax and attention at 1 to 12 rows; an earlier measurement,
not under the lock) found no difference either (ratios 0.89 to 1.10, a spread of the same
size). What is claimed is therefore the modest thing: not measurably slower than what the run time
compiler makes of the same sources, at the precision of these measurements (a few percent), not "the
same".

### What still compiles at run time

* every library, when the crate was built without the feature or without the Metal compiler, or
  with `CANDLE_METAL_ENABLE_AOT=0` or `CANDLE_METAL_ENABLE_FAST_MATH=0`;
* the specializations of the affine kernels, and the sources, that the build was told not to
  compile (see `candle_nn::affine::precompiled_metal_formats()` for what a binary has);
* the sources for the neural accelerators (`*_nax.metal`: Metal 4, macOS 26.2) when the build had no
  Metal compiler that can compile them (before Xcode 26) or `CANDLE_METAL_AOT_NAX=off`, a format of
  the quantized product that `CANDLE_METAL_AOT_AFFINE_NAX` does not list, and `bf16` activations (which the host
  does not send to those kernels), see above;
* the GPU code of a pipeline that is neither in the system's shader cache nor in the file of the
  pipeline cache, when it is first created (use `prewarm` to take it off the critical path).

## The Metal validation layers and the neural-accelerator kernels

**Do the kernels for the neural accelerators (`*_nax.metal`, the M5 and later) read or write outside of their
buffers? No access outside of a buffer was found** (`NAX_BOUNDS.md` has the evidence and the commands to repeat it):
every access that the source of the kernels expresses is inside its buffer in 27,324 products of the formats, shapes
and fusions that were tried, and the shipped kernels change no byte outside of their result in a 96 MB arena. What
the tests cannot show stays with that answer: that the GPU code that the system compiles from the source has no
load that the source does not have (a hoisted load would read zero or a neighbour here, and nothing reports it),
that shapes and formats that were not tried are safe, and why the layer fails (the cause is not established). What
`MTL_SHADER_VALIDATION=1` reports about the kernels is, as far as these tests can tell, the layer's own build of
them: it is no more a proof that they are wrong than the tests are one that they are right. What follows does not
depend on that: **the accelerator kernels cannot be run under the layer**, with it on their results differ from run
to run.

What the layer does:

* the matrix-vector kernel of the quantized product (`affine_qmv_nax`, from 80 rows or so, with fusions or without) gives results that
  differ from run to run, and the layer itself reports "Invalid device store" (the result) and "Invalid device
  load" (the residual of the gated activation) at offsets of 37 MB to 5.3 GB in buffers of 0.3 to 2.6 MB
  (`MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1`; in the variant with a norm also "Invalid threadgroup store");
  regions of the result stay zero or are wrong. In every report that was examined bits 16 to 31 of the 48-bit address are
  wrong and the rest is right;
* **the tile kernel** (`affine_qmm_t_nax`) **and the dense product `gemm_nax`** are affected as well, much more
  rarely (the tile kernel: about 0.1 % of the values of a product, 8 bit, 513 or more rows; the dense product: 1 or
  2 products of 40 in 1 or 2 of 6 scans, in two measurements, and **without any "Invalid" report of the layer**: it
  gives different results without naming an address, which suggests that it mis-executes the cooperative tensor
  code rather than shows a wrong address, and that is not proven either): the statement that only the
  matrix-vector kernel is affected was wrong. In the random dependency chains
  (`candle-nn/tests/attention_dependency_chains.rs`) under the layer with the accelerators on (20 iterations of
  the 10 tests, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 CANDLE_METAL_POISON=nan`: 15 to 17 pass, 3 to 5 fail in
  two measurements) the test of programs made of nothing but dense products and attention failed with "two
  serialized runs differ" (a program of four dense products, whose only matrix kernel is `gemm_nax`; run alone, with
  and without the layer, it passed 40 of 40 times, like every program of the chains with the accelerators off). The simdgroup-matrix
  kernels of every GPU (`affine_qmv_mma_*`, which have no accelerators in them) are misreported the same way: a scan
  of 580 plain and fused products with the accelerators off (8 runs each; the ignored test
  `layer_child_without_the_accelerators` runs it under `MTL_SHADER_VALIDATION=1` and prints how many products differ
  from run to run and which) finds 11 to 22 of them with the default checks (19 measurements: 13 to 20 in four before the
  arrays of the threadgroup memory of the kernels were made smaller, 18 after, 19 to 22 in four runs of the two
  independent reviews, 11 to 18 with a median of 14 in ten runs of the final tree) and 0 to 20 with `RESOURCE_USAGE=0`
  (8 to 20 earlier, 0 to 3 in six runs of the final tree, where the layer also reports fewer addresses): the count
  changes from run to run and from session to session. About nine of the products differ in nearly every run (the `f32`
  8 bit product with a norm of 28 to 32 rows, the 4 bit `f16` product of 48 rows, and one of 33 rows with a bias, GELU and
  a residual), the others now and then, mostly 3 bit products of 33 to 48 rows: the size of the arrays is not the whole
  cause. Measured product by product, with a program that is not part of the tree (it compiles
  the shader of the base, the version before the fused work, and the one of this tree side by side, so it needs both,
  and compares every run bit for bit with a run without the layers; plain `f16` products, N x K = 2048 x 1024, every
  format of 2 to 8 bits with groups of 32, 64 and 128, 5 to 20 runs of each, `MTL_SHADER_VALIDATION=1` with or without
  `MTL_DEBUG_LAYER=1`; the scan above is what the tree can repeat): up to
  32 rows (`tm1` to `tm4`) nothing differs, on either version. With 33 to 48 rows (`tm5` and `tm6`, which spill
  registers in the system's own compile, 80 to 96 and 144 bytes per thread in a Metal System Trace without any layer) products
  differ from run to run **on the base as well**: its 4 bit `tm6` (41 and 48 rows) in 19 to 20 of 20 runs for every group,
  about 4 % of the threadgroups of a product being wrong in all of their rows (at N = 8192 its 2 bit one too; at N = 64
  hardly any run differs: few threadgroups hide it). This tree's `tm5` with 3 bits (33 and 40 rows) differs in 12 to 20
  of 20 runs for every group, where the base's does not (0 of 20): that depends on the epilogue that the fused work added
  (the epilogue of the base on the rest of this tree is stable; other forms of it, the row pointer made once for
  instance, are stable for the plain product and move the instability to other fusions and bit widths), so it is the
  shape of the code and not an access. Not every kernel that spills is unstable (the base's 3 bit `tm5` and `tm6` are
  not), so the layer is not a trustworthy arbiter for products of 33 or more rows, on this tree or on the base; MLX's
  own accelerator kernels (99 shapes) were not affected;
* it does not happen without the layer (48000 dispatches of 120 products, and every other test, and 27324 products
  with a check at every access), nor with `MTL_DEBUG_LAYER=1` alone; with the accelerators switched off
  (`CANDLE_METAL_DISABLE_NAX=1`) the same 120 products (three scans, 30 runs each, with
  `MTL_SHADER_VALIDATION_RESOURCE_USAGE=0`, the setting with the highest rate) were stable and reported nothing, and
  so were most of the random dependency chains: with both layers and the accelerators off 47 to 48 of 50 seeds pass in
  each of four settings (50 of 50 in each of four settings without the layers). The 2 to 3 seeds that fail, "two
  serialized runs differ", are the simdgroup-matrix kernels named above: a 48 rows 4 bit product (`tm6`, seed 23, in
  all four settings) and `f32` products of 10 to 12 rows (seeds 1, 22, 24 and 48, one or two per setting); without the
  layers all of them pass. Before the arrays of the threadgroup memory were made smaller 3 seeds (12, 23, 24)
  aborted on the debug layer's own limit of it in every setting. An earlier measurement of the same tree gave 50 of 50
  in each setting: the layers' results vary from run to run;
  the kernels as their author delivered them, before any merge, do the same;
* how often depends on the layer's own checks, the number of threadgroups and the timing: 7 of 120 products
  differed with the default checks and 67 with `MTL_SHADER_VALIDATION_RESOURCE_USAGE=0` in 8 scans of 30 runs each (3
  with `..._STACK_OVERFLOW=0`); it needs the instrumentation of both global and threadgroup memory and the matrix
  multiplies of the accelerators, and it goes away when the kernel is changed in ways that do not change its
  addresses (the pointers of the weights advanced instead of kept in arrays, one kind of load removed, the multiplies
  replaced by `fma`s).

What was settled without the layer (`candle-metal-kernels/NAX_BOUNDS.md`, the module `nax_bounds` of the tests):
a check of every device and threadgroup access of the kernels as they run (32 sites; each one reports when it is
displaced outside of its buffer, and no other does), 27324 products of every format, shape, fusion and buffer offset
of the vector, tile and dense kernels: no access outside of a buffer was found; a 96 MB arena in which the products of the
configurations that fail under the layer change no byte outside of their result; and the layer on a build of the same
kernels without the accelerators' multiplies, where it reports no access of device memory outside of a buffer and
reports every displaced one. On these systems the GPU does not fault for an access outside of every buffer (the load
gives zero, the store is dropped, the command buffer completes), so guard pages cannot serve as ground truth here. What this
does not show: that the GPU code that the system compiles from the source has no load that the source does not have;
a hoisted load would read zero or a neighbour here, and the layer finds none. The cause of the layer's wrong addresses
is not known beyond what is above; a report for Apple is prepared in `NAX_BOUNDS.md` and was not sent.

The consequences: **run the validation layers with `CANDLE_METAL_DISABLE_NAX=1`** (the suites of this repository that
are run under them do), and do not take a run of the accelerator kernels under `MTL_SHADER_VALIDATION=1` as evidence
for or against them. The ignored test `nax_vector_kernel_under_shader_validation` shows the layer's behaviour and prints
how many of 20 runs of one product differ from the first (`MTL_SHADER_VALIDATION=1
MTL_SHADER_VALIDATION_RESOURCE_USAGE=0 cargo test --lib -- --ignored --nocapture
nax_vector_kernel_under_shader_validation`; without the layer none does). (`MTL_DEBUG_LAYER=1` and
`MTL_SHADER_VALIDATION=1` together also abort on the kernels with more than 16 KB of static threadgroup memory: the
shader validation doubles the memory that a pipeline reports and the debug layer checks the limit (`failed assertion:
total used threadgroupMemoryLength(35840) must be <= 32768`); either of the two alone does not abort on them (tried with
`affine_qmv_mma_wk8_tm5` of 17.9 KB). Of the affine kernels, that is today the f32 tile kernel of the accelerators
(17,408 B, which the layers count as 34,816) only. The simdgroup-matrix kernels
`affine_qmv_mma_wk8_tm5` and `tm6` were over it (17.9 and 21.5 KB) once the sums of squares of the fused RMS norm were
kept in the array of the partial results of every kernel, the plain ones too. They have an array of their own now that
only the kernels with a norm carry: a specialization without the norm does not have it (the plain `tm6` has the 10.8 KB
that it had before the norm was fused, the one with a norm 12.1 KB, and the lanes that hold the same sums hand over one
value instead of eight), and
`the_matrix_vector_kernels_of_the_simdgroup_matrices_stay_under_16_kb_of_threadgroup_memory` keeps every one of them
under 16 KB, as the pipelines report their `staticThreadgroupMemoryLength`.)

What the smaller arrays cost: in one case about 5 to 10 % of speed, and in the others nothing that was measured. The plain
product of 41 to 48 rows (`tm6`) with a matrix of 12 million values or more (`n * k >= 12,000,000`, `f16` or `bf16`
activations: 16384 x 1024, 12288 x 2048, 6144 x 3072; the planner gives 41 to 48 rows to this kernel only for such
matrices, and to the tile kernel for the others) is about 5 to 10 % slower than with the 21.5 KB of threadgroup memory
that the kernel had before the arrays were made smaller, and as fast as the base, the version before the fused work. In
the A/B runs of the two reviews (the shaders compiled in one process and run alternately, the GPU time per product; the
GPU was never quiet, so the numbers are indicative) the median of the ratio to the larger kernel was 1.05, 1.01, 1.10
and 1.08 in four sessions (cells from 1.01 to 1.14), and 0.99 to 1.07 of the time of the base. Why the larger kernel was
faster is not established: a copy of the new kernel padded to the old size had the old speed in two of three sessions, so
the occupancy that the larger arrays cause is part of the explanation and not all of it. The cells of the first
measurement that showed 1.2 times as long (matrices of 4096 and 6144 rows with K = 1024) were kernels that the benchmark
forced: the planner sends those matrices to the tile kernel. Where `tm6` is planned at all it is on the GPUs of generations
15 and 16 and on an M5 (generation 17) for what the accelerators do not take: with the accelerators the products that their
kernels cover (4 rows and more, not `bf16` activations) go to them and never reach `tm6`. The other kernels, the
products with the norm (`tm5` and `tm6`) and with the gated activation among them, ran at 0.94 to 1.04 of the time
before the change (medians 0.98 to 1.02).

### The few-vector kernel under the validation layers

The matrix-vector kernel of a decode step (`affine_qmv_few_*`: one to three rows of activations with the norm, the
bias, the activation, the gated activation and the residual fused around the product) uses no accelerators and no
threadgroup memory, and under `MTL_SHADER_VALIDATION=1` it still gave results that differed from run to run in its
first version, which unrolled the four steps of a chunk of 32 values for every product. The host gives the kernel one
row with any fusion, two rows without the norm and without the gated activation, and three rows only where no other
kernel can take the product (`FEW_MAX_ROWS_NORM`, `FEW_MAX_ROWS`, `FEW_MAX_ROWS_ALONE`); the instances for two and
three rows with a norm or the gated activation exist, and only a caller that names the kernel runs them (the crate's
own tests: a forced plan is crate-private; a line of a manifest can name the pipeline, which prewarm only creates):
those products are called "by name" below, the others "the host's". What was measured on an M5 Max (macOS 26.7.1,
Xcode 27.2), always with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 CANDLE_METAL_DISABLE_NAX=1
CANDLE_METAL_POISON=nan` unless it says otherwise, products that differ meaning that two of their runs have a
different bit:

| | first version (four steps unrolled) | now |
|---|---|---|
| `few_kernels_give_the_same_bits_run_after_run`: the host's 324 of the 648 products (3 dtypes, 3, 4, 6 and 8 bits, 9 fusions, 131 and 1536 columns, 1 to 3 rows), 20 runs each | (all 648:) 15, 14 and 12 products differ (3 invocations) | none; none in 100 or 300 runs of each in 31 invocations (1,198,800 runs: on a quiet machine, beside three big GPU loops, beside memory churn, beside busy CPUs), 3 of them (291,600 runs) with the libraries compiled ahead of time |
| `few_kernels_by_name_give_the_same_bits_run_after_run`: the other 324 (2 and 3 rows with a norm or the gated activation, 3 rows at 1536 columns), 20 runs each | (the same invocations) | one product, below; none other in 31 invocations of 100 or 300 runs; the first version's structure (every step unrolled, a mutant) fails it in 3 of 3 invocations (8 to 10 other products differ) and does not fail the host's test (0 of 3; hunts of 1120 of the host's products under that mutant, 50 to 100 runs each, up to 24576 columns and K = 3072, found one that differs: the products that differ most are by name) |
| `precompiled_few_kernels_give_bit_identical_products` as it was (bit for bit), repeated | 1 of 40 invocations failed (and 1 of 13 in an earlier series) | 0 of 40 |
| 2 and 3 rows, 6144 columns, K = 1024, every dtype, bit width and fusion (216 products, 6 runs each, a sweep) | 118 product-sweeps of 1512 differ (`f32` 3 rows 23 of 108, `bf16` 11, `f16` 8; `f32` 2 rows 8, `f16` 1, `bf16` 0) | 0 of 1296 |
| 1 row, 1536 to 24576 columns, K = 896 to 3072, every dtype, bit width and fusion (324 products, 8 runs each, a sweep), without the gated activation | 0 of 5400 | 0 of 5184 |
| the same with the gated activation | 20 of 2700, all `f32` with 3 bits and the norm (20 of 75 sweeps of that product) | 0 of 6804 |

**One product that the host never gives the kernel still gives a wrong value in some runs, and only under the shader
validation:** three rows with a norm and the gated activation, `f32` activations and 3 bits (with and without a
residual; found at group size 64, 1536 columns, K = 1024). In such a run one value of the 4608 differs from what the
other runs give, always a value of the third row (15 of 15 wrong runs whose element was looked at): two runs of the
same product gave 0.087 and 0, 2.30 and 79626.9, -3.68 and -3391545, or -2.66 and -1.43 for it, and the layers report
nothing. How often depends on what else the machine does. Targeted hunts of the four products of 3 rows, `f32`, 3
bits, 1536 columns with the gated activation (with and without the norm and the residual; only the two with the norm
ever gave a wrong value):

| the hunt, 3000 runs of each of the 4 products (runs of the two with the norm that gave a wrong value) | the layers on | no layers |
|---|---|---|
| a quiet machine | 0 of 18,000 | 0 of 18,000 |
| beside three loops of 4096 x 4096 matmuls | 7 of 18,000 | 0 of 18,000 |
| beside three loops of small matmuls | 0 of 18,000 | 0 of 18,000 |
| beside two more copies of the hunt | 1 of 54,000 | 0 of 54,000 |
| beside three loops of 4096 x 4096 matmuls, 30000 runs of each product | 34 of 60,000 | 0 of 60,000 |
| beside three loops of 4096 x 4096 matmuls, with only `MTL_DEBUG_LAYER=1` | 0 of 18,000 | |
| beside three loops of 4096 x 4096 matmuls, with only `MTL_SHADER_VALIDATION=1` | 15 of 18,000 | |

It was seen only with the shader validation (`MTL_SHADER_VALIDATION=1`: the debug layer alone gave none), and in these
hunts only while other processes ran big matmuls on the GPU; an earlier session of hunts (the state of the GPU was not
recorded) found it in 35 and 29 of 2999 runs of the two products. The kernel has no atomics, no threadgroup memory and
no race, so what differs between two runs is what the layer's instrumented build of it does. The 100-run matrix of the
648 products ran this product 99 times with and 99 times without a residual and failed accordingly in some invocations
and not in others: in 3 of 3 invocations of one review, in 4 of 20 beside three busy processes (2 of 12 with the
library compiled from source, 2 of 8 with the ones compiled ahead of time), in 0 of 13 on a quiet one, in 1 of 1 and 0
of 2 in others; the by-name test of this section, which runs the product with the same 100 or 300 runs, reported it in
3 of its 31 invocations, all beside three loops of big matmuls: 2 of the 3 with 300 runs of each product and the
libraries compiled ahead of time, 1 of the 10 with 100 runs; none of the 18 on a quiet machine, beside memory churn,
beside busy CPUs or beside the crate's own tests. No other product differed in those hunts and invocations, nor in
hunts of three rows with the gated activation at 2, 4, 6 and 8 bits (`f32`) and at 3 bits (`f16`, `bf16`), of three
rows with the norm alone, and of two rows with the gated activation (1000 to 3000 runs of each product). The host
cannot give the kernel this product (a norm or the gated activation only with one row, `FEW_MAX_ROWS_NORM`), and only
the planner makes the plan of a product outside the crate's tests, so no product of a model runs it; the tests name
it.

The wrong values of the first version (a few to hundreds of the 4608 of a product, a different set in every run) are
zeros, or numbers of the size of 1e-41 whose bits (`0x1100`, `0x6100`, `0xC100` in a probe whose result must be 1024,
2048 and 3072) look like the low half of an address, or other wrong numbers; for one product of the first version
(`f32`, 4 bits, 3 rows, the norm, a bias, SiLU and a residual) the layer also reports, once per run, an invalid load
at offset 0 of an unnamed buffer of 4 bytes (a scalar argument of the kernel, which reads it there), and none for the
kernel as it is. The same kernel without the layer is deterministic (64800 runs of the 648 products) and matches the
f64 reference (`few_kernels_match_the_reference_everywhere`, 27216 products). What the layer's build does is not known
beyond this, found with those products and with a probe (weights of 1, activations 1, 2 and 3):

* not the registers: the kernel's pipelines allow 1024 threads per threadgroup with and without the layer
  (`maxTotalThreadsPerThreadgroup`) and a Metal System Trace of the probe shows no spill;
* `MTL_DEBUG_LAYER=1` alone is fine (0 of 40 runs of the probe). Of the shader validation's checks the one for resource
  usage matters: `MTL_SHADER_VALIDATION_RESOURCE_USAGE=0` took the probe (`f32`, 3 bits, 3 rows, 6144 columns) from 19 to
  26 of 40 runs with wrong values to 1, and halved the sweep above (28 of 648 products against 51); with
  `..._GLOBAL_MEMORY=0` it was worse (40 of 40), and `..._THREADGROUP_MEMORY=0`, `..._STACK_OVERFLOW=0`,
  `..._TEXTURE_USAGE=0` and `..._FAIL_MODE=allow` changed nothing;
* what makes it go away is the shape of the loop: a body of one step (8 values of the chunk, the weights decoded by
  constant shifts) that stays a loop gave none, two steps per pass a third of what four gave (23 of 864 against 67),
  scalar loads of the activations nearly none (4 of 648 against 51); other widths of the loads (`vec4`, `uint4`,
  packed vectors), `max_total_threads_per_threadgroup`, a barrier between the steps (twice as many with
  `mem_device`), a rolled loop with a different order of the work, and other ways of reducing or storing the result
  changed nothing or a little.

The kernel therefore keeps the loop over the steps a loop where the layer's build did wrong: **one pass of one step,
four times, for two and more rows, two passes of two steps for the gated activation**, and unrolled only for one row
without the gated activation, the matrix-vector product of a decode step: the same code, the same bits and the same
time as in the first version. The cost: the gated activation is faster (6144 x 1024, 4 bits 10.6 microseconds against
9.2; 12288 x 2048, 3 bits 27.4 against 25.1), two rows keep a smaller lead over the simdgroup-matrix kernel (1024 x
2048 with a residual 5.6 against 6.2 microseconds for it; unrolled it was 4.5) and three rows have none (7.0 against
6.4), so the host gives three rows to the kernel only where the simdgroup-matrix kernel cannot take the product
(`FEW_MAX_ROWS`; the instance for three rows stays, and the tests run it by name, with a norm and the gated activation
too). What is not shown: that the unrolled kernel of one row cannot give a wrong value under the layer. It did not in
10584 products (5400 + 5184, 6 to 8 runs of each), which makes its rate lower than 3 in 10000 products with 95 percent
confidence, and the tests below are how to look again. Neither is it shown that no product of the host differs at a
rate that these runs cannot see: they did not differ in 1,198,800 runs of the test, 615,600 of them beside three big
GPU loops, which bounds their rate below 1 in about 205,200 runs (95 percent confidence); the known by-name product
differs in about 1 run of 1,900 there. The times are those of `examples/affine_benchmarks.rs --op fused` (GPU time of
a dependent product in a chain of 48, best of 3 rounds, on a machine at load 159: indicative).

`few_kernels_give_the_same_bits_run_after_run` is the test of the host's products under the layers, the contract of
this section: `CANDLE_METAL_TEST_RUNS=100 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 CANDLE_METAL_DISABLE_NAX=1
CANDLE_METAL_POISON=nan cargo test --release --lib -- --exact
affine_quantized_tests::few::few_kernels_give_the_same_bits_run_after_run` (324 products, 32400 runs: 13 to 35 seconds
on a quiet machine, 60 to 100 seconds beside three big GPU loops).
`few_kernels_by_name_give_the_same_bits_run_after_run` takes the other 324 products the same way: it prints how many
differ, lets the known product above pass and fails for every other one, which is what a kernel that unrolls its steps
again does; name both after `--exact` to keep an eye on the structure of the kernel. A CI that asks every one of the
648 products of the first matrix for the same bits in 100 runs fails now and then for the known product, whatever the
kernel does for the products of a model. `few_kernels_give_the_same_bits_when_compiled_anew` (ignored: a pipeline
compiled for every run) takes both kinds of products for one and three rows, the known one allowed. (Under the layer
`precompiled_few_kernels_give_bit_identical_products` compares both builds with the f64 reference instead of bit for
bit: two instrumented builds of one source are not promised to agree.)

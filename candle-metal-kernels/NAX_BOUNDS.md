# Do the neural-accelerator kernels read or write outside of their buffers?

The kernels of `affine_quantized_nax.metal` (the matrix-vector kernel `affine_qmv_nax`, the tile kernel
`affine_qmm_t_nax`) and of `gemm_nax.metal` (the dense product) run on the tensor operations of the neural accelerators
(`mpp::tensor_ops::matmul2d`, Metal 4, GPUs of generation 17, macOS 26.2 and later). Under Metal's shader validation layer
(`MTL_SHADER_VALIDATION=1`) the matrix-vector kernel is reported to load and store outside of its buffers, and its
results are wrong. This document says what was found out and how to check it again.

## The answer

**No access outside of a buffer was found.** In 27,324 products of every format, shape and fusion that was tried, every
access that the source of the kernels expresses (all 32 of them, instrumented in copies of the shipped kernels) is inside
its buffer, and the shipped kernels change no byte outside of their result in a 96 MB arena. The reports of the layer are,
as far as these tests can tell, the layer's own build of the kernel doing that (the same source never does, without the
layer), and the layer gives wrong results for kernels that do not use the accelerators at all. What the tests cannot
show stays with this answer: that the GPU code that the compiler makes from the source has no load that the source does
not have (a hoisted load reads zero or a neighbour here, and nothing reports it), that shapes and formats that were not
tried are safe, and why the layer fails (its cause is not established, and the report for Apple was not sent). So this is
no proof that the kernels are right, as the reports of the layer are none that they are wrong.

| kernel | what the layer reports | verdict |
|---|---|---|
| `affine_qmv_nax` (matrix-vector) | "Invalid device store" at the store of the result and "Invalid device load" at the read of the residual of the gated activation, at offsets of 37 MB to 5.3 GB in buffers of 300 KB to 2.6 MB; results that differ from run to run | the layer's instrumented build forms wrong addresses; **no access outside of a buffer was found in the kernel** |
| `affine_qmm_t_nax` (tile) | wrong values (about 0.1 % of the result, 8 bit, 32 rows per tile, 513 or more rows and N = 1000: 12 different results in 12 runs), once "Invalid device store" at an offset of 6.6 MB in a buffer of 270 KB | same: **no access outside of a buffer was found in the kernel** |
| `gemm_nax_nt` (dense) | no "Invalid" report in 6 scans of 40 products (up to 2048 rows and 16384 columns, 8 runs each, the default checks and `RESOURCE_USAGE=0`); yet 1 to 2 products of 40 gave a different result in some of the runs of 1 to 2 of the 6 scans (257 rows, N = 1000, K = 192 among them): results that differ **without any report** | not an address that the layer names; the layer seems to mis-execute the cooperative tensor code here, which is not proven either: **no access outside of a buffer was found** |

(Apple M5 Max `applegpu_g17s`, macOS 26.7.1 (25G241), Xcode 27.2, Metal toolchain 27B47, Metal 4.0 sources compiled at
run time as the crate does; the same with the sources compiled ahead of time with `xcrun metal -std=metal4.0
-mmacosx-version-min=26.2`.)

## What the layer says, and where

`MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` (with `MTL_SHADER_VALIDATION_RESOURCE_USAGE=0` most
of the time: an earlier scan of 120 products, 8 times over, found 7 unstable products with the default checks and 67 with it
set to 0):

```
Invalid device store at offset 73540096, executing kernel function: "affine_qmv_nax_wk8_bn32"
buffer: <unnamed>, length:288768
pipeline: "(null)", UID: "786B96AD8DA1E0A1DFE60685A02D69277948575C90AAF3434AB3324E7295A77A" encoder: "0", dispatch: 0
	* frame #0: affine_qmv_nax<8, 32>() - /program_source:600:51
```

The source is the run-time compiled text (4 lines of `#define`s and an empty line come first: file line = reported
line - 5). Every report of the matrix-vector kernel in all the runs is one of two statements, both in the epilogue that
simdgroup 0 runs after the multiplies and the reduction through threadgroup memory:

| reported | file line (`c8ff9345`) | statement | offsets seen |
|---|---|---|---|
| `600:51` (`affine_qmv_nax<8, 32>`) | 595:51 | `*(device vec<T, 4>*)(y + out_row + col) = v;` (the result) | 36 MB to 5.3 GB, buffers of 288768 to 800768 bytes |
| `574:26` (`affine_qmv_nax<4, 32>`) | 569:26 | `out += float(res[... + out_row + y_col + coord.x + j]);` (residual of the gated activation) | 0.5 MB to 52 MB, buffers of 356352 and 2629632 bytes |

(The two lines are 4 further down in the source after the guard of the gated epilogue: 599:51 and 573:26.)

The loads of x, the weights, the scales and the biases in the main loop are never reported. Of 25 offsets of stores that
were collected, 25 are multiples of 64 bytes (a real column offset: `col` is a multiple of 32 for the lanes that the layer
names), 24 are below 2^32 and none is below 36 MB; the real offsets are all below the length of the buffer. The
instrumented build forms wrong addresses, and always in the same way: bits 16 to 31 of the address are wrong and the
rest is right (the buffer of a run of the reproduction below is at `0x6100012f0000`; its reported stores are at
`0x6100702f0140`, `0x6100bacf01c0`, `0x6100956f0040`, `0x610005c94080`, ..., 30 of 30 with bits 32 to 47 of the buffer
and a low part that is a multiple of 64, the column of a lane): a 16-bit value takes the place of the middle of the
address.

## What a GPU does for an access outside of every buffer (why there is no guard page)

The obvious ground truth is a guard page: buffers (`newBufferWithBytesNoCopy` over `mmap`ed pages) that end where the GPU
address space is unmapped, so that a kernel that touches the page behind them faults. On the systems that have these
accelerators that does not work:
`gpu_does_not_fault_on_invalid_addresses` (and small Swift programs for the language versions 3.0 to 4.0, with and without
`errorOptions`, and with `MTL_SHADER_VALIDATION_FAIL_MODE=allow`) shows that a load from an address just behind a
buffer, 1 TB away, before it, or from address 0 or `0xdead00000000` **returns zero**, and a store **is dropped**, and the
command buffer completes without error. The negative control of the guard-page method (a deliberately outside access
must fault) fails, so the method cannot see anything here, and an access outside of a buffer cannot make a command buffer
fail on these systems (it still is undefined: the neighbour of a buffer in a heap is mapped, a store lands in it).

## How it was settled

All in `src/affine_quantized_tests/nax_bounds.rs` (and `nax_bounds/patches.rs`), run by `cargo test --lib nax_bounds`.

1. **A check at every access, in the kernels as they run.** Text patches of the shipped sources (every patch is asserted
   to match exactly, so that a kernel that changes makes the test fail instead of going unchecked; the kernels themselves
   are not changed) put a check at every load and store of device memory (26 sites) and of threadgroup memory (6 sites):
   the address of each access of each thread is compared with the extent of the buffer (or array) it must stay in and
   with the alignment it needs; a violation is counted per site in a report buffer, with the first offender
   (threadgroup, simdgroup, lane, offset). They run without any validation layer, on the real kernels with the multiplies
   of the accelerators. The arrays of threadgroup memory of these builds start as NaN, so that a read of what no thread
   wrote (the padding of the rows of the decoded tile, the unused slots of the partial results) shows in the results (its
   negative control: `a_read_of_unwritten_threadgroup_memory_shows_in_the_result`). An audit of the patched sources
   (`every_access_of_the_kernels_is_checked`) asserts that every access of device or threadgroup memory in them is
   checked or is in a helper whose callers check the pointer; it finds the 45 lines of the shipped sources that access memory (the
   negative control of the audit).
2. **Negative control of the checks.** The same builds with one site displaced (`mut_site`, `mut_bytes`) by 2^40 bytes,
   -2^40 or 2 bytes: for each of the 32 sites the check of that site, and only it, reports (`displaced_*_sites_are_reported`).
   This proves for every site that the check is reached by a product and can see.
3. **The matrices** (`affine_kernels_stay_in_bounds_full`, `gemm_nax_stays_in_bounds_full`; the `_quick` versions run by
   default): matrix-vector kernel (4 configurations of simdgroups and columns) and tile kernel (2 tiles), 2 to 8 bits,
   groups of 32 to 128, `f16` / `bf16` / `f32` activations and `f16` / `bf16` / `f32` scales, every fusion (norm with
   both orders, bias, GELU, SiLU, gated, residual, all of them), 1 to 513 rows (every residue modulo 16, 32 and 64), N and K
   from the smallest the kernel takes (N = 1 for the tile kernel, K = 64 or 128) to 2049 and 1536, buffers at offsets of
   0 to 1 KB inside poisoned windows; the dense product with batches, shared right matrices, strides larger than K,
   8 to 2049 columns, both tiles, `f16` and `bf16`. Every product is run with the checks (poisoned and with clean
   surroundings of the operands) and by the shipped kernel: no report, the surroundings of the result untouched, the
   result independent of the surroundings and the same bits as the shipped kernel (up to a rounding of the
   normalization of 4 half ulps or 2 TF32 units of the rms for the 164 products where the checks change the
   compiled code of an `f32` normalization).
   Every number of rows and of columns is run too (`every_row_and_column_count_stays_in_bounds_*`: 1 to 300 rows for six
   kernels and formats, 1 to 300 columns for the tile kernel, rows and columns of the dense product with both tiles and
   both dtypes: 5100 products). And the planner is tested against the kernels' preconditions
   (`the_planner_gives_the_kernels_of_the_accelerators_only_shapes_they_cover`: 50000 random products, every NAX
   kernel it names has a K, an N and a format that the kernel covers).
   The last run of the full ones: `affine_kernels_stay_in_bounds_full` 16224 products (13104 matrix-vector, 3120 tile), 164 of
   them with a rounding difference to the shipped kernel and no other problem; `gemm_nax_stays_in_bounds_full` 6000
   products, no problem; `every_row_and_column_count_stays_in_bounds_full` 5100 products, no problem.
4. **A large arena** (`shipped_kernels_store_only_in_the_result`): the operands of products with many threadgroups (the
   configurations where the layer's build is wrong) inside ONE buffer of 96 MB filled with 0xFF, a megabyte or more
   apart, run by the shipped kernels (no checks, no layer): not a byte outside of the result changed, in 11 products.
5. **The layer as a second opinion on a build where it mostly works** (`nax_kernels_under_shader_validation`, children
   run under `MTL_SHADER_VALIDATION=1`): with the multiplies of the accelerators replaced by plain multiply-adds on the
   same fragments (the same addresses, loads, stores and control flow, no cooperative tensors) the layer reports no
   access of DEVICE memory in any run, with the default checks and with `RESOURCE_USAGE=0`, over the same kinds of
   products; with one access site displaced outside of its buffer it reports it (7 of 7 sites). The exact
   configurations where the shipped kernel fails (94 rows, N = 1536, K = 1024, 4 bit; 513 rows, N = 1000, K = 192, 8 bit)
   are stable on that build and give the same results under the layer as without it. What the layer still reports on
   that build, in about half of the runs of the children, is an "Invalid threadgroup store" at the one store of the partial
   results into the 16 KB array of the kernel with 8 simdgroups and 32 columns, at offsets of 37124 and 20451620 in an
   array of 16128 bytes: the checks of this module see the index inside of the array every time, and the kernels of
   every GPU with 18 to 21 KB of threadgroup memory get the same reports (below), so it is the layer's.

Together: the addresses of the kernels as written are inside of their buffers (1, 3), the checks see what they should
(2), the compiled kernels that run never write outside of the result (4), and the layer finds no access of device
memory outside of a buffer when the cooperative tensors are taken out of the same code (5).

What this does not show: that the GPU code, which the compiler of the system makes from the source and which cannot be
read here, has no load that the source does not have (a compiler may hoist a load above its condition); such a load
reads zero or a neighbour here, and the layer, which instruments that code, finds none on the build without the
multiplies. And only the grids that were tried: up to 49152 columns and 1500 rows.

## What the layer does to the kernels

* It needs the multiplies of the accelerators in the kernel, **and** the instrumentation of threadgroup memory **and**
  of global memory: with `MTL_SHADER_VALIDATION_THREADGROUP_MEMORY=0` or `MTL_SHADER_VALIDATION_GLOBAL_MEMORY=0` nothing
  differs; `STACK_OVERFLOW=0`, `TEXTURE_USAGE=0` and `FAIL_MODE=allow` change nothing; `RESOURCE_USAGE=0` makes it
  worse (7 -> 67 unstable products in the scans).
* It depends on the number of threadgroups and on the code: the matrix-vector kernel with 8 simdgroups and 32 columns
  fails from 240 threadgroups of 256 threads (4 bit, K = 1024: 80 rows with N = 1536, 16 rows with N = 12288) and is
  stable at 192; with 4 simdgroups it fails from about 600 threadgroups; with 16 columns per threadgroup never (up to
  1.5 million threads); at 8 bits only with 256 rows. Without the layer the same products give the same bits in 300 of
  300 runs at every size, for 14 configurations of the matrix-vector and the tile kernel (3, 4, 6 and 8 bits, up to
  49152 columns and 1500 rows).
* Removing ANY ONE of the three kinds of loads from the kernel (x, the weights, the scales and biases), or the multiplies,
  or adding the checks of this module, makes the layer's build of it work; it is the shape of the code, not an access.
  The arrays of 64-bit base pointers that the kernel keeps for the rows of the weights, the scales and the biases
  (`wl`, `sl`, `bl`) are what it trips over: with the pointers of the weights, or of the scales and biases, advanced
  once and offset in the loop (as MLX's kernel does) the product of 94 rows, N = 1536, K = 1024 and 4 bits is stable under
  the layer (3 x 20 runs, the same results as without it). That was tried on a copy of the kernel; it is not adopted
  here (it changes the code of the shipped kernels, which would have to be measured again).
* The layer's build of these kernels spills registers to scratch memory (352 to 384 bytes per thread, `xctrace`
  `graphics-compiler-spill-events`), the kernels as shipped do not (none for 3 and 4 bits, 32 and 48 bytes at 8 and 6 bits).
* The kernels that do not use the accelerators (`affine_qmv_mma_*`, the code of MLX's `qmv_mma`) fail under the layer in the
  same way: "Invalid threadgroup store" at offsets such as 4294964244 and 24215556 in `affine_qmv_mma_wk8_tm5/tm6`
  (17.9 and 21.5 KB of threadgroup memory, doubled by the layer past the 32 KB that a threadgroup may have), and
  "Invalid device load" at `program_source:0:0`; of 580 products, 11 to 22 give different results from run to run with
  the default checks and 0 to 20 with `RESOURCE_USAGE=0`, the plain product of 48 rows among them, and the fused norm
  with `f32` at 28 to 32 rows (the ignored test `layer_child_without_the_accelerators` prints the count and the
  products; default checks, 19 measurements: 13 with 28 reports, 15, 17 and 20, then 18 after the change named below,
  19 to 22 in four runs of the two independent reviews and 11 to 18, median 14, in ten runs of the final tree;
  `RESOURCE_USAGE=0`: 8 to 20 earlier and 0 to 3 in six runs of the final tree, where the layer also reports fewer
  addresses; the count changes from session to session). Those two kernels have 9.0 and 10.8 KB (10.1 and 12.1 KB with a norm) since
  the sums of squares of the norm got an array of their own, which a kernel without the norm does not carry (it was
  in the array of the partial results of every kernel; the plain `tm6` product of 41 to 48 rows with a matrix of 12
  million values or more is about 5 to 10 % slower than before, and as fast as the base: README, "What the smaller
  arrays cost"); that ends the abort of `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (the second doubles
  the memory, the first ends the process above 32 KB; neither alone aborts) and not the instability: the same scan finds 18 (default checks)
  and 19 (`RESOURCE_USAGE=0`) of 580 unstable products, 20 and 20 before the change in the same session. Product by
  product, with a program that is not part of the tree (it runs the shader of the base, the version before the fused
  work, and the one of this tree side by side, so it needs both; the scan above is what the tree can repeat; plain
  `f16` products of 2048 x 1024, every format of 2 to 8 bits with groups of 32 to 128, each run compared bit for bit with
  one without the layers): up to 32 rows nothing differs under `MTL_SHADER_VALIDATION=1` on either version, and
  with 33 to 48 rows (the `tm5` and `tm6` kernels, which spill 80 to 96 and 144 bytes of registers per thread in the
  system's own compile) products differ from run to run on the base as well (its 4 bit `tm6`, 41 and 48 rows: 19 to 20 of 20
  runs for every group; about 4 % of the threadgroups are wrong in all their rows; the more threadgroups the more runs
  differ). On this tree the 3 bit `tm5` (33 and 40 rows) also differs, in 12 to 20 of 20 runs, which the base's does not
  (0 of 20): it is the new epilogue of the kernel, the shape of the code (the base's epilogue on the rest of this tree
  is stable; other forms of the epilogue move the instability to other fusions and bit widths). Not every kernel that
  spills is unstable (the base's 3 bit `tm5` and `tm6` are not); the cause is not established.
* MLX 0.32.5's own neural-accelerator kernels (`affine_qmv_nax` with 4 to 16 rows and N up to 32768, `qmm_t_nax`, 99
  shapes, 3, 4, 6 and 8 bits, up to 1500 rows) are not reported and are stable under the layer: 10 runs of
  `mx.quantized_matmul` per shape, equal bits, no "Invalid" line, with `mlx==0.32.5` (whose NAX kernels the M5 uses
  for these shapes; `qmv_nax` for 4 to 16 rows, N >= 512, K >= 1024, `qmm_t_nax` above):
  ```python
  import numpy as np, mlx.core as mx
  rng = np.random.default_rng(0)
  w = mx.array(rng.standard_normal((n, k)).astype(np.float32)).astype(mx.float16)
  wq, s, b = mx.quantize(w, group_size=64, bits=bits)
  x = mx.array(rng.standard_normal((m, k)).astype(np.float32)).astype(mx.float16)
  ys = []
  for _ in range(10):
      y = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=bits); mx.eval(y)
      ys.append(np.array(y.astype(mx.float32)))
  assert all((ys[0] == v).all() for v in ys)    # run under MTL_SHADER_VALIDATION=1 [...]
  ```
  They are smaller kernels around the same multiplies, so this says only that the layer does not fail for every kernel
  that uses them. (Not the size of the threadgroup memory either: our kernel with the 14336 bytes of `Ps` that MLX's has
  is as unstable.)

So the layer cannot be used as the arbiter for the kernels that this crate has: run the validation layers with
`CANDLE_METAL_DISABLE_NAX=1` and not for the simdgroup-matrix kernels with more than 16 KB of threadgroup memory, and
use this module for the accelerators.

## Other findings

* `affine_qmv_nax<_, 16>` named `D[1]`, the second fragment that it does not have, in the epilogue of the gated activation
  (a compiler warning `-Warray-bounds`; unreachable, the host runs the gated activation with 32 columns only). It is
  guarded now (`if constexpr (TN >= 2)`); the compiled kernels with 32 columns are byte for byte the same (the AIR of
  `affine_qmv_nax_wk8_bn32` and `wk4_bn32` has the same hash before and after).
* The kernels need `x`, the packed weights and the norm weight at 16-byte aligned addresses and the result at 8 (16 for
  `f32`) bytes; the checks count a misaligned access as a violation. `candle_nn::affine` copies activations that are
  not 32-byte aligned; the packed weights start at rows of the matrix, which are a multiple of 16 bytes long for the
  matrix-vector kernel (K a multiple of 128).

## Re-running

```
cd candle-metal-kernels
cargo test --lib nax_bounds                                       # the checks, 10 tests, about a minute
cargo test --lib -- --ignored --nocapture affine_kernels_stay_in_bounds_full gemm_nax_stays_in_bounds_full
                                                                  # (CANDLE_METAL_NAX_BOUNDS_SEED, _PER_PIPELINE and
                                                                  # _PER_TILE change the matrix; _SWEEP the sweeps)
cargo test --lib -- --ignored --nocapture nax_kernels_under_shader_validation   # children under the layer, ten minutes
cargo test --lib -- --ignored --nocapture gpu_does_not_fault_on_invalid_addresses
MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_RESOURCE_USAGE=0 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  cargo test --lib -- --ignored --nocapture nax_vector_kernel_under_shader_validation   # the unstable product
```

(The tests that need the accelerators skip where there are none.)

## Text for a Feedback report to Apple (not sent)

**Title**: Metal shader validation (`MTL_SHADER_VALIDATION=1`) corrupts the results of a compute kernel that uses
`mpp::tensor_ops::matmul2d` and threadgroup memory: "Invalid device store" at offsets of gigabytes, results differ
from run to run.

**Environment**: MacBook Pro, Apple M5 Max (`applegpu_g17s`), macOS 26.7.1 (25G241), Xcode 27.2 (27B52), Metal toolchain
27B47 (`metal` 32023.922.4); the kernel is compiled with `newLibraryWithSource` for Metal 4.0 (and with `xcrun metal
-std=metal4.0 -mmacosx-version-min=26.2`: the same).

**Steps**: build and run the attached `repro.swift` (it compiles `kernel.metal`, a 4 bit quantized matrix-vector
product on the tensor operations, 94 x 1536 x 1024, with 8 simdgroups per threadgroup that add their partial results
through 16 KB of threadgroup memory, and runs it 20 times on the same data):
`swiftc -O repro.swift -o repro && ./repro`, then
`MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_RESOURCE_USAGE=0 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 ./repro`
(without `RESOURCE_USAGE=0` it happens less often).

**Expected**: no validation errors; the 20 results are bit for bit the same as without validation.

**Actual**: without validation `0 of 19 runs differ`. With validation 19 of 19 runs differ (5000 to 6000 of 144384
values), and the layer reports `Invalid device store at offset 1239417920 ... buffer: <unnamed>, length:288768 ...
frame #0: affine_qmv_nax<8, 32>() - /program_source:605:51` (the statement is the store of the result,
`*(device vec<T, 4>*)(y + out_row + col) = v`), at offsets that are 4 orders of magnitude outside of the buffer: the
instrumented build forms wrong addresses (bits 16 to 31 of the 48-bit address are replaced by a 16-bit value: the buffer is at
0x6100012f0000, the reported stores at 0x6100702f0140, 0x6100bacf01c0, 0x6100956f0040, ...). The address that the source computes is inside of the buffer for every thread
(checked with an explicit check of every access in the same kernel without the layer, 16000 products, no violation).

**What narrows it down**: it needs both `MTL_SHADER_VALIDATION_GLOBAL_MEMORY` and `MTL_SHADER_VALIDATION_THREADGROUP_MEMORY`
(either one set to 0 makes it work); the multiplies (replaced by plain `fma`s the same kernel is fine, and the results
are right); it needs enough threadgroups (stable below 192 threadgroups of 256 threads, fails from 240; with
`max_total_threads_per_threadgroup` set it still fails); removing any one of the three kinds of loads of the kernel
makes it work, and so does advancing the base pointers of the weights (or of the scales and biases) instead of keeping
them in arrays; the instrumented pipeline spills 352 bytes per thread (`graphics-compiler-spill-events`), the
uninstrumented one does not spill. The same family of misreports ("Invalid threadgroup store at offset 4294964244",
results that differ from run to run) happens in `simdgroup_matrix` kernels that use more than 16 KB of threadgroup
memory (the layer doubles it past the 32 KB limit). MLX's own `affine_qmv_nax` kernels (smaller) are not affected.

Attachments: `repro.swift`, `kernel.metal` (derived from the MIT-licensed neural-accelerator kernels of MLX 0.32.5).

## Corrections

Statements of this series that later measurements show to be wrong and that stay in the history of the branch, in the
message of a commit that was not rewritten. The text of this file and of the README is the corrected one.

The message of the commit `fix(metal): the sums of squares of the fused norm do not enlarge the threadgroup memory of
every simdgroup-matrix kernel` says:

* that "the random dependency chains of candle-nn pass 50 of 50 seeds in each of 4 settings under both layers". With
  both layers and the accelerators off 47 to 48 of 50 seeds pass in each setting (the failures are a 48 rows 4 bit
  product, seed 23, and `f32` products of 10 to 12 rows); 50 of 50 is what the settings give without the layers (README,
  "The Metal validation layers and the neural-accelerator kernels").
* that the plain products are stable under `MTL_SHADER_VALIDATION=1` alone and that none is unstable "on the base". That
  is what a scan of 96 small products found. At the sizes of a model, with 33 to 48 rows, the 4 bit `tm6` of the base is
  unstable in 19 to 20 of 20 runs and the 3 bit `tm5` of this tree in 12 to 20 of 20 (above).
* that "Metal's debug layer counts the static threadgroup memory twice and ends the process above 32 KB". The shader
  validation doubles the memory that a pipeline reports and the debug layer checks the limit: the abort needs both
  layers, neither alone aborts (above).
* that the plain `tm6` product is slower than before the change by 1.20 to 1.27 at 41, 44 and 48 rows with N = 4096 and
  6144 and K = 1024. Those cells were kernels that the benchmark forced: the planner sends matrices of fewer than 12
  million values to the tile kernel. Where `tm6` is planned the product is about 5 to 10 % slower than with the larger
  arrays, and as fast as the base (README, "What the smaller arrays cost").

The later commits `docs(metal): the instability of the simdgroup-matrix kernels under the validation layers is measured
at production sizes` and `docs(metal): the random dependency chains under both layers fail on the kernels that the
README names` carry the corrected numbers.

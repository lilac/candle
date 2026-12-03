#!/usr/bin/env python3
"""Generates the golden fixtures of candle-nn/tests/affine_tests.rs from Python MLX.

The fixtures are the ground truth for the MLX-affine quantization module (`candle_nn::affine`):

* ``quant.safetensors``   - ``mx.quantize`` outputs (packed words, scales, biases) for F16/BF16/F32
  inputs, every supported bit width and group size, on random and adversarial data.
* ``dequant.safetensors`` - ``mx.dequantize`` outputs for every (scale dtype, output dtype) pair.
* ``matmul.safetensors``  - ``mx.quantized_matmul(transpose=True)`` outputs, plus the tensors needed
  to recompute an f64 reference.

All values are produced by the default MLX device, the Apple GPU: the CPU backend of MLX rounds
quantization ties to even and dequantizes with an unfused multiply-add, i.e. it is a *different*
oracle. The script refuses to run on anything but the GPU. Everything is deterministic (fixed seeds).

Usage (from this directory):  /path/to/venv/bin/python gen_goldens.py
"""

import hashlib
import os
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DTYPES = {"f16": mx.float16, "bf16": mx.bfloat16, "f32": mx.float32}
BITS = [1, 2, 3, 4, 5, 6, 8]
GROUPS = [32, 64, 128]

if mx.default_device() != mx.gpu:
    sys.exit("these fixtures must be generated on the MLX GPU backend (see the module docstring)")


def cfg(dtype, bits, group):
    return f"{dtype}.b{bits}.g{group}"


def adversarial_rows(rng, k, wide):
    """Rows that stress the quantizer. `wide` adds magnitudes only F32 and BF16 can hold."""
    gens = [
        lambda m: np.zeros(m),  # all zero
        lambda m: np.full(m, 0.37),  # constant positive
        lambda m: np.full(m, -0.37),  # constant negative
        lambda m: np.full(m, 1e-8),  # tiny constant
        lambda m: rng.standard_normal(m) * 1e-8,  # tiny random
        lambda m: rng.standard_normal(m) * 1e-20,  # far below the scale floor
        lambda m: np.clip(rng.standard_normal(m) * 3e4, -6e4, 6e4),  # near the F16 limit
        lambda m: -np.abs(rng.standard_normal(m)) - 1,  # negative only
        lambda m: np.abs(rng.standard_normal(m)) + 1,  # positive only
        lambda m: np.where(np.arange(m) == 3, 100.0, rng.standard_normal(m) * 0.01),  # outlier
        lambda m: np.where(np.arange(m) % 2 == 0, 1.0, -1.0),  # |min| == |max|
        lambda m: np.arange(m) / (m - 1) * 3.0,  # ramp: many exact ties for few bits
        lambda m: (np.arange(m) % 7 - 3) * 0.5,  # half integers
        lambda m: np.where(np.arange(m) == 0, -0.0, 0.0),  # negative zero
        lambda m: np.where(np.arange(m) == 0, 1e-3, 0.0),  # one non-zero value
        lambda m: rng.integers(-8, 8, m).astype(np.float64),  # integer valued
        lambda m: rng.integers(0, 2, m).astype(np.float64),  # binary
        lambda m: rng.standard_normal(m) * 6e-5,  # F16 subnormal range
    ]
    if wide:
        gens += [
            lambda m: rng.standard_normal(m) * 1e30,  # huge
            lambda m: rng.standard_normal(m) * 1e-30,  # tiny, normal in F32
            lambda m: rng.standard_normal(m) * 1e-39,  # F32 subnormal
            lambda m: np.where(np.arange(m) % 2 == 0, 1e-39, -3e-39) * rng.uniform(0.2, 1, m),
            lambda m: np.where(np.arange(m) % 2 == 0, 5e-39, -2e-39) * rng.uniform(0.2, 1, m),
            lambda m: np.where(np.arange(m) == 0, 3e38, -3e38),  # range overflows F32
        ]
    # Every group of 32 values is drawn independently so that groups differ within a row.
    rows = [np.concatenate([g(32) for _ in range(k // 32)]) for g in gens]
    return np.stack(rows).astype(np.float32)


def random_rows(rng, n, k):
    """Gaussian rows with a per-row scale and offset (non-zero-mean groups)."""
    scale = 10.0 ** rng.uniform(-2.0, 1.0, size=(n, 1))
    offset = rng.standard_normal((n, 1)) * rng.choice([0.0, 0.0, 1.0, 5.0], size=(n, 1))
    return (rng.standard_normal((n, k)) * scale + offset).astype(np.float32)


def quantize(w, dtype, bits, group):
    wm = mx.array(w).astype(DTYPES[dtype])
    q, s, b = mx.quantize(wm, group_size=group, bits=bits)
    mx.eval(q, s, b)
    return wm, q, s, b


def save(name, tensors, metadata):
    path = os.path.join(HERE, name)
    mx.save_safetensors(path, tensors, metadata)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    print(f"{name}: {size / 1024:.0f} KiB, sha256 {digest}")
    return size


def main():
    meta = {"generator": "gen_goldens.py", "mlx": mx.__version__, "device": "gpu"}
    total = 0

    # ---- quantize -------------------------------------------------------------------------
    rng = np.random.default_rng(20261203)
    k = 384  # multiple of 32, 64 and 128
    src = np.concatenate([random_rows(rng, 12, k), adversarial_rows(rng, k, wide=False)])
    src_wide = adversarial_rows(rng, k, wide=True)[-6:]
    # The sources are stored in the dtype they are quantized in, as cast by MLX: converting f32
    # subnormals to bf16 flushes them to zero on the GPU, which `half::bf16::from_f32` does not.
    tensors = {}
    for dtype in DTYPES:
        for tag, data in (("", src), ("wide.", src_wide)):
            if tag and dtype == "f16":
                continue
            wm, _, _, _ = quantize(data, dtype, 4, 32)
            tensors[f"{tag}src.{dtype}"] = wm
    for dtype in DTYPES:
        for bits in BITS:
            for group in GROUPS:
                for tag, data in (("", src), ("wide.", src_wide)):
                    if tag and dtype == "f16":
                        continue
                    _, q, s, b = quantize(data, dtype, bits, group)
                    key = tag + cfg(dtype, bits, group)
                    tensors[key + ".w"], tensors[key + ".s"], tensors[key + ".b"] = q, s, b
    total += save("quant.safetensors", tensors, meta)

    # ---- dequantize -----------------------------------------------------------------------
    rng = np.random.default_rng(20261204)
    src = random_rows(rng, 6, 128)
    src[5] = np.where(np.arange(128) % 5 == 0, 40.0, rng.standard_normal(128) * 0.5)
    tensors = {}
    for sdtype in DTYPES:
        wm, _, _, _ = quantize(src, sdtype, 4, 32)
        tensors[f"src.{sdtype}"] = wm
    for sdtype in DTYPES:
        for bits in BITS:
            for group in GROUPS:
                _, q, s, b = quantize(src, sdtype, bits, group)
                key = cfg(sdtype, bits, group)
                tensors[key + ".w"], tensors[key + ".s"], tensors[key + ".b"] = q, s, b
                for odtype, odt in DTYPES.items():
                    d = mx.dequantize(q, s, b, group_size=group, bits=bits, dtype=odt)
                    mx.eval(d)
                    assert d.dtype == odt
                    tensors[key + ".deq_" + odtype] = d
    total += save("dequant.safetensors", tensors, meta)

    # ---- quantized matmul -----------------------------------------------------------------
    rng = np.random.default_rng(20261205)
    shapes = {"k896": (8, 896), "k1024": (4, 1024), "k3072": (4, 3072)}
    x_rows = {"k896": 17, "k1024": 3, "k3072": 3}
    tensors = {}
    for name, (n, k) in shapes.items():
        w = random_rows(rng, n, k)
        x = (rng.standard_normal((x_rows[name], k)) * 10.0 ** rng.uniform(-1, 1, size=(x_rows[name], 1))).astype(np.float32)
        for xd, xdt in DTYPES.items():
            tensors[f"{name}.x.{xd}"] = mx.array(x).astype(xdt)
        if name == "k896":
            combos = [(d, b, g) for d in DTYPES for b in BITS for g in GROUPS]
        else:
            combos = [("f16", b, 64) for b in (4, 8)] + [("f32", b, 128) for b in (3, 6)]
        for dtype, bits, group in combos:
            _, q, s, b = quantize(w, dtype, bits, group)
            xm = mx.array(x).astype(DTYPES[dtype])
            y = mx.quantized_matmul(xm, q, s, b, transpose=True, group_size=group, bits=bits)
            mx.eval(y)
            assert y.dtype == DTYPES[dtype]
            key = f"{name}." + cfg(dtype, bits, group)
            tensors[key + ".w"], tensors[key + ".s"], tensors[key + ".b"], tensors[key + ".y"] = q, s, b, y
        if name == "k896":
            # f32 activations with f16 scales: MLX promotes everything to f32.
            for bits in (4, 6):
                _, q, s, b = quantize(w, "f16", bits, 64)
                y = mx.quantized_matmul(mx.array(x), q, s, b, transpose=True, group_size=64, bits=bits)
                mx.eval(y)
                assert y.dtype == mx.float32
                key = f"{name}.mixed.f32x_f16s.b{bits}.g64"
                tensors[key + ".w"], tensors[key + ".s"], tensors[key + ".b"], tensors[key + ".y"] = q, s, b, y
    total += save("matmul.safetensors", tensors, meta)
    print(f"total: {total / 1024:.0f} KiB")
    assert total < 2 * 1024 * 1024, "fixtures must stay below 2 MB"


if __name__ == "__main__":
    main()

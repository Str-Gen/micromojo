# Pruning run (2026-12-11)

Branch `pruning-run`, from `main` at `61c1132`. Oracle: tinygrad `62d89639d` (HEAD after `git pull --ff-only`; already up to date). Toolchain: mojo 1.2.0, max-core 26.7.0. Host: AMD Ryzen 9 5950X (16C/32T), RTX 5090.

## Part 0: baseline

### Gate

| Command | Result |
|---|---|
| `pixi run --locked test` | pass (tensor, training, trainer) |
| `uv run --script tests/compare_tinygrad.py` | pass (all CPU cases, wrong-value rejections fire) |
| `uv run --script tests/compare_tinygrad.py --gpu-only` | pass (all single-GPU cases on the RTX 5090) |
| `uv run --script scripts/inventory_tinygrad.py --check` | **fails at baseline**: "docs/tinygrad-inventory.tsv is stale". All 34 differing rows are upstream `tinygrad/tensor.py` line numbers shifted by one; no Mojo entry point or test column differs. Not fixed (does not block); the gate for later commits is "same 34 stale rows, no other diff". |
| `build/train_step` (built with `bench-step`'s `mojo build -O3`) | runs on CPU and GPU |

### Step times (ms, median of 5 runs × 20 steps after 2 warm-up steps)

| Run | fwd | bwd | opt | total | all totals | final loss |
|---|---|---|---|---|---|---|
| cpu_mlp | 16.66 | 32.89 | 5.28 | **54.83** | 54.197,54.558,54.832,55.480,55.951 | 1.1945113 |
| cpu_cnn | 15.36 | 20.72 | 0.49 | **36.56** | 36.170,36.480,36.564,36.582,36.672 | 1.8365525 |
| gpu_mlp | 0.20 | 0.32 | 0.14 | **0.66** | 0.616,0.656,0.661,0.665,0.725 | 1.198242 |
| gpu_cnn | 0.47 | 0.54 | 0.06 | **1.08** | 1.025,1.025,1.076,1.100,1.186 | 1.8365389 |

The MLP is 784→2048→2048→10 at batch 512 with AdamW; the CNN is the MNIST-shaped conv net at batch 128.

### Lines in `mojograd/`

```
    36 mojograd/checkpoint.mojo
   164 mojograd/data.mojo
   120 mojograd/datasets.mojo
   199 mojograd/decomposition.mojo
  1018 mojograd/deferred.mojo
   281 mojograd/disk.mojo
   100 mojograd/dtype.mojo
   128 mojograd/einsum.mojo
   752 mojograd/_gemm.mojo
   185 mojograd/_ggml.mojo
   356 mojograd/gguf.mojo
   210 mojograd/indexing.mojo
    74 mojograd/__init__.mojo
   335 mojograd/jit.mojo
   146 mojograd/_keccak.mojo
   444 mojograd/layout.mojo
   476 mojograd/llm.mojo
   275 mojograd/losses.mojo
   723 mojograd/nn.mojo
   610 mojograd/onnx.mojo
   689 mojograd/optim.mojo
   106 mojograd/pointwise.mojo
   448 mojograd/random.mojo
   229 mojograd/reduction.mojo
   176 mojograd/_safe_header.mojo
   236 mojograd/safetensors.mojo
   135 mojograd/sharding.mojo
   166 mojograd/spatial.mojo
   181 mojograd/state.mojo
  2844 mojograd/storage.mojo
  2483 mojograd/tensor.mojo
   258 mojograd/tokenizer.mojo
   185 mojograd/tracking.mojo
   401 mojograd/trainer.mojo
  1587 mojograd/typed_tensor.mojo
    67 mojograd/variable.mojo
 16823 total
```

## Before / after

Final numbers at HEAD of `pruning-run` (same machine, same build command, median of 5 runs × 20 steps).

### Gate

| Command | Baseline | Final |
|---|---|---|
| `pixi run --locked test` | pass | pass (now includes the captured AdamW tests) |
| `compare_tinygrad.py` (CPU) | pass, 66 PASS lines | pass, 66 PASS lines, 0 failures |
| `compare_tinygrad.py --gpu-only` | pass, 64 PASS lines | pass, 64 PASS lines, 0 failures |
| `inventory_tinygrad.py --check` | stale, 34 upstream line-number rows | stale, the same 34 rows, nothing else |
| `build/train_step` CPU/GPU, MLP/CNN | runs | runs; final losses bit-identical to baseline |

No fixture tolerance was changed. Every commit on the branch ran this gate and recorded it in its body. Commits touching GPU kernels also ran `pixi run --locked test-gpu`.

### Step times (ms)

| Run | baseline total | final total | final fwd / bwd / opt | final loss |
|---|---|---|---|---|
| cpu_mlp | 54.83 | **37.982** | 13.293 / 19.831 / 4.858 | 1.1945113 |
| cpu_cnn | 36.56 | **33.167** | 14.012 / 18.670 / 0.485 | 1.8365525 |
| gpu_mlp | 0.66 | **0.618** | 0.199 / 0.304 / 0.114 | 1.198242 |
| gpu_cnn | 1.08 | **1.038** | 0.443 / 0.536 / 0.059 | 1.8365389 |

The CPU MLP is 31% faster (54.8 → 38.0 ms). That is faster than the 44.6 ms recorded for MAX, which was not rerun. The CPU CNN is 9% faster. GPU times are within run-to-run noise.

### Lines in `mojograd/`

| File | before | after | Δ |
|---|---|---|---|
| storage.mojo | 2844 | 2853 | +9 |
| tensor.mojo | 2483 | 2480 | -3 |
| typed_tensor.mojo | 1587 | 1587 | 0 |
| deferred.mojo | 1018 | 1028 | +10 |
| _gemm.mojo | 752 | 752 | 0 |
| nn.mojo | 723 | 723 | 0 |
| optim.mojo | 689 | 689 | 0 |
| onnx.mojo | 610 | 610 | 0 |
| llm.mojo | 476 | 476 | 0 |
| random.mojo | 448 | 448 | 0 |
| layout.mojo | 444 | 442 | -2 |
| trainer.mojo | 401 | 401 | 0 |
| gguf.mojo | 356 | 356 | 0 |
| jit.mojo | 335 | 609 | +274 |
| disk.mojo | 281 | 281 | 0 |
| losses.mojo | 275 | 275 | 0 |
| tokenizer.mojo | 258 | 255 | -3 |
| safetensors.mojo | 236 | 236 | 0 |
| reduction.mojo | 229 | 237 | +8 |
| indexing.mojo | 210 | 210 | 0 |
| decomposition.mojo | 199 | 199 | 0 |
| _ggml.mojo | 185 | 185 | 0 |
| tracking.mojo | 185 | 185 | 0 |
| state.mojo | 181 | 181 | 0 |
| _safe_header.mojo | 176 | removed | -176 |
| spatial.mojo | 166 | 166 | 0 |
| data.mojo | 164 | 164 | 0 |
| _keccak.mojo | 146 | 146 | 0 |
| sharding.mojo | 135 | 135 | 0 |
| einsum.mojo | 128 | 128 | 0 |
| datasets.mojo | 120 | 120 | 0 |
| pointwise.mojo | 106 | 121 | +15 |
| dtype.mojo | 100 | 100 | 0 |
| __init__.mojo | 74 | 74 | 0 |
| variable.mojo | 67 | 67 | 0 |
| checkpoint.mojo | 36 | 36 | 0 |
| **total** | **16823** | **16955** | **+132** |

Pruning removed lines everywhere except `jit.mojo`. Its symbolic plans (addition A) add 274 lines, so the total grew by 132. Excluding `jit.mojo` and the `deferred.mojo` sqrt, the library shrank by 142 lines.

## What was removed and why

Each item below is its own commit. A search confirmed each removal, and the gate stayed green.

- **`_safe_header.mojo`** (−176 lines). Its `_HeaderReader` and `_json_quote` had no callers; `safetensors.mojo` parses headers itself.
- **Tokenizer UTF-8 encoder.** `_append_utf8` was replaced by the stdlib `String(Codepoint(...))`, checked identical for every code point up to 0x10FFF.
- **Duplicate pointwise definitions.** The scalar `_evaluate`, the fused chain and the SIMD path each spelled out the shared ops. They now delegate to `_simd_evaluate`, one definition per op.
- **Three GPU block-sum trees.** `_sum_block_kernel`, `_sum_squares_kernel` and `_clip_finish_kernel` each had their own shared-memory tree. They now share `_block_sum`.
- **Parameter defaults no caller relied on** (`_remap` kind/groups/inner, `_IndexMap` offset).
- **Last-two-axes transpose permutation.** Built separately in `tensor.mojo` and `deferred.mojo`; both now use `reduction._swap_last_axes`.
- **Serial zero fill of CPU GEMM outputs.** MAX's `_cpu_matmul` overwrites C (verified), so the single-threaded fill was wasted work. This was the largest part of B.
- **Per-element branches.** Pointwise special cases and the max/min folds became SIMD `select` (C).

Tried and reverted:
- Replacing `_remap[False]` with `dense(_expand(...))`. CPU was unchanged (61.9 vs 61.6 ms), but the GPU gather kernel got 48% slower (1.86 vs 1.26 ms on [64,1,2048]+[64,512,1]).

## Additions

### A: whole training step under TinyJit with a symbolic batch, kept (as a capability; it is slower)

- **Before:** a step could already be captured, but plans matched exact shapes, so each batch extent compiled a new plan (`jit_symbolic` asserted 1, 2, 3, 3 compilations).
- **Change:** a plan now traces again at neighbouring extents of each bounded named `Dimension`. If every integer in the plan is affine in the bindings, the plan stays symbolic; a third trace checks that, and replay substitutes the bound extents. Anything else falls back to an exact-shape plan as before (for example, a `1/batch` constant; this is tested).
- **Also added:** `DeferredTensor.sqrt` with its gradient, so AdamW can be written on deferred tensors.
- **Test:** `tests/test_training.mojo::test_captured_adamw` captures zero_grad/forward/loss/backward/AdamW for a two-layer MLP. It matches eager `AdamW` loss and parameters at atol 2e-6 for batches 5, 3, 7, 4, on CPU and GPU, with `compilation_count() == 1`.
- **Fixture change:** `jit_symbolic` now expects one compilation for every binding, which is what tinygrad's jit cache does. Fixture values are unchanged.
- **Benchmark:** `build/train_step {cpu|gpu} 512 2048 20 captured`, median of 5:

  | | eager | captured |
  |---|---|---|
  | CPU MLP | 37.70 ms | 59.42 ms |
  | GPU MLP | 0.624 ms | 1.242 ms |

  The captured step is slower. Its AdamW is about 20 unfused deferred ops per parameter instead of one fused kernel, and the cross-entropy custom kernel re-runs its forward in backward. A small batch replays without recompiling.
- **Supporting commit:** vectorizing the CPU fused pointwise chains took the captured CPU step from 75.0 to 50–59 ms; eager steps don't use that path and are unchanged.
- **Not done:** a CNN captured variant.

### B: close the CPU gap to MAX, kept

- **Profile** (`perf record --latency -e cycles:u`; call graphs need privileges this user lacks):
  - matmul ≈ 50% of latency-weighted cycles
  - `clock_gettime` spin in idle workers ≈ 20%
  - `_adam_update` ≈ 7%, already near memory bandwidth (~5 ms for ~230 MB)
  - `_host_copy` from `saved_from` ≈ 3%
- **Kept:** dropping the GEMM output zero fill. CPU MLP 52.52 → 39.83 ms (7 interleaved runs), CNN 35.58 → 33.00 ms; losses unchanged.
- **Overall CPU MLP:** baseline 54.8 → final 38.0 ms, below MAX's 44.6 ms.
- **Reverted:** uninitialized `_gemm` scratch plus per-worker zeroing of the `cpu_deep_gemm_at` partials. The change was within noise (MLP 41.39 → 40.90, CNN 35.20 → 35.43 ms).

### C: select-based lowering, kept

- **Changes:**
  - Pointwise special cases (sigmoid sign split, round half-even, the GPU exp guards) are now `select`.
  - EQUAL and MASK_EQUAL are SIMD select ops.
  - The max/min folds are selects.
  - The cross-entropy row max uses the fold, and its one-hot uses `eq().select`.
  - Unary math is vectorized through `_float_lanes`.
- **Results:** checksums are bit-identical.
  - **Unary 4096×4096 CPU:** log 7.5 → 3.8 ms; the others are unchanged, since libm exp still runs per lane.
  - **Softmax / log-softmax:**

    | Shape | Device | softmax | log-softmax |
    |---|---|---|---|
    | 16×4096 | CPU | ~0.13 ms, unchanged | unchanged |
    | 256×65536 | CPU | 23.8 → 24.4 ms (noise) | 17.4 → 18.1 ms (noise) |
    | both | GPU | unchanged (0.20 / 6.1 ms) | unchanged |

  - **Bench steps:** neutral (CPU MLP 37.4 → 38.7, CNN 33.0 → 33.1; GPU MLP 0.64 → 0.63, CNN 1.03 → 1.05 ms).
- **Rejected:** the stdlib SIMD `exp` is 5× faster, but it overflows at 88.5, flushes denormals and mishandles NaN, so it would break FP32 parity.

## Candidates not acted on

- **Copy-on-write snapshots instead of `saved_from` copies.** About 30 MB is copied per MLP step because weights are updated in place.
- **Matmul backward copies transposed operands.** Eager record mode and the deferred path could use the MAT_AT/MAT_BT forms instead.
- **GPU max reduction runs thread-per-row through `_remap_kernel`.** GPU softmax at 256×65536 takes 6 ms. A tree reduction needs care with NaN and ±0 to keep parity.
- **A fused row-softmax kernel.** Blocked on an exp that is both fast and correct.
- **Sum of squares is computed three ways at different precisions:** `clip_global_norm` in F64 on CPU, F32 on GPU, and `optim._squared_norm`. Converging them changes numerics, so it needs an oracle check first.
- **`TypedTensor` serial host ops duplicate `_Array`.** Its sigmoid and tanh are composed and numerically different.
- **Four separate index decoders,** and a jit replay loop that duplicates `_realize_all`.
- **Public methods with no internal callers, kept because they are public API:** `rand_like`, `interpolate`, `unsafe_launch_binary_kernel`, `cumprod`/`cummax`/`cummin`, argmax/argmin/argsort, tokenizer `encode`/`decode_bytes`/`is_end`, `Variable.bind`/`unbind`, `backing_position`.
- **Possible stdlib replacements:**
  - `_sort_line` → std sort (stability must be checked)
  - tokenizer character classes
  - the onnx `_decimal` parser
  - gguf `_split_number`
- **Loop-invariant ternaries** inside `_simd_elementwise`.
- **Captured-step speed:** a fused deferred AdamW op and a cross-entropy kernel that saves its softmax would remove most of the gap to eager.
- **The stale inventory** (34 upstream line-number rows) was left alone, as at baseline. `--write` would refresh it in its own commit.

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

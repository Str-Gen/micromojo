# Spike: training on MAX graphs from Python

**Parked 2026-12-11.** We are continuing with native mojograd; see `../README.md`. The `max-spike` pixi environment was deleted to save space. Reinstall it with `pixi install -e max-spike` (its definition is still in `pixi.toml`), and run `uv sync` in `../tinygrad-mojo` before using `tinygrad_mojo.py`.

Question: if mojograd started from MAX's Python graph API, with Mojo only for kernels MAX lacks, would it be smaller and still fast?

The spike trains the same MLP as `benchmarks/train_step.mojo` (784→2048→2048→10, ReLU, cross-entropy, AdamW lr=1e-3, batch 512). Each training step (forward, backward and optimizer update) is staged into **one** MAX graph and compiled once. Parameters and AdamW state are mutable graph buffers, updated in place.

| File | Role |
|---|---|
| `maxgrad.py` | The "library": reverse-mode autograd over graph values (matmul, add/broadcast, relu, transpose), cross-entropy, Linear, AdamW (tinygrad's LAMB with `adam=True`). 126 lines, 86 of them code. |
| `kernels/xent_grad.mojo` | Mojo custom op: fused softmax-cross-entropy gradient, called from the graph via `ops.custom`. |
| `bench.py` | Compile time, steady step time, a batch change without recompiling, and `--check` against the oracle. |
| `tinygrad_mojo.py` | Same MLP + AdamW under `tinygrad-mojo` (branch `mojo-renderer`) with TinyJit. `DEV=CPU:MOJO` uses the Mojo kernel renderer; `DEV=CPU` (Clang) and `DEV=CUDA:PTX` from the same checkout are baselines. Also has `--check`. |
| `oracle.py` | tinygrad HEAD fixture: 16→32→32→10 MLP, batch 8, 5 AdamW steps (`uv run --script`). |

## Run

```
uv run --script parked/max-training/oracle.py > parked/max-training/results/fixture.json
pixi run -e max-spike python -I parked/max-training/bench.py --device cpu --check parked/max-training/results/fixture.json
NVIDIA_TF32_OVERRIDE=0 pixi run -e max-spike python -I parked/max-training/bench.py --device gpu --check parked/max-training/results/fixture.json
pixi run -e max-spike python -I parked/max-training/bench.py --device gpu   # benchmark
MOJO=$PWD/.pixi/envs/default/bin/mojo MODULAR_HOME=$PWD/.pixi/envs/default/share/max DEV=CPU:MOJO \
  uv run --script parked/max-training/tinygrad_mojo.py --steps 10          # or --check …/fixture.json
```

The `max-spike` pixi environment adds `max==26.7.0` (same as `max-core`) and `libcublas`. The default environment is unchanged.

## Results (2026-12-11, Linux x86-64 + RTX 5090)

Raw numbers and provenance: `results/runs.json`. Oracle: tinygrad `62d8963`. mojograd `85e7a8f`. mojo 1.2.0, max 26.7.0.

**Correctness against tinygrad HEAD**
- CPU: passes. Loss error ≤ 2.4e-7 over 5 steps; final parameters within 6e-8.
- GPU with default settings: **fails** the 1e-4 loss tolerance (1.4e-4). MAX's GPU matmul calls cuBLAS, which uses TF32 tensor cores for FP32 by default.
- GPU with `NVIDIA_TF32_OVERRIDE=0`: passes. Loss error 4.8e-7; parameters within 6e-8.

**tinygrad-mojo:** both renderers pass `--check`. `CPU:MOJO` reproduces the oracle losses exactly, and its final parameters are within 6e-8.

**Speed and compile time** (AMD Ryzen 9 5950X 16C/32T, RTX 5090)

| | MAX graph (this spike) | mojograd native | tinygrad-mojo, Mojo renderer | tinygrad-mojo, Clang | tinygrad-mojo, CUDA:PTX |
|---|---|---|---|---|---|
| CPU step (median) | **44.6 ms** | 51.2 ms | 1176–1252 ms (one thread) | 1260–1272 ms (one thread) | — |
| GPU step, TF32 | 0.754 ms | — | — | — | — |
| GPU step, true FP32 | 0.791 ms | **0.632 ms** | — | — | 2.19 ms |
| Compile, cold | 56 s CPU / 112 s GPU | 7.3 s | 9.1 s first step (`CACHELEVEL=0`) | 2.1 s first step | — |
| Compile, warm | ~2 s + ~2 s staging | — | 1.3 s first step | 1.9 s first step | 1.4 s first step |
| Batch 512 → 256 | No recompile | No recompile | (not tested) | (not tested) | (not tested) |

Caveats on these numbers:
- tinygrad's CPU backend runs every kernel on one thread (`global_max=(1,0,0)`), so its CPU rows compare code generators, not frameworks. With the same kernel schedule (BEAM=0), the Mojo renderer is about 5% faster than Clang here. That fits phase 2 in `docs/mojo-renderer/phase2.md`, where matmul speed was a tie. Mojo pays for it in cold compile time: 9.1 s against 2.1 s.
- tinygrad-mojo is `95532a5`, which is based on tinygrad `3357fd6`, older than the `62d8963` oracle. It still matches the oracle fixture.
- At full size, the Mojo, Clang and CUDA runs give the same loss on step 1, then drift apart by 1e-6 to 5e-5 over the next five steps. This run is unstable at lr 1e-3 (the loss goes 2.30 → 2.32 → 2.51), so Adam magnifies rounding differences. The CUDA renderer drifts the same way, so this isn't a fault in the Mojo renderer. Losses after a different number of steps (MAX: 23, tinygrad: 13) can't be compared.
- Each MAX step includes a Python `execute` call and reading the loss back to the host. The native benchmark synchronises after forward, backward and the optimizer step.
- Initial weights differ between the two runs: numpy uniform here, mojograd's RNG there.
- Single runs of 20 steps after 3 warm-up steps. Chrome held 1.5 GB of GPU memory and showed 22% GPU utilisation at the start.

## Findings

1. **It is small.** About 90 lines of Python plus 40 lines of Mojo cover autograd, AdamW and one custom backward kernel. MAX does all fusion, buffer planning and scheduling, and handles dynamic batch sizes.
2. **Speed is comparable, not better.** MAX is about 13% faster on CPU. On GPU, native mojograd is about 20% faster at true FP32, even though the native benchmark does three syncs per step.
3. **Cold compile is the cost.** 1–2 minutes for a three-layer MLP, against 7 s for the native build. A fresh environment, a new model or a new graph signature pays this again.
4. **MAX makes precision decisions for you.** By default, FP32 matmuls on GPU silently become TF32 through cuBLAS. MAX also needs `libcublas`, which mojograd deliberately avoids.
5. **The custom-op API moves between releases.** In 26.7 `foreach` takes a closure value, `Coord` indices and `ctx: DeviceContext`. On GPU the closure must capture tensors by value (`{var ...}`); capturing by reference faults with an illegal address. None of this is documented in the installed package.

6. **tinygrad-mojo shows a Mojo code generator can match Clang kernel for kernel, but it doesn't fix tinygrad's CPU runtime.** One thread per kernel puts it about 25× behind MAX and mojograd on CPU. Its CUDA path is about 3.5× slower than native mojograd on GPU.

## Not yet tested

- CNN, attention or LSTM. These need more backward kernels: conv weight gradient, pooling, softmax, normalisation, attention.
- Peak memory.
- Eager or debug ergonomics.
- Whether MAX's graph compiler fuses the AdamW update as well as `_plan_fusion` does.

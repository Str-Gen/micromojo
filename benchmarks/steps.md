# Training and inference measurements

For later runs of the five workloads on GPULab, see the
[updated scorecard](gpulab-steps.md#where-the-five-workloads-stand).
The [JEPA measurements](jepa.md) cover the added visual prediction probes.

These are short resident runs on five devices. The unit of training is one
complete AdamW step with a new forward, loss, reverse pass and parameter
update. A throughput win here says little about time to convergence on a
large model. [Reproduce the measurements](reproduce.md) or inspect the
[raw windows](results/steps.csv.gz), [kernel results](kernels.md),
[live buffer counts](results/live.csv) and [original targets](../docs/astra.md).

## Scope of the results

The five-device scorecard records the last matched run before later changes
to matrix tiling, attention rounding, row reductions and optimizers. The
MacBook went offline before those changes could be retested on Metal and
the M2 CPU. Both Apple targets passed the earlier suite. These historical
comparisons do not establish that micromojo is fastest on every workload.
The [GPULab step comparison](gpulab-steps.md) uses a newer toolchain and
a later baseline. See also [H200 kernels](h200.md),
[visual prediction](jepa.md) and [two GPUs](data_parallel.md#image-prediction-on-two-h200-nvls).

A separate [FP32 replay run on the RTX](results/followup.csv.gz) after the
changes used three trials and seven windows per trial. Training medians
in µs were 94.5 for the block, 67.5 for the MLP, 40.3 for the ragged MLP,
33.1 for the CNN and 81.4 for the decoder. The
reference frameworks were measured earlier, so this run stays separate.

The compiled PyTorch Metal CNN training comparison produced a bias gradient
four times the eager value and incorrect first and second moments. Its three
timing rows are marked `invalid-compile-auto-4` in the archive and excluded
from the score. The other verified Metal results remain eligible.

## Scorecard

Ratios above one favor micromojo. Each ratio is a geometric mean of
per-case speedups. **Start** is `f7270bc` with the same runtime settings.
**Ref** is the fastest measured matched alternative **for each case**,
including compiled and captured variants. There are five training cases
and ten inference batches. Wins count lower median training times. The
p95 column counts inference batches at or below 90% of the winning
reference's p95. Twenty-one windows give a rough estimate of the tail.

| Runtime | Train vs start | Lowest vs start | Train vs ref | Wins / 5 | Infer vs ref | p95 goal |
|---|---:|---:|---:|---:|---:|---:|
| Ryzen | 7.29 | 2.26 | 1.39 | 5 | 1.16 | 5/10 |
| Intel | 5.29 | 2.08 | 1.34 | 4 | 1.12 | 4/10 |
| M2 CPU | 6.18 | 2.63 | 1.30 | 5 | 1.35 | 8/10 |
| M2 GPU | 9.24 | 6.88 | 0.98 | 3 | 0.99 | 4/10 |
| RTX | 10.08 | 5.44 | 0.86 | 1 | 0.95 | 3/10 |
| RTX replay | 11.67 | 7.15 | 1.00 | 1 | 1.09 | 4/10 |
| RTX mixed | — | — | 0.77 | 2 | 0.94 | 5/10 |
| RTX mixed replay | — | — | 1.03 | 4 | 1.22 | 6/10 |

FP32 is the default. **Mixed** uses BF16 operands and FP32 accumulation
for linear products, including both gradients. Convolution stays FP32.
The starting commit and tinygrad comparison lack this matched mode.
**Replay** uses MAX device graphs for forward and backward on CUDA.
The optimizer runs every step outside capture. The PyTorch CUDA graph
includes its optimizer. Eager rows include the full host dispatch cost.

| Target | 3× start and ≥0.95× each | 1.25× train | 1.20× infer | All p95 |
|---|---:|---:|---:|---:|
| Ryzen | Met | Met | Missed | Missed |
| Intel | Met | Met | Missed | Missed |
| M2 CPU | Met | Met | Met | Missed |
| M2 GPU | Met | Missed | Missed | Missed |
| RTX | Met | Missed | Missed | Missed |
| RTX replay | Met | Missed | Missed | Missed |
| RTX mixed | — | Missed | Missed | Missed |
| RTX mixed replay | — | Missed | Met | Missed |

## Where the time goes

Each cell gives **micromojo / fastest reference** median milliseconds
per training step. Lower is better. The workloads cover a residual
1024² projection, two biased GELU classifiers, a convolutional classifier
and a causal decoder. [Exact shapes and equations](reproduce.md#what-counts-as-one-step)
are shared across frameworks.

| Runtime | Block | MLP | Ragged | CNN | Decoder |
|---|---:|---:|---:|---:|---:|
| Ryzen | 4.026 / 4.466 | 1.705 / 2.528 | 0.547 / 0.690 | 0.278 / 0.481 | 0.881 / 1.283 |
| Intel | 6.855 / 9.420 | 4.125 / 3.977 | 0.748 / 0.954 | 0.252 / 0.580 | 1.249 / 1.379 |
| M2 CPU | 2.506 / 2.566 | 1.347 / 2.069 | 0.559 / 0.732 | 0.343 / 0.565 | 0.931 / 1.022 |
| M2 GPU | 1.587 / 1.251 | 0.802 / 0.880 | 0.636 / 0.572 | 0.567 / 0.614 | 0.981 / 1.063 |
| RTX | 0.108 / 0.100 | 0.076 / 0.073 | 0.056 / 0.043 | 0.067 / 0.038 | 0.102 / 0.121 |
| RTX replay | 0.109 / 0.100 | 0.076 / 0.073 | 0.047 / 0.043 | 0.041 / 0.038 | 0.096 / 0.121 |
| RTX mixed | 0.056 / 0.058 | 0.054 / 0.058 | 0.056 / 0.044 | 0.072 / 0.035 | 0.136 / 0.088 |
| RTX mixed replay | 0.057 / 0.058 | 0.051 / 0.058 | 0.038 / 0.044 | 0.042 / 0.035 | 0.081 / 0.088 |

For every selected reference, latency and speedup by batch, run
`python3 benchmarks/score.py --detail`. Use `--summary build/summary.csv` for
the median, p95, relative median absolute deviation, examples/s and final
loss of each engine. Loss is evaluated outside timing after 18 updates.
The benchmark includes a new model per case and excludes transfers, data
loading, process startup and ahead-of-time build time.

## CPU settings matter

The primary runs set `MODULAR_ENABLE_AFFINITY` and
`MODULAR_THREAD_BUSY_WAIT_US` to `true` and `2000` on Ryzen,
`false` and `2000` on Intel, and `true` and `0` on the M2 CPU.
These are benchmark settings only. Busy waiting can cost idle CPU time.
The Intel runtime reported six workers. The [Modular discussion of
runtime parallelism](https://forum.modular.com/t/parallelism-level/3378)
describes the limit on configuring the worker count. PyTorch also ran
with all 16 Intel threads.
The same tests with both settings left to the runtime give the following
results, including a separate default-settings starting commit.

| Runtime | Train vs start | Lowest vs start | Train vs ref | Wins / 5 | Infer vs ref | p95 goal |
|---|---:|---:|---:|---:|---:|---:|
| Ryzen default | 4.19 | 2.54 | 0.54 | 0 | 0.61 | 3/10 |
| Intel default | 6.19 | 1.79 | 1.20 | 3 | 0.93 | 1/10 |
| M2 CPU default | 7.39 | 3.82 | 0.87 | 2 | 1.11 | 4/10 |

## Timing boundaries

Each configuration ran three times. Each process warmed each case with four
calls, then timed seven windows of two calls with synchronization at both
ends. The runner reverses and rotates the order across trials. The raw CSV
keeps warmup time separately. One example below is the residual block.
The warmup column includes graph setup or lazy compilation and all four
steps. MAD is the steady-state median absolute deviation divided by median.

| Runtime | First four, ms | Steady step, µs | MAD, % |
|---|---:|---:|---:|
| Ryzen | 20.91 | 4025.9 | 3.5 |
| Intel | 30.76 | 6854.8 | 1.9 |
| M2 CPU | 11.91 | 2505.5 | 1.4 |
| M2 GPU | 6.45 | 1586.5 | 1.2 |
| RTX | 0.74 | 107.7 | 0.6 |
| RTX replay | 0.82 | 109.2 | 0.6 |
| RTX mixed | 0.38 | 55.9 | 0.2 |
| RTX mixed replay | 0.42 | 56.7 | 0.8 |

Single `mojo build -O3` wall times for the timing binaries, in seconds.
These include compiler and system load on the test hosts. Caches could
already be warm. This revision had 3,999 physical lines across 11 Mojo
sources, up from 3,117. It met the 4,000-line ceiling and missed zero growth.

| Host | Steps | Mixed | Replay | Mixed replay |
|---|---:|---:|---:|---:|
| Ryzen | 32.7 | 32.9 | 33.1 | 33.1 |
| M2 CPU | 5.6 | — | — | — |
| Intel | 78.1 | — | — | — |

## Correctness

The [aggregate suite](../tests/run.mojo) passed on all five targets during
the matched campaign. The final rerun passed on Ryzen, Intel and RTX.
That revision ran 14 test modules and 45 small networks, 90 AdamW updates and 307
directional checks per device. The separate FP32 comparisons cover every
prediction at both inference batches and every prediction, loss, parameter
gradient, first and second moment and updated weight for two training steps.
All values passed `2e-5 + 2e-4 × abs(reference)` against both eager oracles.
The table reports maximum absolute differences.

| Device | Values per reference | Max vs PyTorch | Max vs tinygrad |
|---|---:|---:|---:|
| Ryzen | 18,053,586 | 1.46e-06 | 2.38e-06 |
| Intel | 18,053,586 | 1.46e-06 | 2.38e-06 |
| M2 CPU | 18,053,586 | 4.77e-07 | 2.38e-06 |
| M2 GPU | 18,053,586 | 5.33e-07 | 9.54e-07 |
| RTX | 18,053,586 | 5.41e-07 | 1.55e-06 |

We also ran two updates on real [MNIST](../examples/mnist.mojo)
data and classified 2,000 test images per run. The two losses come from
successive batches. Each cell covers all five targets. Here BF16 applies
to the convolution as well as the linear layers. These are smoke tests.

| Network | Products | First loss | Second loss | Test accuracy |
|---|---|---:|---:|---:|
| Linear | FP32 | 2.32286 | 2.22623 | 34.15% |
| Linear | BF16 | 2.32289 | 2.22629 | 34.05% |
| CNN | FP32 | 2.29457 | 2.28490 | 13.45% |
| CNN | BF16 | 2.29462 | 2.28457 | 13.45% |


Micromojo CUDA replay matched the eager snapshots bit for bit in FP32 and
mixed mode. Applying the FP32 tolerances to the **mixed** micromojo and eager PyTorch runs
flagged 280 of 11,535,362 entries in the residual block. The largest
absolute difference was `1.2112e-4`. The other four cases passed.
After the first update, 31 weights rounded to different BF16 values.
The first and second backward seeds differed after rounding in 187 and
733 places. The [independent reconstruction](rounding.py) rounds each
program's inputs to nearest-even in integer arithmetic and uses FP64 dot
products. Across both traces the maximum gradient error was below
`3.4e-11` and the weight error below `1.9e-9`. This checks local arithmetic
and does not establish identical mixed-precision trajectories.

The strongest PyTorch comparison combines compilation with CUDA graph
replay. With its default AdamW implementation, we reset the optimizer and
parameters in place after capture, then checked two replays against eager
PyTorch. All FP32 values passed. The largest difference was `5.96e-7`.
In mixed precision the same FP32 test flagged 1,059 block entries and
seven MLP logits. The largest differences were `1.2208e-4` and `3.242e-5`.
The FP64 reconstruction agreed with the respective block gradients to
`1.37e-11`, weights to `3.53e-9` and all seven second-step logits to
`7.34e-8` using each run's own first-step weights.

## Hardware and limits

* NVIDIA GeForce RTX 5090 and AMD Ryzen 9 5950X on the same Linux host.
  Intel Core Ultra 7 255H on a second Linux host. Apple M2 Pro CPU and GPU
  in one MacBook Pro. Remote jobs ran on their hosts, with SSH and file
  transfer outside timing. The machines were shared and clocks were free
  to vary.
* Mojo 1.2.0, MAX 26.7.0, PyTorch 2.8.0 and tinygrad `62d89639`.
  NVIDIA used driver 620.85.02 and PyTorch's CUDA 12.9 build. The
  [runner](run_steps.py) specifies all thread counts and optimizer variants.
  TF32 and PyTorch MPS CPU fallback were disabled. The compiled mixed
  reference wraps `mm(out_dtype=...)` in a PyTorch custom operator with
  an explicit shape rule for PyTorch 2.8. The forward and loss compile
  together, with an automatically generated backward. The optimizer
  compiles separately. The captured variant replays the full step.
* Training targets are 3× the starting commit, no individual training case
  below 0.95× start, and 1.25× the fastest measured references. Inference
  targets are 1.20× and all ten p95 checks. See the [kernel scorecard](kernels.md)
  for hardware utilization, fusion and memory. The five-device campaign
  did not measure AMD GPUs, multiple GPUs or long-run convergence.

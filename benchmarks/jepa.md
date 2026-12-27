# Visual prediction on GPULab

The [architecture ramp](../README.md#joint-embedding-prediction) checks
small training problems. These larger synthetic workloads measure resident
FP32 execution on GPULab cluster 11 with H200 NVLs, driver 580.196.11,
Mojo 1.3.0 and MAX 26.8.0. All masks, inputs and model parameters are
already on the device. Dataset reads, decoding, process startup and
ahead-of-time compilation are outside the timed regions.

Each median and nearest-rank p95 pools 21 synchronized window averages
from three processes. The [two-GPU experiment](data_parallel.md#image-prediction-on-two-h200-nvls)
keeps the global batch fixed. See also the [attention kernels](h200.md#exact-fp32-attention).

## Action-conditioned rollout

[Raw windows](results/h200-rollout.csv.gz) · [Benchmark](jepa_rollout.mojo) ·
[Model](../examples/jepa_actions.mojo)

Each of four sequences starts with 64 visual tokens of width 128.
Each step gets a seven-component action and state. A 64-wide predictor
with two attention heads produces the next 64 tokens and feeds them into
the following step. All tokens in a step can attend to each other.
Training includes the L1 loss against the entire future, reverse pass
through the rollout and AdamW. The benchmark starts from visual features
and excludes the frozen image encoder.

Each cell is **median / p95 µs per rollout**. Each window contains 16
replays. Before timing, the first replay of both implementations at the
same weights must agree on every predicted value, loss and parameter
gradient. The largest absolute difference was `9.54e-7` rounded up.

| Steps | Infer, recompute | Infer, reuse | Train, recompute | Train, reuse |
|---:|---:|---:|---:|---:|
| 2 | 120 / 120 | 114 / 114 | 348 / 348 | 336 / 336 |
| 4 | 264 / 264 | 230 / 230 | 798 / 799 | 679 / 680 |
| 8 | 600 / 603 | 454 / 455 | 1,969 / 1,971 | 1,432 / 1,434 |
| 12 | 1,034 / 1,041 | 694 / 695 | 3,431 / 3,435 | 2,243 / 2,245 |

Recomputing a full causal prefix at every step repeats the projections
and takes cubic attention work in the number of steps. Reusing the keys
and values and computing only the current visual queries brings attention
work down to quadratic. The model appends each new key and value tensor
without detaching earlier predictions. These functional concatenations
still copy a growing prefix and can retain quadratic storage for backward.

To reproduce the measurements from `af10242`, choose the CPUs local to
the device. This job had CPUs 33 and 81 on the GPU's NUMA node.

```sh
mkdir -p build
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_rollout.mojo -o build/rollout
for steps in 2 4 8 12
do
    for reverse in 0 1 0
    do
        taskset -c 33,81 build/rollout 16 "$steps" 4 64 "$reverse"
    done
done
```

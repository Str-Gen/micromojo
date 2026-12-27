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

## Image prediction

The [model](../examples/jepa.mojo) sees 48 values per patch. It has a
128-wide encoder and a 64-wide predictor, each with a single two-head
Transformer block. Each image hides two opposite quadrants. The student
encodes the visible half once. Each target quadrant gets an independent
prediction conditioned on that same context. The frozen teacher sees
all patches, including the hidden ones.

The [Mojo harness](jepa_steps.mojo) and [PyTorch reference](jepa_reference.py)
use the same input stream, weights, positional embeddings and masks.
They measure three distinct operations.

| Mode | Work in one timed iteration |
|---|---|
| Encoder | Encode the entire image without a teacher, predictor or gradients |
| Predict | Encode the visible half and predict both masked feature blocks without gradients |
| Train | Compute teacher targets, predict, average Smooth L1, backpropagate, apply AdamW and update the teacher |

AdamW uses learning rate `1e-4`, decay `0.01` and betas `0.9`, `0.999`.
The teacher retains 99% of its old weights after each student update.
**Full** evaluates each attention layer at every token and gathers the
requested outputs. **Selected** evaluates just the requested queries of
the final teacher and predictor blocks. Keys and values still cover the
entire input to each block. This saves half the teacher query work and
two thirds of the predictor query work. It also avoids the unused rows
of each feed-forward sublayer. The unmasked encoder is identical.

The [runner](run_jepa.py) checks every output, both targets, predictions,
losses, all gradients, both moments, updated parameters and teacher
weights over two training updates before timing. The FP32 tolerance is
`2e-5 + 2e-4 * abs(reference)`. The GPU runs additionally require bitwise
agreement between each Mojo graph and its eager counterpart. Inductor
can fuse differently when a graph returns intermediates. We also check
the graph returning only the loss, including the optimizer and teacher
state after each step.

The first trial uses the listed order. The second reverses it and the
third rotates the order by half its length. Each process warms up for
four iterations. The warm time includes capture and any compilation
inside the process. It varies with compiler caches. The p95 is over
window averages, so it cannot estimate individual request tail latency.
The tables compare with `14c5552`, the first revision containing the
image harness. That revision already supported selected queries.

### Live tensor storage

The [H200 allocation probe](results/h200-live.csv) at `af10242` counts
live FP32 and Int32 tensor bytes in eager execution. It includes inputs,
parameters and gradients where applicable. It excludes allocator
reserves, on-chip scratch and CUDA graphs. All tracked buffers expired
at the end of each run.

| Patches per image, batch 4 | Predict full | Predict selected | Train full | Train selected |
|---:|---:|---:|---:|---:|
| 64 | 1,763,584 | 1,435,904 | 6,565,896 | 6,018,312 |
| 196 | 3,862,912 | 2,859,392 | 13,136,584 | 11,493,928 |
| 576 | 9,906,432 | 6,957,312 | 33,115,912 | 27,550,984 |
| 1,024 | 17,031,424 | 11,788,544 | 56,591,112 | 45,769,480 |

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

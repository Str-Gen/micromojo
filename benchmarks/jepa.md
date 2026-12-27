# Visual prediction on GPULab

The [architecture ramp](../README.md#joint-embedding-prediction) checks
small training problems. These larger synthetic workloads measure resident
execution with Mojo 1.3.0 and MAX 26.8.0. The GPU measurements use
GPULab cluster 11 with H200 NVLs and driver 580.196.11, cluster 101
with an A100 80 GB PCIe and cluster 104 with an RTX PRO 4500 Blackwell.
The latter two use driver 615.71.09. The CPU measurements use
a Xeon Platinum 8168 on cluster 103. All masks, inputs and model parameters
are already on the device. Process startup and ahead-of-time compilation
are outside the timed regions. A [separate experiment](jepa-stream.md)
measures input overhead with a stream of RGB images. The
[LeJEPA run](lejepa.md) times the teacher-free objective with a
fresh random projection on every update. For matched full-step comparisons,
see the [H200](#h200-nvl), [A100](#a100-pcie),
[Blackwell](#short-attention-in-the-full-image-model) and
[Xeon](#xeon-platinum-8168) results.

Each median and nearest-rank p95 pools 21 synchronized window averages
from three processes. The [two-GPU experiment](data_parallel.md#image-prediction-on-two-h200-nvls)
keeps the global batch fixed. See also the [attention kernels](h200.md#exact-fp32-attention).

## Image prediction

### FP32 at a glance

Each entry gives **throughput relative to PyTorch** as a geometric
mean of per-case median ratios, followed by the number of medians
won. The GPU rows compare replay with the fastest measured PyTorch
variant for each case. The Xeon rows compare eager execution on
three physical cores. Inference counts both the unmasked encoder
and masked prediction. The p95 column counts cases reaching at
most 90% of the matched reference's p95.

| Worker | Images | Widths | Train | Infer | p95 train / infer |
|---|---:|---|---:|---:|---:|
| [H200 NVL](#h200-nvl) | 1 | 128 | 1.698×, 4/4 | 1.651×, 8/8 | 4/4 · 8/8 |
| H200 NVL | 4 | 128 | 1.320×, 5/5 | 1.264×, 10/10 | 5/5 · 10/10 |
| [A100 PCIe](#matched-comparison-after-tuning-on-a100) | 4 | 128, 384, 768 | 1.091×, 5/9 | 0.997×, 7/18 | 4/9 · 5/18 |
| [RTX PRO 4500](#short-attention-in-the-full-image-model) | 4 | 128, 384, 768 | 1.543×, 9/9 | 1.193×, 16/18 | 9/9 · 12/18 |
| [Xeon Platinum 8168](#xeon-platinum-8168) | 1 | 128 | 1.859×, 4/4 | 1.263×, 8/8 | 4/4 · 8/8 |
| Xeon Platinum 8168 | 4 | 128 | 1.118×, 2/4 | 1.218×, 6/8 | 1/4 · 4/8 |

Use the linked sections for exact revisions, patch counts and absolute
times. The grids differ across workers. These are short, synthetic
training and inference measurements. They do not measure convergence
or representation quality.

### Workload and timing

The [model](../examples/jepa.mojo) sees 48 values per patch. By default
it has a 128-wide encoder and a 64-wide predictor, each with a single
two-head Transformer block. Each image hides two opposite quadrants. The student
encodes the visible half once. Each target quadrant gets an independent
prediction conditioned on that same context. The frozen teacher sees
all patches, including the hidden ones. All comparisons on this page
use FP32. A [precision study](jepa-precision.md) measures the timing
and numerical effects of opting into BF16 matrix operands.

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
The H200 and Xeon tables compare with `14c5552`, the first revision
containing the image harness. That revision already supported selected
queries. The A100 uses a later control that assembles on Ampere.

For each token count, the reference is the fastest median across the
measured PyTorch 2.8.0 implementations, including both query strategies.
On the GPU these use eager mode, CUDA graphs and Inductor with CUDA graphs.
The PyTorch graphs include fused AdamW and the teacher update. Mojo
captures forward and backward, then runs AdamW and the teacher update
on the same stream for every replay. The CPU comparison uses eager PyTorch.
Inference scores weight the encoder and masked prediction equally.

### H200 NVL

[Raw windows](results/h200-jepa.csv.gz) · [Snapshot checks](results/h200-jepa.checks.csv)

Each cell lists **median µs** in this order, with 32 iterations per window.

1. The first JEPA implementation with replay and selected queries.
2. The updated package with the same strategy, `e2c061c` at batch one
   and `977183d` at batch four.
3. The fastest measured PyTorch configuration for that workload.

The last column reports the updated training p95 in µs. A patch count
is per image. All nine configurations use the same encoder and predictor
widths. The patch grid side varies from 8 to 48.

| Batch | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 44.3 / 39.3 / 56.5 | 101.8 / 88.2 / 115.0 | 336.1 / 286.5 / 420.9 | 286.8 |
| 1 | 196 | 67.4 / 42.2 / 77.5 | 146.9 / 95.1 / 143.7 | 507.8 / 335.6 / 559.5 | 335.7 |
| 1 | 576 | 83.2 / 67.1 / 113.5 | 124.2 / 105.7 / 180.6 | 556.7 / 388.1 / 740.2 | 388.4 |
| 1 | 1,024 | 117.5 / 86.2 / 171.9 | 147.2 / 128.5 / 236.2 | 723.8 / 487.9 / 867.8 | 489.5 |
| 4 | 64 | 49.5 / 42.5 / 57.3 | 99.1 / 86.5 / 110.3 | 372.1 / 291.6 / 468.7 | 291.8 |
| 4 | 196 | 91.1 / 58.0 / 77.5 | 154.7 / 106.6 / 129.9 | 658.2 / 382.3 / 547.2 | 382.9 |
| 4 | 576 | 207.0 / 113.1 / 135.9 | 196.5 / 145.8 / 185.1 | 910.0 / 591.4 / 735.8 | 593.4 |
| 4 | 1,024 | 356.9 / 169.8 / 195.0 | 301.1 / 194.3 / 248.8 | 1,387.7 / 816.6 / 992.0 | 818.4 |
| 4 | 2,304 | 1,291.6 / 528.3 / 634.2 | 928.9 / 423.4 / 585.8 | 3,823.9 / 1,945.1 / 2,242.6 | 1,948.7 |

At batch four, training gained **1.62×** over the first implementation and
**1.32×** over the fastest PyTorch medians, by geometric mean. Inference
gained **1.63×** and **1.26×** respectively. All 15 updated medians won.
The 2,304-patch encoder fell from 591 µs in the preceding run to 528 µs,
bringing its p95 below 90% of the reference p95. Without replay, micromojo
reached 1.09× the reference training rate and 1.07× for inference.

At batch one all 12 medians won. With replay, training reached 1.39× the
first version's rate and 1.70× the reference. Inference reached 1.28×
and 1.65× respectively. Across both batches, the relative median absolute
deviation of the selected and unmasked replay windows was below 0.21%.
All 27 replay p95s were at most 90% of the corresponding reference p95s.

At 2,304 patches with four images, selecting the final queries reduced
prediction from 634 to 423 µs and training from 3,014 to 1,945 µs.
That brings throughput from 1,327 to 2,056 images/s. At 64 patches it
saved only 9 µs in training. The price of gathering rows matters more
when there are fewer attention scores to skip.

All 180 comparisons passed across 467,173,224 FP32 values with a maximum
absolute error of `5.25e-6` rounded up. This includes 96,752,712 values
compared bit for bit between replay and eager execution. A follow-up
at `7cc9909` compared both query strategies at all nine shapes with
`977183d`. All selected snapshots were bitwise identical. The unselected
control at batch one and 576 patches switched kernels, with a maximum
absolute change of `6.11e-7`. All other controls agreed bit for bit.

One further trial shared the predictor's context key and value projections
between target blocks. That saved multiplications but introduced separate
projections and concatenations. With two blocks at 1,024 patches, the
training median rose from 809 to 844 µs. It fell only for the largest
eight-block case, from 2,014 to 1,919 µs. The model keeps a single
projection over the concatenated inputs.

### H200 kernel trace

[Nsight Systems totals](results/h200-jepa-kernels.csv) cover 18 replays
per graph at batch four, including four warmups. The trace compares
`14c5552`, `e2c061c` and `7cc9909`. At 1,024 patches the
encoder went from 16 to 13 launches, masked prediction from 40 to 33
and forward plus backward from 129 to 108. The separate AdamW and teacher
updates went from 11 launches to three per step. The small parameter
tensors share launches in groups of up to eight on the same stream.

Summed kernel times inside the training graph fell from 1,365 to 803 µs
per replay. In the updated graph, matrix products took 366 µs and tiled
attention took 323 µs. At 2,304 patches, attention alone took 1,198 µs of
1,943 µs. The latest tile sizes mattered most for the unmasked encoder
at that length. Attention fell from 436 to 373 µs per image batch,
with the same 13 launches for the entire encoder. No graph kernel
reported local memory. The original implementation
used row-wise attention, which contributes to the total and has no tiled
kernel entry. These sums exclude launch gaps and the optimizer. Use the
synchronized training windows for end-to-end comparisons.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
    -o build/je-trace build/jepa-steps replay 2 32 4 selected
nsys export -t sqlite -o build/je-trace.sqlite build/je-trace.nsys-rep
```

### A100 PCIe

[Raw windows](results/a100-jepa.csv.gz) · [Snapshot checks](results/a100-jepa.checks.csv) ·
[Earlier windows](results/a100-jepa-initial.csv.gz) · [Earlier checks](results/a100-jepa-initial.checks.csv)

The batch contains four images. Each cell gives **median µs** with replay
for the control, the updated model and the fastest measured PyTorch
configuration, in that order. The last column gives the updated training
p95 in µs. At width 128 each window contains 32 iterations.

The control is `c559807`. The [static shared memory limit](a100.md#matrix-products)
prevents the original harness revision from assembling on this device.
The updated run uses `d5e6454` with the Ampere attention schedule from
`bc02567`. That schedule compares the number of waves needed to process
the output rows. Shorter key panels leave more shared memory for queries
and partial sums. The width-64 forward kernel can then cover up to 96
query rows per block.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 63.8 / 58.2 / 67.4 | 123.9 / 109.7 / 129.0 | 436.4 / 377.5 / 523.8 | 377.6 |
| 128 | 196 | 99.2 / 76.9 / 98.6 | 148.7 / 133.1 / 160.5 | 599.5 / 521.1 / 654.0 | 521.4 |
| 128 | 576 | 310.7 / 162.9 / 178.6 | 284.2 / 202.5 / 235.5 | 1,151.1 / 811.1 / 974.4 | 811.4 |
| 128 | 1,024 | 541.2 / 325.4 / 334.7 | 467.0 / 313.2 / 335.9 | 1,899.3 / 1,325.5 / 1,340.7 | 1,326.8 |
| 128 | 2,304 | 1,858.2 / 1,121.9 / 818.9 | 1,354.2 / 708.6 / 734.4 | 5,875.2 / 3,363.8 / 2,894.1 | 3,365.1 |

At width 128 the geometric mean speedups over the control were 1.36×
for training and 1.44× for inference. Against PyTorch, training reached
**1.13×** (4/5 wins) and inference **1.08×** (9/10 wins). Three training
p95s and five inference p95s reached the 90% target. The two median
losses were at 2,304 patches. The largest relative median absolute
deviation for the updated replay was 0.18% rounded up. All 310,902,984
compared FP32 values passed. The maximum absolute error was below
`4.65e-6` and 65,165,352 values matched bit for bit on replay.

The earlier run at `77c242a` used the same control and reference sweep.
The 1,024-patch encoder took 388.4 µs, and training took 1,499.5 µs.
The new schedule brought both medians below the PyTorch times. At
2,304 patches the encoder fell from 1,305.9 to 1,121.9 µs, still above
the reference at 818.9 µs. Scores from the two runs are kept separate.

#### Wider encoders

[Raw windows](results/a100-jepa-wide.csv.gz) · [Snapshot checks](results/a100-jepa-wide.checks.csv)

The same batch of four now has six or twelve heads per block. The encoder
keeps 64 channels per head and the predictor keeps 32. Each window has 16
iterations. The columns again show **control / updated / fastest PyTorch**
in µs and the updated training p95.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 384 | 64 | 154.7 / 119.9 / 109.6 | 226.8 / 176.8 / 179.4 | 812.6 / 652.0 / 753.7 | 652.2 |
| 384 | 196 | 381.7 / 261.6 / 216.8 | 379.2 / 323.5 / 266.2 | 1,487.7 / 1,305.0 / 1,174.3 | 1,305.6 |
| 384 | 576 | 1,094.2 / 567.9 / 478.6 | 893.0 / 654.8 / 497.7 | 3,528.3 / 2,512.6 / 2,106.5 | 2,515.6 |
| 768 | 64 | 335.3 / 309.7 / 259.9 | 400.0 / 327.8 / 301.7 | 1,585.1 / 1,309.5 / 1,253.9 | 1,310.2 |
| 768 | 196 | 1,015.4 / 875.7 / 574.7 | 911.3 / 796.9 / 584.4 | 3,551.1 / 3,319.8 / 2,399.6 | 3,320.4 |
| 768 | 576 | 2,789.2 / 1,636.1 / 1,515.7 | 1,990.9 / 1,509.0 / 1,314.0 | 7,887.4 / 5,792.4 / 5,368.6 | 5,797.6 |

At width 384, replay reached 1.26× the control for training and 1.40×
for inference. Against PyTorch those ratios were 0.96× and 0.86×. Only
prediction and training at 64 patches won on median latency. Only that
training case met the p95 target. At width 768 the ratios were 1.21×
and 1.26× against the control, 0.86× and 0.82× against PyTorch. PyTorch
won all nine cases. The largest relative gap was the 196-patch encoder.

All 4,876,775,664 compared values passed. Of those, 980,748,336 were
checked bit for bit. Maximum absolute error was below `6.26e-6` and the
largest relative median absolute deviation for updated selected-query
replay or full-image encoding was 0.074% rounded up.

#### FP32 tiles for partially filled grids

[Raw windows](results/a100-jepa-panels.csv.gz) · [Control checks](results/a100-jepa-panels.checks.csv) · [PyTorch checks](results/a100-jepa-panels.torch.csv)

The largest gap above prompted a narrower experiment. A projection
can have enough work for several waves of 32×32 tiles while leaving
many SMs idle with 128×128 tiles. The smaller tiles also keep aligned
vector loads on some partial rows. This run changed only
[`_gemm.mojo`](../micromojo/_gemm.mojo) from `b4e80c5` to `bd65635`.
It used the same A100, batch of four and 16 calls per window. Entries
are **control / updated medians in µs** across three alternating trials.

| Width | Patches | Encoder | Predict | Train |
|---:|---:|---:|---:|---:|
| 128 | 64 | 58.41 / 58.42 | 109.62 / 109.62 | 378.16 / 378.29 |
| 128 | 196 | 76.98 / 76.90 | 133.01 / 132.97 | 521.09 / 521.43 |
| 128 | 576 | 163.05 / 161.52 | 201.01 / 200.99 | 814.61 / 814.65 |
| 384 | 64 | 119.92 / 119.86 | 176.26 / 176.23 | 651.86 / 651.90 |
| 384 | 196 | 261.53 / 241.73 | 323.12 / 323.24 | 1,306.94 / 1,306.22 |
| 384 | 576 | 567.97 / 567.96 | 652.51 / 536.84 | 2,510.52 / 2,238.03 |
| 768 | 64 | 309.77 / 276.89 | 327.78 / 327.70 | 1,309.49 / 1,305.01 |
| 768 | 196 | 875.83 / 694.76 | 797.98 / 709.87 | 3,323.07 / 3,054.85 |
| 768 | 576 | 1,636.28 / 1,636.43 | 1,506.69 / 1,407.89 | 5,797.48 / 5,615.64 |

The 196-patch encoder at width 768 improved by 1.26×. The earlier
PyTorch median of 574.7 µs remains faster. Training at width 128
changed by less than 0.1% in each case.

Each comparison covered 251,982,866 values. The maximum absolute
differences were `2.63e-6` against the previous algorithm and `6.11e-6`
against eager PyTorch, rounded up. Both passed the FP32 tolerances.
The changed summation order changed the bits of 99,399,103 values
against the control. This run did not retime PyTorch.

For each tree, build `jepa_steps.mojo` as below and run
`taskset -c 43,91 build/jepa-steps replay 16 SIDE 4 selected --width WIDTH`
for sides 8, 14 and 24. Append an existing directory to export the
snapshots. Use `python benchmarks/jepa_reference.py gpu --batch 4 --side SIDE --width WIDTH --verify REF_DIR --check MOJO_DIR`
to check that output, and `python -S benchmarks/run_jepa.py --report benchmarks/results/a100-jepa-panels.csv.gz`
for medians and p95.

#### Short attention and FP32 tiles on A100

[Raw windows](results/a100-jepa-short.csv.gz) · [Snapshot checks](results/a100-jepa-short.checks.csv)

We compared three builds on five image sizes at each width, batch
four and two independent target blocks. The control (`jbase`) uses
`9fe4d68`. The middle build (`jatt`) enables only the [new attention
schedule](a100.md#short-attention). The last build (`jsel2`) also
uses the [updated projection tiles](a100.md#partial-rows-in-fp32).
At **196 patches**, median µs for **control / attention / both** were
as follows.

| Width | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 76.41 / 76.56 / 76.50 | 133.31 / 132.69 / 132.56 | 520.42 / 507.36 / 506.68 |
| 384 | 241.87 / 242.50 / 241.71 | 326.58 / 301.54 / 301.10 | 1,305.77 / 1,178.72 / 1,135.67 |
| 768 | 694.59 / 694.84 / 687.14 | 711.55 / 653.54 / 653.25 | 3,043.55 / 2,784.37 / 2,553.08 |

Across 64, 100, 144, 196 and 256 patches, attention alone reached
1.036× the control for training and 1.024× for inference. With both
changes, the geometric means rose to 1.053× and 1.026×. Training won
14 of 15 medians, inference 21 of 30. The lowest ratios were 0.99997×
and 0.9963× rounded down. The largest gains came at width 768, where
training improved by 1.093× and inference by 1.043× on average.

Each build's replay matched its own eager execution bitwise over
408,622,110 values. Both updated builds also passed against control
replay, with maximum absolute error below `1.38e-6`. The comparison
includes the encoder, prediction, two losses and both updates with
gradients, weights, moments and teacher parameters.

```sh
taskset -c 43,91 python benchmarks/compare_jepa.py build/short.csv.gz \
    --binaries build/jbase build/jatt build/jsel2 --sides 8 10 12 14 16 \
    --reps 16 --scratch /dev/shm
python -S benchmarks/run_jepa.py --report benchmarks/results/a100-jepa-short.csv.gz
```

#### A100 kernel trace at 196 patches

[Original trace](results/a100-graph-base.tsv.gz) · [Short attention](results/a100-graph-attention.tsv.gz) ·
[Updated tiles](results/a100-graph-tiles.tsv.gz) · [CUPTI setup](reproduce.md#cuda-graph-timings-in-the-gpulab-image)

With four images and width 768, we profiled the original schedule
at `9fe4d68`, then the [short attention schedule](a100.md#short-attention)
alone, then that schedule together with the [FP32 panel changes](a100.md#partial-rows-in-fp32).
All three used selected queries. Times are **median µs inside each graph**,
from first kernel start to last kernel end over 18 launches. The last
column sums GEMM kernel time inside the training graph. The optimizer
and teacher updates run outside capture.

| Schedule | Encoder | Predict | Training graph | Training kernels | Training GEMM |
|---|---:|---:|---:|---:|---:|
| Original | 699.7 | 713.5 | 2,926.5 | 117 | 2,204.1 |
| Short attention | 699.2 | 657.2 | 2,665.3 | 117 | 2,205.0 |
| Both changes | 689.2 | 654.8 | 2,421.7 | 113 | 1,978.0 |

Short attention saved 261 µs in the training graph with the same
kernel count. The projection changes saved another 244 µs and removed
four launches. Matrix products still accounted for 82% of that graph.
The encoder already tiled its full-length queries and spent 590 µs
on GEMM after both changes. Its span fell by only 1.5%.

```sh
python -S benchmarks/graph_trace.py benchmarks/results/a100-graph-*.tsv.gz --replays 18
```

#### Matched comparison after tuning on A100

[Raw windows](results/a100-jepa-repeat.csv.gz) · [Numerical checks](results/a100-jepa-repeat.checks.csv)

The [short attention](a100.md#short-attention) and [FP32 panel](a100.md#partial-rows-in-fp32)
changes brought training on 196 patches from 1.303 ms to 1.132 ms
at width 384 and from 3.046 ms to 2.553 ms at width 768. PyTorch
took 1.175 ms and 2.400 ms respectively. The wider model still
spent most of its time in [matrix products](#a100-kernel-trace-at-196-patches).

Cells give **control / updated / fastest PyTorch** median µs for a
batch of four. The last column gives the updated training p95.
The control is `9fe4d68` and the update is `cc1b414`. Both use
replay with selected queries. Each reference is the fastest measured
combination of eager, CUDA graph or compiled graph execution with
selected or full queries. TF32 was disabled throughout.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 58.40 / 58.39 / 67.42 | 110.11 / 110.20 / 129.27 | 376.57 / 376.22 / 523.16 | 376.91 |
| 128 | 196 | 76.42 / 76.38 / 98.60 | 132.97 / 132.12 / 160.32 | 519.54 / 502.87 / 655.16 | 503.13 |
| 128 | 576 | 161.60 / 161.55 / 178.14 | 202.90 / 202.80 / 236.24 | 805.32 / 805.79 / 975.52 | 806.13 |
| 384 | 64 | 119.82 / 113.95 / 109.30 | 176.24 / 176.75 / 178.99 | 649.99 / 647.34 / 755.77 | 647.75 |
| 384 | 196 | 242.21 / 241.76 / 217.21 | 325.46 / 301.08 / 266.17 | 1,303.38 / 1,132.13 / 1,174.58 | 1,132.62 |
| 384 | 576 | 568.17 / 569.61 / 478.17 | 545.85 / 546.00 / 497.18 | 2,237.53 / 2,237.67 / 2,104.80 | 2,239.40 |
| 768 | 64 | 276.88 / 263.54 / 260.18 | 327.80 / 325.46 / 301.67 | 1,304.97 / 1,282.84 / 1,254.51 | 1,283.52 |
| 768 | 196 | 694.58 / 687.09 / 575.81 | 707.13 / 647.15 / 584.81 | 3,045.84 / 2,552.77 / 2,400.05 | 2,555.26 |
| 768 | 576 | 1,635.72 / 1,652.75 / 1,514.28 | 1,406.97 / 1,409.59 / 1,313.67 | 5,604.28 / 5,632.44 / 5,367.14 | 5,633.27 |

Relative to the control, replay improved **1.042×** in training
and **1.015×** in inference by geometric mean. The largest slowdown
was 1.04% in the 768-wide encoder at 576 patches. Relative to the
fastest PyTorch variant, training reached **1.091×** with 5/9 median
wins and inference **0.997×** with 7/18. Four training cases and five
inference cases met the p95 goal. Compiled graphs won every PyTorch
comparison. At width 128, micromojo won all nine medians. At width
768, PyTorch won all nine.

All 5,009,695,080 numerical comparisons passed, including 1,007,931,464
bitwise comparisons of Mojo eager and replay. The maximum absolute
difference was below `6.11e-6` overall and below `2.51e-6` across
the 251,982,866 values in the selected versus full comparison.

To repeat, use [the image runner](#reproducing-the-image-runs) with
GPULab cluster 101, CPUs 43 and 91 and PyTorch 2.8.0+cu126. Use the
`cc1b414` Mojo harness with both packages. Run each width separately
with `--sides 8 14 24 --batch 4 --reps 16 --trials 3` and
`--scratch /dev/shm`. The 768 run used the runner at `9fe4d68`.
Widths 128 and 384 used `abdb02d`, which releases the snapshots after
each comparison. Both runners issue the same timing commands.

```sh
python -S benchmarks/run_jepa.py benchmarks/results/a100-jepa-repeat.csv.gz --score
```

### RTX PRO 4500 Blackwell

[Raw windows](results/blackwell-jepa.csv.gz) · [Snapshot checks](results/blackwell-jepa.checks.csv) ·
[Earlier windows](results/blackwell-jepa-initial.csv.gz) · [Earlier checks](results/blackwell-jepa-initial.checks.csv)

Each cell gives **control / updated / fastest PyTorch** median µs for
four images at width 128. The last column gives the updated training p95.
The Mojo columns use replay. The control is `3648193`. The updated
build uses the matrix products from `968dab6` and the SM120 attention
schedule in `757a7a9`. We checked that limiting dynamic scratch to
SM120 in the final source preserved every selected eager and replay
snapshot from the timed build at all five lengths.

| Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|
| 64 | 30.89 / 30.89 / 43.81 | 57.55 / 57.54 / 84.98 | 194.80 / 194.84 / 435.24 | 194.92 |
| 196 | 54.94 / 49.30 / 62.54 | 75.99 / 75.97 / 99.80 | 288.21 / 288.52 / 508.16 | 288.88 |
| 576 | 100.44 / 94.33 / 97.64 | 114.82 / 106.41 / 138.72 | 480.82 / 445.46 / 695.03 | 446.89 |
| 1,024 | 235.69 / 192.51 / 188.26 | 194.74 / 180.50 / 188.21 | 883.57 / 825.15 / 943.18 | 835.25 |
| 2,304 | 852.34 / 657.68 / 656.22 | 512.29 / 456.55 / 431.47 | 2,480.57 / 2,251.22 / 2,376.91 | 2,258.07 |

For long sequences the full-attention kernel shares each 32-key
panel across up to 128 queries. A shorter sequence can fill the device
with fewer queries per block. The dispatcher estimates how many waves
each tile needs, including partial tiles. The 64-token case uses the
same short-sequence path as before.

The geometric mean speedups over the control were 1.049× in training
and 1.094× in inference. The corresponding ratios against PyTorch
were **1.493×** (5/5 medians) and **1.163×** (7/10). The p95 goal
held for 4/5 training and 5/10 inference cases. PyTorch led the two
longest encoders and the longest masked prediction. The 2,304-patch
encoder medians differed by just 0.22%. With eager Mojo the ratios
against the fastest reference were 1.290× and 1.109×. In the earlier
independent control sweep, replay won 4/5 and 5/10 medians respectively.

All 310,902,984 FP32 comparisons in the paired run passed, with maximum
absolute error below `4.89e-6`. The two Mojo versions each matched
their own eager snapshots bit for bit. The updated selected and full
query strategies agreed within `1.17e-6` across 16,291,338 values.

#### Wider encoders and rectangular projections

[Wider windows](results/blackwell-jepa-wide.csv.gz) · [Wider checks](results/blackwell-jepa-wide.checks.csv) ·
[Tile comparison](results/blackwell-jepa-rectangular.csv.gz) · [Changes from the earlier schedule](results/blackwell-jepa-rectangular.checks.csv)

The [rectangular products](blackwell.md#rectangular-products-and-short-optimizer-lists)
in `5be915d` also changed some image projections. We first compared
against `757a7a9` on GPU 1, logical CPUs 17 and 37. The same 128-wide
batch of four used selected queries, 24 iterations per window, three
trials and alternating build order. The largest change was at 1,024
patches. Prediction fell from 182.88 to 166.31 µs and training from
820.38 to 781.37 µs. The other four training medians moved by less
than 0.2%. Across the five shapes plus the six below, all 522,956,844
eager and replay values agreed with the previous schedule to within
`1.20e-6`.

We then reran the PyTorch comparison with six and twelve heads on
the same GPU. Each cell gives **control / updated / fastest PyTorch**
median µs with four images and 16 calls per window. The last column
gives the updated replay training p95. Use the batch-four command
with `--sides 8 14 24 --reps 16`, once with `--width 384` and once with
`--width 768`. Build the control at `3648193` and the update at
`5be915d`.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 384 | 64 | 83.03 / 83.04 / 115.64 | 104.72 / 104.72 / 120.05 | 374.66 / 374.54 / 716.16 | 375.51 |
| 384 | 196 | 187.31 / 176.72 / 177.45 | 195.48 / 195.22 / 202.70 | 876.51 / 849.41 / 1,061.11 | 854.01 |
| 384 | 576 | 435.12 / 418.21 / 395.49 | 364.39 / 354.28 / 399.50 | 1,581.41 / 1,554.76 / 1,919.15 | 1,586.62 |
| 768 | 64 | 183.65 / 183.42 / 181.45 | 205.06 / 204.96 / 208.77 | 1,018.58 / 1,018.14 / 1,380.39 | 1,021.06 |
| 768 | 196 | 535.89 / 521.67 / 423.93 | 576.70 / 578.62 / 457.74 | 2,462.96 / 2,457.19 / 2,367.00 | 2,473.79 |
| 768 | 576 | 1,109.17 / 1,055.03 / 1,019.47 | 948.12 / 936.37 / 933.67 | 4,082.07 / 4,004.92 / 4,571.59 | 4,032.70 |

At width 384 the geometric mean ratios against PyTorch were **1.434×**
for training (3/3 wins) and **1.100×** for inference (5/6). At 768
they were **1.142×** (2/3) and **0.924×** (1/6). PyTorch led all
three 768-wide operations at 196 patches. The largest relative median
absolute deviation among these replay cases was 0.582%.

All 4,876,775,664 FP32 comparisons passed with maximum absolute error
below `4.92e-6`. The two builds matched their own eager snapshots
bit for bit across 980,748,336 values. The updated selected and full
query variants agreed to within `3.34e-6` across 245,187,084 values.

#### Partial row panels

[Raw windows](results/blackwell-jepa-rows.csv.gz) · [Per-file checks](results/blackwell-jepa-rows.checks.csv)

The [FP32 panel changes](blackwell.md#partial-rows-and-short-grids)
addressed the 196-patch case. At batch four the full encoder uses 784
rows. The visible branch uses 392 and each of the two target blocks
uses 196. None fills an integral number of 32-row tiles.

On GPU 1, each cell below gives the median µs for the baseline
(`939a527`), masked copies (`be73201`) and the additional 64×128 panel
(`35b53aa`). Each replay measurement covers three trials of seven
windows with 16 calls per window.

| Width | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 49.39 / 49.39 / 49.39 | 76.08 / 76.08 / 76.07 | 290.48 / 290.61 / 290.15 |
| 384 | 178.81 / 135.51 / 135.50 | 198.42 / 191.96 / 191.93 | 820.50 / 790.99 / 790.88 |
| 768 | 525.21 / 420.50 / 363.13 | 558.95 / 464.02 / 466.03 | 2,466.27 / 2,231.19 / 2,225.27 |

Across all 11 shapes, both candidates passed 261,478,422 comparisons
each against the original, with maximum absolute error below `2.60e-6`.
All three matched their own eager snapshots bitwise. At width 768 and
196 patches the final encoder reached 1.45× the original throughput
and training reached 1.11×. The smaller panel mainly helped the
encoder. Prediction was slightly faster with masked copies alone.

To repeat, build `jepa_steps.mojo` at each revision with
`-O3 -I . -I examples`, in the order above. Run

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python benchmarks/compare_jepa.py \
    build/rows.csv.gz --scratch /dev/shm --binaries build/jepa-steps build/jmask build/jhalf
python3 benchmarks/run_jepa.py benchmarks/results/blackwell-jepa-rows.csv.gz --report
```

[PyTorch comparison](results/blackwell-jepa-panels-torch.csv.gz) · [Snapshot checks](results/blackwell-jepa-panels-torch.checks.csv)

We repeated the comparison on GPU 0 with the [aligned copy path](blackwell.md#partial-rows-and-short-grids)
restored (`67d5eed` versus `939a527`), this time including eager,
CUDA graph and compiled PyTorch. The two-block run used the same batch
and window sizes, at 64, 196 and 576 patches for all widths plus 1,024
and 2,304 for width 128. At 768 channels and 196 patches, encoder time
fell from 518.41 to 357.18 µs and training from 2,421.62 to 2,192.33 µs.
The best PyTorch times were 420.17 and 2,341.76 µs respectively.
PyTorch still led masked prediction at that shape, 454.34 versus 481.86 µs.

Across all 11 shapes, replay beat the fastest measured PyTorch median
in 11/11 training cases (geometric mean **1.400×**) and 16/22 inference
cases (**1.129×**). Training and inference met the p95 target in 9/11
and 11/22 cases. Against the previous Mojo build the ratios were 1.012×
and 1.041×. All 5,187,678,648 FP32 comparisons passed, with maximum
absolute error below `5.46e-6`. These include 1,045,913,688 bitwise
comparisons of each Mojo build with its own eager execution.

#### Short attention in the full image model

[Raw windows](results/blackwell-jepa-short.csv.gz) · [Snapshot checks](results/blackwell-jepa-short.checks.csv) ·
[BF16 comparison](jepa-precision.md#short-attention-with-matched-projection-precision)

The [short-attention schedule](blackwell.md#short-image-attention)
also tiles selected queries in the visible encoder, teacher and
predictor. At a grid of 14×14 those three operations have 98, 98 and
49 queries per head respectively. The full encoder still has 196.
At 768 channels this closed the remaining masked prediction gap at that
grid size.

Each cell gives **control / updated / fastest PyTorch** median µs for
four images. The final column is the updated training p95. The control
is `939a527` and the updated version is `7de4aa6`, which also includes
the partial row panels. The two Mojo columns use replay. The best
PyTorch median in each case came from a compiled CUDA graph.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 30.98 / 30.98 / 43.96 | 57.66 / 57.66 / 85.24 | 194.85 / 194.87 / 435.73 | 194.98 |
| 128 | 196 | 49.31 / 49.28 / 64.46 | 76.05 / 73.83 / 99.93 | 288.25 / 272.60 / 506.37 | 272.75 |
| 128 | 576 | 94.35 / 94.34 / 98.15 | 106.27 / 105.92 / 139.64 | 435.76 / 436.78 / 693.34 | 443.49 |
| 384 | 64 | 82.85 / 75.79 / 114.71 | 104.76 / 104.66 / 120.10 | 373.20 / 366.22 / 715.19 | 366.51 |
| 384 | 196 | 175.56 / 133.27 / 175.95 | 193.93 / 154.71 / 201.95 | 841.24 / 677.36 / 1,052.94 | 678.59 |
| 384 | 576 | 415.73 / 415.19 / 392.03 | 350.53 / 350.02 / 398.32 | 1,539.36 / 1,538.71 / 1,912.12 | 1,569.99 |
| 768 | 64 | 181.89 / 161.41 / 178.70 | 204.53 / 200.25 / 208.64 | 1,006.98 / 983.74 / 1,377.17 | 987.93 |
| 768 | 196 | 518.79 / 357.57 / 420.56 | 571.36 / 410.88 / 453.96 | 2,419.06 / 1,867.16 / 2,342.41 | 1,877.62 |
| 768 | 576 | 1,044.76 / 1,041.85 / 1,012.64 | 923.07 / 920.79 / 925.61 | 3,959.37 / 3,966.47 / 4,514.90 | 3,985.29 |

Across these nine shapes, training reached **1.543×** the throughput
of the fastest measured PyTorch runs and inference **1.193×** by
geometric mean. The medians won 9/9 and 16/18 cases. The p95 goal
held in 9/9 and 12/18. PyTorch led the two wider encoders at 576
patches. Relative to the Mojo control, the geometric means were
1.065× and 1.085×. The biggest regression was 0.24% on the
128-channel training step at 576 patches.

All 5,009,695,080 FP32 comparisons passed, with maximum absolute error
below `5.02e-6`. These include 1,007,931,464 bitwise eager versus replay
comparisons. Selected and full queries agreed within `3.34e-6` on
251,982,866 values in the updated build.

To repeat, use the [GPU instructions](#reproducing-the-image-runs)
with GPU 0 and CPUs 16 and 36, Python scripts at `6dc2dea` and the
two builds above. Run once per width with `--sides 8 14 24 --batch 4
--reps 16 --trials 3`. The archive concatenates the three runs under
one header. Recompute the comparisons with

```bash
python3 -S benchmarks/run_jepa.py benchmarks/results/blackwell-jepa-short.csv.gz --score
```

#### Checking the cutoff across neighboring image sizes

[FP32 windows](results/blackwell-jepa-cutoff.csv.gz) · [Checks](results/blackwell-jepa-cutoff.checks.csv)

A separate run isolated [the cutoff](blackwell.md#fewer-rows-per-multiprocessor)
from the matrix changes. On GPU 0 the [comparison harness](compare_jepa.py)
rotated the same three builds for all 15 combinations of encoder
widths 128, 384 and 768 with grid sides 8, 10, 12, 14 and 16. The
table gives selected-query replay medians in µs for the 14×14 grid
with four images and 16 calls per window.

| Width | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 49.36 / 49.29 / 49.36 | 76.05 / 73.84 / 71.97 | 289.00 / 272.63 / 265.34 |
| 384 | 133.26 / 133.26 / 133.27 | 188.65 / 155.02 / 154.98 | 774.72 / 647.84 / 647.43 |
| 768 | 356.84 / 356.87 / 356.78 | 458.39 / 393.82 / 393.65 | 2,169.87 / 1,831.17 / 1,834.62 |

In column order the three builds are `67d5eed` (original attention),
`7de4aa6` (first cutoff) and `6e0508f` (lower cutoff). Across all 15
shapes, the lower cutoff reached 1.078× the original training throughput
and 1.059× the inference throughput. The corresponding ratios against the
first cutoff were 1.009× and 1.005×. At width 128 the 64-patch
encoder improved from 30.99 to 29.00 µs. No case lost more than 0.2%
relative to the first cutoff.

Each candidate passed 408,622,110 comparisons against the original
with maximum absolute error below `1.67e-6`. All three builds matched
their own eager snapshots bitwise. To repeat, pass the binaries in
the order above with `--sides 8 10 12 14 16`.

[PyTorch repeat](results/blackwell-jepa-cutoff-torch.csv.gz) · [Checks](results/blackwell-jepa-cutoff-torch.checks.csv)

Of the nine shapes in the PyTorch table, the lower threshold changes
dispatch at width 128 for 64 and 196 patches. We repeated those two
comparisons with `6e0508f`. At 64 patches the encoder took 28.98 µs
versus 43.92 µs for PyTorch. At 196 patches, prediction and training
took 72.01 and 265.31 µs versus 99.68 and 506.38 µs. All six median
and p95 comparisons met their targets. All 79,022,160 checks passed,
with maximum absolute error below `4.06e-6`. These separate repeats
leave the original nine-shape score intact.

#### Sharing the predictor context

| Target blocks | Prediction | Prediction p95 | Training | Training p95 | Windows and verification |
|---:|---:|---:|---:|---:|---|
| 2 | 1.0002× | 0.9993× | 0.9986× | 0.9996× | [Windows](results/blackwell-jepa-2.csv.gz) · [Checks](results/blackwell-jepa-2.checks.csv) |
| 4 | 1.0492× | 1.0516× | 1.0449× | 1.0407× | [Windows](results/blackwell-jepa-4.csv.gz) · [Checks](results/blackwell-jepa-4.checks.csv) |
| 8 | 1.1038× | 1.1084× | 1.0890× | 1.0894× | [Windows](results/blackwell-jepa-8.csv.gz) · [Checks](results/blackwell-jepa-8.checks.csv) |

With `C` visible patches and `K` target blocks of `T` patches
each, the earlier predictor projected `K(C + T)` rows of keys and
values per image. The [updated predictor](../examples/jepa.mojo)
projects `C + KT` rows, then copies the common prefix and each private
suffix into separate attention sequences. Backward sums each context
gradient in a fixed order. The two-block control keeps the original
schedule. For eight blocks with half the patches visible, each
projection processes two ninths as many rows.

Each ratio is the geometric mean of original time divided by updated
time over widths 128, 384 and 768 and grids of 64, 256 and 576 patches.
The same two quadrants are hidden in both builds. Increasing the block
count divides the targets in their existing order, changing which
tokens can attend to each other. Compare timings **within** a row.

All 18 prediction and 18 training medians improved at four and eight
blocks. At 768 channels, 576 patches and eight blocks, prediction fell
from 1,334.35 to 1,162.12 µs, training from 5,360.62 to 4,788.59 µs.
For each block count the updated build passed 253,058,066 comparisons
against the original. Maximum absolute differences were 0, below
`1.55e-6` and below `1.91e-6` respectively. Each build also passed
bitwise checks between eager and replay. The [unit test](../tests/test_jepa.mojo)
uses a different visible fraction and a nonuniform gradient seed,
and exchanges individual target IDs to check isolation.

For an [independent four-block comparison](results/blackwell-jepa-4-torch.csv.gz)
at 384 channels and 256 patches, Mojo replay took 174.30 µs for the
encoder, 215.91 µs for prediction and 876.87 µs for training. The
fastest PyTorch variant for each was the compiled CUDA graph, at
204.80, 233.72 and 1,207.04 µs. All [335,198,248 comparisons](results/blackwell-jepa-4-torch.checks.csv)
passed, with maximum absolute error below `4.18e-6`.

Use the harness at `aa36eac` and the package at `94ee0ef`. Substitute
the examples from `fafe4ed` for the control. With GPU 1 and CPUs 17
and 37, each measure covers three trials, seven windows and 16 calls
per window.

```bash
mkdir -p build/control
git archive fafe4ed examples | tar -xf - -C build/control
pixi run --locked mojo build -O3 -I . -I build/control/examples benchmarks/jepa_steps.mojo -o build/jrepeat
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_steps.mojo -o build/jfinal
for k in 2 4 8; do
    CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python benchmarks/compare_jepa.py "build/blocks-$k.csv.gz" \
        --binaries build/jrepeat build/jfinal --blocks "$k" --sides 8 16 24 --scratch /dev/shm
done
CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python benchmarks/run_jepa.py build/blocks-4-torch.csv.gz \
    --before build/jrepeat --binary build/jfinal --width 384 --blocks 4 --sides 16 --reps 16 --scratch /dev/shm
```

### Xeon Platinum 8168

[Raw windows](results/xeon-jepa.csv.gz) · [Snapshot checks](results/xeon-jepa.checks.csv)

The CPU runs at `b6df2ed` used three physical cores. Each window contains
eight iterations at batch one or two iterations at batch four.
Each cell gives the **median µs** for the first
JEPA implementation, the updated one with selected queries and the fastest
eager PyTorch reference, in that order. The last column also gives the
updated training p95.

| Batch | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 375 / 332 / 457 | 899 / 372 / 715 | 2,727 / 1,795 / 5,406 | 1,852 |
| 1 | 196 | 750 / 709 / 714 | 1,650 / 759 / 1,097 | 4,378 / 3,489 / 6,891 | 3,691 |
| 1 | 576 | 3,767 / 1,539 / 1,787 | 3,216 / 1,445 / 1,801 | 13,294 / 6,558 / 10,620 | 7,256 |
| 1 | 1,024 | 9,682 / 4,385 / 4,402 | 7,836 / 2,852 / 3,289 | 38,551 / 13,985 / 17,339 | 14,325 |
| 4 | 64 | 1,016 / 722 / 985 | 1,281 / 742 / 1,061 | 4,539 / 3,440 / 6,757 | 3,555 |
| 4 | 196 | 3,364 / 2,242 / 1,933 | 2,638 / 1,973 / 1,925 | 11,589 / 9,562 / 10,391 | 10,034 |
| 4 | 576 | 16,440 / 6,046 / 10,575 | 10,726 / 4,531 / 5,044 | 52,054 / 23,709 / 22,697 | 26,050 |
| 4 | 1,024 | 38,690 / 17,319 / 23,293 | 27,174 / 9,873 / 11,168 | 147,164 / 58,642 / 44,896 | 65,245 |

At batch one training improved **1.81×** by geometric mean against the first version
and **1.86×** against eager PyTorch. Inference improved **1.95×** and
**1.26×** respectively. All 12 medians were lower, though the encoder
leads at 196 and 1,024 patches were smaller than 1%, within the observed
variation. Relative median absolute deviation reached 5.63% on the
64-patch encoder. At 1,024 patches the selected training step took
13.98 ms versus 22.07 ms for full queries.

At batch four training reached **1.72×** the initial rate and **1.12×**
the PyTorch rate. Inference reached **1.93×** and **1.22×** respectively.
PyTorch led both inference tasks at 196 patches and training at 576 and
1,024 patches. The 1,024-patch training step dropped from 92.50 to
58.64 ms with selected queries, still above PyTorch's 44.90 ms.
Across both batches all 109,761,120 FP32 comparisons passed, with
maximum absolute error `1.85e-6` rounded up.

Masked prediction also spends time gathering the visible features and
positions. At 1,024 patches, a separate timing of the three stages that
include these gathers dropped from a combined 1,135 to 218 µs between
`9447fab` and `391612c`. The [indexed operations](../micromojo/tensor.mojo)
copy contiguous rows and split the reverse pass into disjoint column
ranges. Each worker sees repeated indices in the original order.

The [CPU attention path](../micromojo/_attention.mojo) transposes groups
of 16 tokens in temporary storage on wide SIMD hosts. Eight queries
share each slice. Forward normalizes in blocks of 512, and the two
reverse sweeps use blocks of 256. At most 16 KiB per worker holds the
scores or their derivatives on the stack. The earlier
[allocation probe](results/xeon-live.csv) compares transposing 16 tokens
with direct loads. At batch four and 1,024 patches, selected training peak
grew from 44,917,512 to 46,883,592 live tensor bytes. The two inference
peaks were unchanged. The temporary scales linearly with the token count.

### Reproducing the image runs

Use the locked environment for Mojo and a Python environment with NumPy
and PyTorch for the reference. Build both versions with the same compiler.
On the CPU worker add `--target-accelerator=none` to both Mojo commands.

```sh
mkdir -p build/je-original
git archive 14c5552 micromojo examples benchmarks/jepa_steps.mojo benchmarks/steps.mojo |
    tar -xf - -C build/je-original
pixi run --locked mojo build -O3 -I build/je-original -I build/je-original/examples \
    build/je-original/benchmarks/jepa_steps.mojo -o build/jepa-baseline
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_steps.mojo -o build/jepa-steps
```

The GPU process used the two logical CPUs in its allocation on the local NUMA
node. Adjust affinity for the host. Choose a writable scratch directory with
room for one grid's snapshots. The runner retains the timings and a separate
CSV of numerical checks. Set `--trials 0` for verification alone.
Set `--width` to a positive multiple of 64 to vary the number of heads.
Repeat the flag to put several widths in one archive. Each trial visits
every width and side, reversing the shape order on even trials.
Encoder and predictor heads stay at 64 and 32 channels respectively.
For instance, `--width 384` gives both blocks six heads. The runner
checks the wider model against PyTorch, including both updates, and
scores each width separately. Archives without a width column use 128.
For a wider comparison, build both packages with the current harness
or omit `--before` when the older executable only supports 128.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=2 CUDA_VISIBLE_DEVICES=0 ALLOW_TF32=0
taskset -c 33,81 python benchmarks/run_jepa.py build/b4.csv.gz --before build/jepa-baseline \
    --scratch /dev/shm --sides 8 14 24 32 48 --batch 4 --reps 32 --trials 3
taskset -c 33,81 python benchmarks/run_jepa.py build/b1.csv.gz --before build/jepa-baseline \
    --scratch /dev/shm --sides 8 14 24 32 --batch 1 --reps 32 --trials 3
taskset -c 33,81 python benchmarks/run_jepa.py build/widths.csv.gz \
    --scratch /dev/shm --sides 8 14 24 --batch 4 --reps 16 --width 128 --width 384 --width 768
python -S benchmarks/run_jepa.py build/widths.csv.gz --score
```

To compare two or more Mojo builds at batch four, use the same
`--width` flags with [compare_jepa.py](compare_jepa.py). Each build
runs the selected queries and checks its replay against eager execution.
Replay also has to agree with the first build within FP32 tolerance.
The default widths are 128, 384 and 768. For a finer sweep, build
both binaries with the width-aware harness and run, for example,

```sh
python benchmarks/compare_jepa.py build/intermediate.csv.gz \
    --binaries build/control build/candidate --scratch /dev/shm \
    --sides 8 14 24 --width 192 --width 256 --width 320
python -S benchmarks/run_jepa.py build/intermediate.csv.gz --compare control
```

Pass the binary's file name to `--compare`. The two geometric means use
the control median and p95 divided by the corresponding candidate times.
Wins and the minimum ratio use medians. Each shape gets one vote per
operation. The `infer` row pools encoder and prediction ratios. For
example, use `--compare jbase` on [the A100 sweep](results/a100-jepa-short.csv.gz).

For [Blackwell](#rtx-pro-4500-blackwell) use logical CPUs `16,36` on
the Xeon w5-3535X, GPU 0, PyTorch 2.8.0+cu128 and the batch-four
command with `--reps 24`. Build the control with `3648193`.

For the [A100](#a100-pcie) use CPU affinity `43,91` on this worker,
`c559807` in the control build and the batch-four command above.
To reproduce the width-128 schedule on its original package, extract
`d5e6454` and replace just `micromojo/_tiled_attention.mojo` with
the file from `bc02567`.

For the wider runs, build the `c559807` package and examples with the
width-aware `benchmarks/jepa_steps.mojo` from `bb1bb77`. Use `b4e80c5`
for the updated executable and Python runner. The model and package in
that tree are from `d92baa2`. Change the batch-four options to
`--sides 8 14 24 --batch 4 --reps 16 --trials 3` and run once for each
of `--width 384` and `--width 768`, using separate output paths.

For the Xeon build, use one logical CPU per physical core. The job had
logical CPUs 35–37 and their siblings 83–85.

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export MODULAR_ENABLE_AFFINITY=true MODULAR_THREAD_BUSY_WAIT_US=2000
taskset -c 35-37 python benchmarks/run_jepa.py build/xeon.csv.gz --cpu --before build/jepa-baseline \
    --scratch /dev/shm --sides 8 14 24 32 --batch 1 --reps 8 --trials 3
taskset -c 35-37 python benchmarks/run_jepa.py build/xeon-b4.csv.gz --cpu --before build/jepa-baseline \
    --scratch /dev/shm --sides 8 14 24 32 --batch 4 --reps 2 --trials 3
```

Use `python3 benchmarks/run_jepa.py --report build/b4.csv.gz` for all
medians, p95s, examples per second, relative median absolute deviations
and warmup times. Replace `--report` with `--score` for the fastest reference
per case, geometric mean speedups and the count of p95s within 90% of
that reference's p95. For multiple widths, the `all` rows count each
measured shape once. A width with extra patch counts contributes more
cases. Both commands use only the Python standard library.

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
gradient. The largest absolute difference was `8.72e-7` rounded up.

| Steps | Infer, recompute | Infer, reuse | Train, recompute | Train, reuse |
|---:|---:|---:|---:|---:|
| 2 | 114 / 114 | 108 / 108 | 335 / 335 | 322 / 322 |
| 4 | 249 / 249 | 213 / 213 | 771 / 773 | 649 / 649 |
| 8 | 573 / 575 | 427 / 428 | 1,913 / 1,916 | 1,372 / 1,374 |
| 12 | 988 / 998 | 654 / 654 | 3,344 / 3,347 | 2,149 / 2,151 |

Recomputing a full causal prefix at every step repeats the projections
and takes cubic attention work in the number of steps. Reusing the keys
and values and computing only the current visual queries brings attention
work down to quadratic. The model appends each new key and value tensor
without detaching earlier predictions. These functional concatenations
still copy a growing prefix and can retain quadratic storage for backward.

To reproduce the measurements from `e2c061c`, choose the CPUs local to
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

### Preallocated inference prefixes

[A100 windows and storage](results/a100-rollout.csv.gz) · [Rollout harness](jepa_rollout.mojo)

Here both versions project each action step once. One appends the next
keys and values with `Tensor.cat`. The other allocates `KVCache` for the
entire rollout, then writes only the new rows. Both compute all predicted
frames. The batch has four sequences, 64 visual queries per frame and two
additional condition tokens per step. This run uses the FP32 action model
from `372bc78` with the original host initialization from `d92baa2`.
Initialization is outside the graph.

Times are **median / p95 µs** per complete rollout, with 16 replays
per window. Storage measures the sum of buffer sizes retained by the
recording, including intermediate results and workspace. It excludes
parameters and inputs allocated before capture, allocator overhead,
and runtime graph metadata.

| Steps | Append | Preallocate | Append MiB | Preallocate MiB |
|---:|---:|---:|---:|---:|
| 2 | 136.7 / 136.8 | 136.7 / 137.8 | 3.20 | 3.20 |
| 4 | 275.7 / 276.5 | 272.6 / 273.0 | 6.91 | 6.27 |
| 8 | 592.2 / 592.5 | 580.4 / 580.6 | 15.89 | 12.41 |
| 12 | 948.4 / 948.7 | 926.9 / 927.2 | 26.93 | 18.55 |
| 24 | 2,220.3 / 2,220.8 | 2,104.3 / 2,104.7 | 72.43 | 36.98 |
| 48 | 5,660.3 / 5,661.2 | 5,411.5 / 5,416.9 | 219.11 | 73.84 |

At 48 steps preallocation saved 145.27 MiB and 249 µs. At two steps
there was no median gain at the displayed precision. Maximum absolute
difference over every prediction on the first replay of each pair was
zero. Writing K and V in separate launches made the four shortest
rollouts slower. The cache writes both in one launch for chunks whose
size per batch item is divisible by four.

Use the same build command as above with the current harness. The last
flag selects the comparison between two inference implementations.

```sh
for steps in 2 4 8 12 24 48
do
    for reverse in 0 1 0
    do
        taskset -c 43,91 build/rollout 16 "$steps" 4 64 "$reverse" --cache
    done
done
```

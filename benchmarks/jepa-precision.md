# BF16 projections for image prediction

[Raw windows](results/a100-jepa-precision.csv.gz) · [Snapshot differences](results/a100-jepa-precision.checks.csv) ·
[Runner](jepa_precision.py) · [Model](../examples/jepa.mojo)

The [FP32 comparison](jepa.md#a100-pcie) holds the precision fixed.
Here the same model changes precision. Both runs use the same inputs,
mask, initial parameters, patch counts and selected queries. The mixed
version rounds the input and weight of each projection to BF16 and
accumulates into FP32. Backward rounds both operands of each gradient
product, including its incoming gradient. Residuals, bias, attention
scores and values, normalization, Smooth L1, AdamW and the momentum
encoder update retain FP32 arithmetic.

## A100 PCIe

The [A100 worker](a100.md) ran the model from `d92baa2` at batch four.
The encoder and predictor use one block each. The predictor has half
the encoder width. Increasing the width grows the number of attention
heads, with 64 channels per encoder head and 32 per predictor head.

Each time is **median µs for FP32 / mixed** over 21 synchronized windows
of 16 replays. The order alternates across trials and shapes. Training
includes both encoders, predictor, loss, reverse pass, optimizer and
moving average. The final columns give the root mean square difference
between initial masked predictions and the two losses at update two.

| Width | Patches | Encoder | Predict | Train | Prediction RMS | Second loss |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 58.5 / 47.8 | 109.9 / 97.1 | 379.1 / 320.7 | 0.00157 | 0.532300 / 0.532140 |
| 128 | 196 | 77.1 / 76.9 | 133.1 / 145.9 | 521.5 / 537.8 | 0.00167 | 0.517179 / 0.517207 |
| 128 | 576 | 163.6 / 134.3 | 201.2 / 202.0 | 814.7 / 768.3 | 0.00156 | 0.505166 / 0.505209 |
| 384 | 64 | 120.3 / 78.4 | 176.5 / 148.1 | 652.1 / 538.1 | 0.00172 | 0.494166 / 0.494078 |
| 384 | 196 | 261.6 / 139.4 | 323.2 / 239.7 | 1,306.8 / 897.6 | 0.00166 | 0.523955 / 0.523950 |
| 384 | 576 | 567.9 / 293.4 | 652.3 / 322.8 | 2,511.2 / 1,286.4 | 0.00163 | 0.532597 / 0.532544 |
| 768 | 64 | 309.9 / 139.6 | 327.7 / 213.4 | 1,309.2 / 847.0 | 0.00171 | 0.488515 / 0.488562 |
| 768 | 196 | 875.8 / 236.4 | 797.5 / 367.5 | 3,323.6 / 1,492.2 | 0.00160 | 0.493742 / 0.493746 |
| 768 | 576 | 1,636.7 / 628.5 | 1,506.8 / 547.5 | 5,797.7 / 2,341.8 | 0.00167 | 0.480096 / 0.480080 |

At width 768 the geometric mean speedups over FP32 were **2.04×** for
training and **2.41×** for inference. At width 384 the ratios were
1.51× and 1.62×. At width 128, mixed execution regressed on prediction
at 196 and 576 patches and training at 196 patches. The geometric means
were 1.07× for both training and inference. FP32 remains the default.

Within each precision all 251,982,866 values agreed bit for bit between
eager and replay. Across precisions, 14,050,916 values differed by more
than `2e-5 + 2e-4 * abs(fp32)`. The largest absolute difference was
below 0.010 and the largest loss change was below 0.000161. The
[small independent oracle](../tests/test_jepa_mixed.mojo) rounds FP32
bit patterns explicitly, evaluates every row and checks all gradients,
moments, weights and teacher updates. Two synthetic updates cannot
establish representation quality or convergence.

### FP32 residuals and complete output tiles

[Raw windows](results/a100-jepa-tiles.csv.gz) · [Snapshot checks](results/a100-jepa-tiles.checks.csv)

A second sweep kept both original binaries and added a third, mixed
build. It adds residuals in FP32 before storing the projection output,
then skips row and column checks when the matrix fills every tile.
Odd column counts still use a masked final store. The table shows
**median µs for original / updated BF16** from this sweep.

| Width | Patches | Encoder | Predict | Train |
|---:|---:|---:|---:|---:|
| 128 | 64 | 47.9 / 44.7 | 97.2 / 88.7 | 320.7 / 312.7 |
| 128 | 196 | 76.9 / 74.6 | 145.8 / 139.8 | 537.8 / 522.9 |
| 128 | 576 | 134.4 / 122.2 | 201.6 / 185.0 | 766.6 / 730.1 |
| 384 | 64 | 78.5 / 73.2 | 148.2 / 133.8 | 538.2 / 513.1 |
| 384 | 196 | 139.4 / 138.4 | 239.6 / 231.0 | 897.4 / 880.2 |
| 384 | 576 | 293.7 / 279.9 | 322.9 / 294.9 | 1,284.6 / 1,228.2 |
| 768 | 64 | 139.7 / 132.7 | 213.4 / 199.2 | 845.8 / 814.0 |
| 768 | 196 | 236.3 / 242.0 | 367.7 / 368.8 | 1,491.6 / 1,496.0 |
| 768 | 576 | 628.8 / 590.2 | 547.6 / 514.3 | 2,341.2 / 2,267.2 |

The two mixed builds agreed bit for bit on all 251,982,866 values.
The updated build reached 1.056× the original inference throughput
and 1.032× the training throughput by geometric mean. All three
regressions were at 196 patches and width 768. Against **this sweep's**
FP32 control the ratios were 1.70× and 1.54× overall. The largest
width reached 2.50× for inference and 2.09× for training. The FP32
control predates the later Ampere matrix scheduling changes.

### Packing partial panels

[Raw windows](results/a100-jepa-packing.csv.gz) · [Snapshot checks](results/a100-jepa-packing.checks.csv)

The [vector copies and stores](a100.md) in `6503c13` recovered the
losses at width 768 and 196 patches. With four images, the following
**median µs before / after** include all casts and packing. The control
uses `9fe4d68` for both precisions. Both mixed binaries use the same
attention schedule.

| Width at 196 patches | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 73.14 / 67.03 | 137.97 / 123.09 | 518.12 / 482.69 |
| 384 | 134.94 / 124.54 | 226.41 / 213.85 | 863.57 / 824.12 |
| 768 | 240.63 / 225.38 | 363.28 / 342.82 | 1,473.12 / 1,419.54 |

Across widths and 64, 196 and 576 patches, 16 of 18 inference medians
and eight of nine training medians fell. Geometric mean ratios were
1.030× and 1.021× respectively. The other medians changed by less
than 0.1%. All 251,982,866 values agreed bit for bit between mixed
builds, including optimizer and teacher states. Against FP32 the new
mixed path reached 1.688× for inference and 1.536× for training.
14,050,939 values exceeded the FP32 error bound, with maximum
absolute difference below 0.009971. The largest change in a scalar
training loss was below 0.000161.

## Reproduce

Use the [locked GPU setup](reproduce.md#gpulab-storage) and CPU affinity
appropriate to the worker. Build both binaries from the same package
and examples. The runner rejects mislabeled timings and any bitwise
replay differences. It records cross-precision differences separately.

```sh
mkdir -p build
pixi run --locked test-jepa-mixed
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_steps.mojo -o build/jepa-steps
pixi run --locked mojo build -O3 -I . -I examples -D BF16=1 benchmarks/jepa_steps.mojo -o build/jepa-steps-bf16
taskset -c 43,91 python benchmarks/jepa_precision.py build/precision.csv.gz --scratch /dev/shm
python3 benchmarks/run_jepa.py --report build/precision.csv.gz
```

For the second sweep use `b4e80c5` for both controls. To reproduce the
third build, apply the following changes to a clean copy of that tree
and recompile with `-D BF16=1` under a separate binary name.

```sh
git diff 668ac40 6fd3adf -- micromojo/_mma.mojo micromojo/_hopper.mojo micromojo/tensor.mojo | git apply
```

Pass the original mixed binary as
`--before-bf16` and the new mixed binary as `--bf16`. The updated
128-wide kernel is selected only on whole tiles. The measured version
rechecked that condition at dispatch.

## Locating BF16 discrepancies across implementations

[Stage checks](results/a100-jepa-audit.csv) · [Mojo export](jepa_audit.mojo) · [PyTorch audit](jepa_audit.py)

The second sweep's updated A100 encoder also ran with an independent
PyTorch 2.8 reference. First the Mojo exporter checks that extracting
intermediates leaves every final encoder value unchanged. The reference
then runs each stage twice. One pass takes the preceding PyTorch
outputs. The other takes the exact Mojo inputs to that operation.
BF16 matrix inputs, FP32 accumulation and output, FP32 attention,
tanh GELU and FP32 residual additions are common to both.

With matched inputs, all 30,132,480 values met the FP32 bound
`2e-5 + 2e-4 * abs(reference)`. The largest absolute difference was
`5.49e-6` rounded up. With independent forward passes, small differences
at the first layer normalization were enough to round some of the
**next projection's inputs** differently. The first FP32 failures
occurred in the query projection at every size.

| Patches | Width | Norm 1 max error | Different BF16 codes after norm 1 | Queries outside | Final values outside | Final max error |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 128 | 7.15e-7 | 2 | 49 | 1,257 | 0.001901 |
| 196 | 384 | 7.15e-7 | 16 | 777 | 31,413 | 0.002329 |
| 576 | 768 | 9.54e-7 | 103 | 6,693 | 311,899 | 0.002408 |

For example, feeding the Mojo normalization directly into PyTorch
at width 768 reduced the maximum query difference from 0.000282
to zero. This isolates an error source while retaining the failed
end-to-end comparisons. The audit does not establish mixed-precision
training equivalence or a speed comparison across frameworks.

```sh
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_audit.mojo -o build/jepa-audit
taskset -c 43,91 python benchmarks/jepa_audit.py build/audit.csv --scratch /dev/shm
```

## RTX PRO 4500 Blackwell

[Initial windows](results/blackwell-jepa-precision.csv.gz) · [Repeat](results/blackwell-jepa-precision-repeat.csv.gz) ·
[Snapshot checks for both](results/blackwell-jepa-precision.checks.csv) · [Stage audit](results/blackwell-jepa-audit.csv)

GPULab cluster 104, driver 615.71.09, GPU 1, Xeon w5-3535X, logical
CPUs 17 and 37. Use the same three-binary commands as above with
`CUDA_VISIBLE_DEVICES=1`. Build the original mixed version at `b4e80c5`
and both newer binaries with the library at `3648193`. Use the CUDA
12.8 build of PyTorch 2.8 for the audit.

The first sweep shared CPU cores with the build queue. It improved
18/18 inference and 9/9 training medians over the earlier mixed build,
by 1.045× and 1.029× in geometric mean. Several training tails were
long, including 2,982 µs p95 against 2,330 µs median at 576 patches
and width 768. We repeated the run with compilation on separate
cores. Below are **repeat medians in µs for FP32 / original mixed /
updated mixed**, then the updated mixed training p95.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 31.0 / 28.9 / 27.3 | 57.7 / 51.3 / 47.2 | 194.9 / 170.3 / 164.0 | 164.1 |
| 128 | 196 | 54.8 / 49.5 / 47.4 | 76.1 / 78.2 / 76.0 | 289.2 / 285.0 / 276.8 | 276.9 |
| 128 | 576 | 100.7 / 86.3 / 82.2 | 114.8 / 112.9 / 104.1 | 467.4 / 468.9 / 446.8 | 448.5 |
| 384 | 64 | 83.3 / 51.3 / 48.2 | 105.4 / 87.4 / 82.1 | 373.2 / 307.1 / 289.6 | 290.1 |
| 384 | 196 | 187.5 / 97.3 / 94.5 | 196.2 / 146.9 / 142.9 | 846.2 / 590.9 / 580.1 | 580.8 |
| 384 | 576 | 435.2 / 276.5 / 265.4 | 352.4 / 232.7 / 219.7 | 1,550.9 / 980.2 / 965.7 | 984.1 |
| 768 | 64 | 182.9 / 98.0 / 94.4 | 204.0 / 119.2 / 112.9 | 992.2 / 722.9 / 710.8 | 711.7 |
| 768 | 196 | 533.8 / 214.6 / 212.2 | 552.4 / 310.7 / 306.5 | 2,449.1 / 1,410.3 / 1,422.8 | 1,450.6 |
| 768 | 576 | 1,104.4 / 609.9 / 588.8 | 939.6 / 501.3 / 487.6 | 4,064.3 / 2,392.1 / 2,350.2 | 2,368.1 |

The repeat reached 1.045× for inference and 1.026× for training over
the original mixed build. Training at 196 patches and width 768 was
0.9% slower. Against FP32 the ratios were 1.524× and 1.364×, at the
cost of changing precision.

Both runs gave identical check files. Every one of the 251,982,866
values per comparison was bitwise equal for eager versus replay in
each precision and between the two BF16 implementations. Across
precisions, 14,049,402 values exceeded the FP32 band, with maximum
absolute change 0.009868 and maximum loss change 0.000166 rounded up.

All 30,132,480 input-matched PyTorch stage comparisons passed, with
maximum error below `5.61e-6`. The independent forward passes again
changed some BF16 inputs at the first layer normalization (2, 15 and
103 values at the three sizes). The final encoder outputs had 1,032,
36,795 and 326,324 values outside the FP32 band. The largest absolute
difference was below 0.00243.

### After changing the attention schedule

[Windows](results/blackwell-jepa-tiled.csv.gz) · [Precision checks](results/blackwell-jepa-tiled.checks.csv) ·
[Stage audit](results/blackwell-jepa-tiled-audit.csv) · [Change between builds](results/blackwell-jepa-tiled-change.csv)

For this run, build both precisions at `757a7a9`. Use the default
`jepa_precision.py` sweep with GPU 0 and CPUs 16 and 36. Each cell
contains **FP32 / mixed** median µs, followed by mixed training p95.
These are new paired measurements, separate from the earlier GPU 1
product and precision sweeps.

| Width | Patches | Encoder | Predict | Train | Train p95 |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 30.96 / 27.36 | 57.79 / 47.22 | 195.13 / 164.00 | 164.13 |
| 128 | 196 | 49.39 / 41.93 | 76.07 / 76.05 | 289.14 / 276.83 | 276.92 |
| 128 | 576 | 94.40 / 76.04 | 106.49 / 96.47 | 432.34 / 414.98 | 416.94 |
| 384 | 64 | 83.41 / 48.06 | 105.27 / 82.15 | 373.26 / 287.17 | 287.32 |
| 384 | 196 | 175.98 / 82.54 | 195.13 / 142.37 | 832.52 / 576.96 | 579.87 |
| 384 | 576 | 416.33 / 245.16 | 340.62 / 209.56 | 1,516.93 / 937.81 | 957.08 |
| 768 | 64 | 182.19 / 94.06 | 203.98 / 112.94 | 987.24 / 707.94 | 708.68 |
| 768 | 196 | 518.87 / 193.48 | 544.28 / 304.84 | 2,432.47 / 1,410.96 | 1,437.82 |
| 768 | 576 | 1,042.93 / 508.30 | 917.18 / 446.27 | 3,957.55 / 2,171.02 | 2,185.95 |

The geometric mean speedups for mixed operands were **1.372×** in
training and **1.555×** in inference. Both precisions gave bitwise
eager versus replay agreement across 251,982,866 values. Across
precisions, 14,048,453 values crossed the FP32 band. The largest
absolute change was below 0.009868 and the largest loss change
was below 0.000166.

The FP32 attention kernel can now visit keys in panels of a different
size. That changes reduction order and can change which BF16 numbers
the next projection receives. Comparing mixed replay snapshots against
the [earlier product build](blackwell.md) with
`jepa_precision.difference(new, old)` gave 2,500,584 crossings of
the same band, maximum absolute change below 0.005173. This comparison
uses the four selected-query files written by each build for each
shape. The FP32 rows in the change file compare the timed attention
build to the committed schedule as described in the
[FP32 results](jepa.md#rtx-pro-4500-blackwell).

The new stage audit again passed all 30,132,480 values with matched
inputs, maximum error below `5.61e-6`. With each framework using
its own preceding outputs, 1,032, 36,932 and 328,242 final encoder
values exceeded the FP32 bound, with maximum change below 0.00243.

### After vectorizing incomplete panels

[Raw windows](results/blackwell-jepa-packing.csv.gz) · [Checks](results/blackwell-jepa-packing.checks.csv)

The [BF16 panel changes](blackwell.md#rectangular-bf16-projections)
preserved every bit of the 251,982,866 values produced by the earlier
mixed build. Both precisions also matched their own eager snapshots
bitwise. The two precisions differed beyond the FP32 band in 14,048,436
values. The maximum absolute difference was below 0.009868 and the
maximum loss change was below 0.000166.

The largest gains came at 196 patches. The table shows medians in µs
for FP32, the earlier mixed build and the new mixed build, in order.

| Width | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 49.39 / 42.57 / 39.07 | 76.07 / 76.08 / 68.45 | 290.33 / 277.07 / 258.37 |
| 384 | 135.31 / 83.88 / 80.02 | 191.22 / 143.55 / 136.61 | 786.98 / 582.13 / 563.92 |
| 768 | 361.73 / 198.84 / 189.43 | 464.81 / 307.80 / 301.88 | 2,214.26 / 1,431.49 / 1,409.62 |

Across all nine shapes the updated mixed build reached 1.015× for
training and 1.022× for inference over its mixed predecessor. It won
9/9 and 14/18 medians. The lowest inference ratio was 0.991×. Against
the FP32 build the geometric means were 1.366× and 1.516× respectively.

Use the harness at `aa36eac` with the library at `94ee0ef` for the
FP32 and earlier BF16 builds, then `a4144ef` for the new BF16 build.
Use the default widths, sides and trial counts.

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python benchmarks/jepa_precision.py build/packing.csv.gz \
    --fp32 build/jfinal --before-bf16 build/jfbf --bf16 build/jprec --scratch /dev/shm
```

### Matched BF16 projections in PyTorch

[Raw windows](results/blackwell-jepa-mixed-torch.csv.gz) · [Per-file checks](results/blackwell-jepa-mixed-torch.checks.csv)

For each projection, both implementations round the two operands of
the forward product and each of its two adjoints to BF16. The result
and accumulation are FP32. Attention, normalization, residuals, AdamW
and the momentum update stay FP32. The [reference](jepa_reference.py)
reuses the rounded inputs for backward. PyTorch 2.8 uses
`torch.mm(..., out_dtype=torch.float32)` with reduced-precision reduction
disabled. The compiler sees an opaque operator for this product and a
shape rule. The rest of the step remains available for fusion.

These are **timing comparisons**. At batch four, across 64, 196 and
576 patches, 6,529,651 of 251,982,866 selected-query values from Mojo
eager crossed the FP32 bound against PyTorch eager. The largest absolute
change was below 0.005815. PyTorch's compiled graph crossed the same
bound on 5,657,631 values against its own eager run. Mojo replay was
bitwise identical to Mojo eager on all 503,965,732 values across both
query strategies. The [stage audit](#locating-bf16-discrepancies-across-implementations)
isolates errors when the operands are held fixed.

The table gives the fastest measured PyTorch median divided by the
Mojo replay median, pooled by geometric mean. Each case takes the
fastest of eager, CUDA graph and compiled CUDA graph with either
query strategy. A p95 pass requires at most 90% of the p95 of that
same reference. Inference counts the encoder and predictor separately.

| Width | Training | Wins | p95 passes | Inference | Wins | p95 passes |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.666× | 3/3 | 3/3 | 1.161× | 5/6 | 5/6 |
| 384 | 1.455× | 3/3 | 3/3 | 1.052× | 4/6 | 3/6 |
| 768 | 1.182× | 2/3 | 2/3 | 0.963× | 3/6 | 2/6 |

At 768 channels and 196 patches, PyTorch won all three. Mojo and
PyTorch took 192.86 and 141.17 µs for the encoder, 302.79 and
205.34 µs for prediction and 1,419.58 and 1,362.10 µs for training.

Use the mixed binary at `939a527` and the Python harness at `6dc2dea`
on GPU 0 with CPUs 16 and 36. Each shape has three trials of seven
windows with 16 calls per window. The archive joins the three runs
below with one header. The timed compiler adapter invoked the registered
custom operator directly. The committed adapter uses its dispatcher
handle to support the original five-workload script too. At 196 patches
all three widths agreed across adapters within the FP32 tolerance,
including loss-only compiled steps. The largest difference was below
`5.68e-7`, also observed between repeats of the same adapter.

```bash
export CUDA_VISIBLE_DEVICES=0
for width in 128 384 768; do
    taskset -c 16,36 python benchmarks/run_jepa.py "build/bf-$width.csv.gz" \
        --bf16 --scratch /dev/shm --sides 8 14 24 --width "$width" --batch 4 --reps 16
done
python3 benchmarks/run_jepa.py benchmarks/results/blackwell-jepa-mixed-torch.csv.gz --score
```

### Short attention with matched projection precision

[Raw windows](results/blackwell-jepa-short-mixed.csv.gz) · [Per-file checks](results/blackwell-jepa-short-mixed.checks.csv)

This repeat on GPU 1 and CPUs 17 and 37 used the same batch, grids,
repetitions and PyTorch settings. The paired Mojo runs compare
`67d5eed` with `7de4aa6`, which includes both the [packing changes](blackwell.md#rectangular-bf16-projections)
and [short attention](blackwell.md#short-image-attention). Use the
Python runner at `6dc2dea` with the two binaries as `--before` and
`--binary` in the command above.

The ratios below divide the control or fastest measured PyTorch median
by the new replay median. Wins count cases faster than PyTorch.

| Width | Train vs control | Train vs PyTorch | Wins | Infer vs control | Infer vs PyTorch | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.049× | 1.739× | 3/3 | 1.040× | 1.201× | 6/6 |
| 384 | 1.111× | 1.605× | 3/3 | 1.090× | 1.145× | 5/6 |
| 768 | 1.107× | 1.300× | 3/3 | 1.106× | 1.060× | 3/6 |
| All | 1.088× | 1.537× | 9/9 | 1.078× | 1.134× | 14/18 |

At 768 channels and 196 patches, training fell from 1,440.32 to
1,096.68 µs, ahead of PyTorch at 1,361.33 µs. PyTorch retained the
lead on the encoder (143.11 versus 188.54 µs) and prediction (206.78
versus 235.68 µs). The p95 goal held in 9/9 training and 13/18
inference comparisons.

All 1,007,931,464 comparisons of Mojo replay with the corresponding
eager snapshots were bitwise exact across builds and query strategies.
Against eager PyTorch, 6,563,013 of 251,982,866 selected-query values
from the updated eager model exceeded the FP32 bound. The maximum
absolute difference was below 0.005650. The measurements compare
execution time under matching precision rules. The two implementations
do not produce identical training trajectories.

### Nine-shape encoder audit

[Stage differences](results/blackwell-jepa-audit-all.csv) · [Audit runner](jepa_audit.py)

After lowering the short-attention threshold we ran all nine combinations
of 64, 196 and 576 patches with 128, 384 and 768 channels on GPU 1.
Add `--all` to the [audit command](#locating-bf16-discrepancies-across-implementations).
The table counts violations of the FP32 tolerance over the 14 stages,
including intermediate tensors. The isolated column uses identical
inputs at each operation. In the propagated column each framework feeds
its own results into the next stage.

| Width | Values | Isolated | Propagated | Max isolated error | Max propagated error |
|---:|---:|---:|---:|---:|---:|
| 128 | 6,259,968 | 0 | 27,755 | 5.49e-6 | 0.002637 |
| 384 | 18,458,880 | 0 | 591,651 | 5.61e-6 | 0.002785 |
| 768 | 36,757,248 | 0 | 2,252,402 | 5.61e-6 | 0.002417 |

Across all 61,476,096 values, every isolated stage passed. First-layer
normalization differed by at most `9.54e-7`, enough to change 203 of
4,280,320 BF16 codes before the query, key and value products.
The query projection then had 11,225 values outside the FP32 tolerance.
By the final encoder output this count reached 585,409. The test
isolates inference operations. It does not cover the optimizer or
bound error over a long training run.

### FP32 and BF16 at the lower attention cutoff

[Raw windows](results/blackwell-jepa-cutoff-mixed.csv.gz) · [Precision differences](results/blackwell-jepa-cutoff-mixed.checks.csv)

The [precision runner](jepa_precision.py) paired two builds at `6e0508f`
on GPU 1 and CPUs 17 and 37. The mixed build uses `-D BF16=1`. The
table gives **FP32 / mixed** median µs for 196 patches, with the same
four-image batch, selected queries and 16 calls per window.

| Width | Encoder | Predict | Train |
|---:|---:|---:|---:|
| 128 | 49.34 / 39.12 | 72.13 / 65.65 | 266.52 / 237.13 |
| 384 | 135.24 / 80.03 | 156.65 / 102.71 | 654.05 / 437.65 |
| 768 | 361.56 / 189.25 | 398.11 / 236.15 | 1,875.48 / 1,077.75 |

Across all nine shapes, BF16 projections improved every training and
inference median over FP32. Geometric mean ratios were 1.395× for
training and 1.543× for inference. Both builds matched their own
eager executions bit for bit. Across precisions 14,048,594 of
251,982,866 values exceeded the FP32 bound, with maximum absolute
error below 0.009868. The largest change in either scalar training
loss was below 0.000166.

[Matched PyTorch repeat](results/blackwell-jepa-cutoff-mixed-torch.csv.gz) · [Checks](results/blackwell-jepa-cutoff-mixed-torch.checks.csv)

We also repeated the [matched projection comparison](#short-attention-with-matched-projection-precision)
with `6e0508f` for the two affected width-128 shapes. At 64 patches
the updated training step took 163.75 µs versus 337.83 µs for PyTorch.
At 196 patches the times were 235.69 and 422.50 µs. All four inference
and both training medians and p95s met their timing targets. Of
3,997,700 selected-query values, 98,203 crossed the FP32 bound against
eager PyTorch. The two Mojo builds reproduced their own eager snapshots
bitwise across 15,990,800 values.

# Complete training and inference steps on GPULab

This comparison uses the [same five workloads](steps.md) as the historical
scorecard. The starting revision here is `8952468`. The [JEPA runs](jepa.md)
have their own baseline because that revision had no visual prediction
harness. All runs used Mojo 1.3.0, MAX 26.8.0 and PyTorch 2.8.0
with CUDA 12.6 or, on Blackwell, CUDA 12.8.
FP32 comparisons also include tinygrad at `62d89639`.

Every training iteration clears gradients, runs the model and loss,
backpropagates and applies AdamW. Inference has no gradient tracking.
Inputs and weights are already resident. Each trial warms up with four
calls, then records seven synchronized windows. The second trial reverses
the order of the programs and the third starts halfway through the list.
The tables pool all 21 averages per case. The nearest-rank p95 describes
windows, with no estimate of the tail for individual requests.

Each group of three numbers lists **median µs** in this order.

1. The original package.
2. The updated package in the same execution mode.
3. The fastest measured reference for that case and batch.

The last column reports the updated training p95 in µs. Speedups are
geometric means of per-case median ratios. The inference p95 target
requires at most 90% of the p95 of the reference with the fastest median.

## Where the five workloads stand

These are geometric means against the fastest measured reference for
each case. A value above 1 means MicroMojo was faster. The GPU rows
use replay and the CPU row uses eager execution. The per-device sections
give the revisions, baselines, precision checks and raw windows.

| Device | Precision | Training | Inference | Inference p95 goal |
|---|---|---:|---:|---:|
| [H200 NVL](#h200-nvl) | FP32 | 1.067× | 1.169× | 4/10 |
| H200 NVL | Mixed | 0.961× | 1.082× | 4/10 |
| [A100 PCIe](#a100-pcie) | Mixed | 0.969× | 1.264× | 6/10 |
| [RTX PRO 4500](#after-tuning-the-rectangular-products-and-adamw) | FP32 | 1.107× | 1.099× | 4/10 |
| RTX PRO 4500 | Mixed | 1.115× | 1.342× | 9/10 |
| [Xeon Platinum 8168](#xeon-platinum-8168) | FP32 | 1.356× | 1.151× | 6/10 |

No device met all the [engineering targets](../docs/astra.md). The
five-workload training mean never reached 3× the starting version.
The CPU cleared the 1.25× training target against references, and mixed
inference cleared 1.20× on A100 and Blackwell. Every run missed at least
one p95 target. The library grew from 4,063 physical Mojo lines at
`8952468` to 5,530 at `9655763`, 5,576 at `6e0508f` and 5,620 at
`8ed611e`, above the 4,000-line goal. This count includes all 13
library files and excludes
tests, examples and benchmarks. See the [later Blackwell repeat](blackwell.md#repeat-checks-after-the-image-optimizations)
for the effect of image optimizations on the five workloads.

## H200 NVL

[Windows](results/h200-steps.csv.gz) · [Snapshot checks](results/h200-steps.checks.csv) ·
[Products, attention and fusion](h200.md)

GPULab cluster 11, driver 580.196.11, CPUs 33 and 81 of an EPYC 9275F.
Each window has 64 calls. The FP32 package is `33d8bb0`, mixed is
`e5ffd27`. Both Mojo columns use graph replay with the optimizer outside
capture. PyTorch uses eager, CUDA graph, Inductor and Inductor with
CUDA graph, including the optimizer inside captured training. The
tinygrad timings use TinyJit with its two AdamW settings. TF32 and
reduced-precision BF16 reductions are disabled.

| Precision, model and batch | Infer one | Infer batch | Train batch | Train p95 |
|---|---:|---:|---:|---:|
| FP32 residual 1,024 | 7.0 / 7.0 / 11.2 | 73.4 / 67.2 / 65.7 | 160.4 / 141.5 / 142.6 | 142.2 |
| FP32 MLP 1,024 | 9.7 / 7.5 / 8.0 | 37.1 / 32.0 / 31.7 | 117.5 / 98.8 / 95.0 | 99.0 |
| FP32 ragged MLP 127 | 12.5 / 8.3 / 9.7 | 23.2 / 19.9 / 21.0 | 66.4 / 61.0 / 57.2 | 61.2 |
| FP32 CNN 16 | 14.2 / 12.5 / 12.8 | 15.6 / 15.1 / 14.8 | 50.5 / 49.0 / 48.8 | 49.0 |
| FP32 decoder 4 | 35.8 / 34.2 / 55.3 | 40.5 / 37.9 / 54.5 | 116.8 / 108.9 / 166.6 | 108.9 |
| Mixed residual 1,024 | 11.5 / 11.6 / 9.8 | 21.8 / 19.5 / 14.6 | 60.0 / 55.8 / 32.4 | 55.9 |
| Mixed MLP 1,024 | 12.0 / 12.2 / 12.8 | 18.3 / 16.8 / 16.3 | 66.3 / 63.0 / 56.4 | 63.2 |
| Mixed ragged MLP 127 | 12.5 / 12.8 / 13.6 | 14.9 / 15.2 / 22.3 | 49.9 / 50.7 / 66.4 | 50.7 |
| Mixed CNN 16 | 15.9 / 14.5 / 14.4 | 17.5 / 17.3 / 19.6 | 53.5 / 54.0 / 52.6 | 54.1 |
| Mixed decoder 4 | 28.9 / 28.7 / 41.8 | 32.6 / 32.4 / 42.7 | 96.1 / 93.8 / 115.8 | 93.9 |

| Execution | Train vs original | Train vs ref | Wins | Infer vs original | Infer vs ref | Wins | Infer p95 goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 replay | 1.101× | 1.067× | 2/5 | 1.142× | 1.169× | 7/10 | 4/10 |
| FP32 eager | 1.092× | 0.878× | 1/5 | 1.134× | 0.983× | 4/10 | 2/10 |
| Mixed replay | 1.024× | 0.961× | 2/5 | 1.025× | 1.082× | 6/10 | 4/10 |
| Mixed eager | — | 0.746× | 0/5 | — | 0.858× | 2/10 | 1/10 |

The decoder leads by the most in FP32, at 1.53× for training. The
mixed residual block is the largest deficit. Conversions, transposes
and multiple launches still matter at side 1,024. The smallest training
speedup over the starting version was 1.030× in FP32 replay and 0.984×
in mixed replay. The maximum relative median absolute deviations across
replay cases were 0.28% and 0.17% respectively. Both modes missed the
overall training, inference and p95 targets.

The warmup includes capture and any compilation inside the process.
For the FP32 decoder training step the four calls together took a median
0.94 ms eager, 1.11 ms replay, 10.63 ms PyTorch eager with fused AdamW
and 340.48 ms compiled PyTorch graph with fused AdamW. Compiler caches
persisted across processes. These numbers exclude process startup and
ahead-of-time builds.

### Numerical checks

[Verification](verify.py) covers every prediction at both inference
batches, then the predictions, loss, gradients, both moments and weights
after **each** of two updates. One comparison spans 18,053,586 FP32
values. All FP32 comparisons passed against PyTorch eager with default
AdamW. Both precisions matched eager Mojo bit for bit on replay. The
tinygrad snapshots use eager execution. A compiled function returning
predictions for inspection can fuse differently from one returning
only a loss.

The mixed comparison rounds both linear operands to BF16 in forward
and backward. Accumulation, outputs, optimizer state and convolution
stay FP32. We retain all raw counts outside the FP32 band in the checks
file. The [rounding diagnostic](rounding.py) rounds each run's own
weights and upstream gradients to nearest even and reconstructs the
residual block using FP64 dot products.

* Against PyTorch eager with fused AdamW, both the original and updated
  Mojo runs have 149 residual predictions outside that band on update
  two. The maximum difference is `1.212e-4` rounded up. Seven weights
  round differently after the first update. Each run matches its own
  FP64 prediction within `1.27e-6`. All remaining entries, including the
  updated parameters and moments, pass the FP32 comparison.
* Three PyTorch variants report 1,059 differences in that same block.
  These are Inductor with default AdamW and captured Inductor with
  default or foreach AdamW. There are 1,058 predictions and one
  second-step weight. The strict `--audit` rejects that weight. A
  separate reconstruction found 272 different rounded weights after
  step one and 1,976 different rounded gradient seeds at step two.
  At the flagged weight the gradient changed from `-1.64e-8` to
  `2.02e-9`. Each weight matched its own FP64 AdamW computation within
  `3.53e-9`. The seven flagged MLP logits in these variants matched
  their independent reconstructions within `7.34e-8`.

The main table keeps the faster compiled comparisons, including the
32.4 µs residual result, so the rounding exception cannot inflate the
reported Mojo speedup. Restricting that one training case to references
passing the strict audit would change its fastest median to 74.4 µs
and the mixed replay training ratio to 1.135×.

### Reproduce the GPU run

Follow the [environment and verification instructions](reproduce.md).
Use the same harness at both revisions, with no `BASELINE` define. For
the earlier engine only the package import root changes. Set `TINYGRAD`
to a directory containing the pinned `tinygrad` package and make the
CUDA runtime, NVRTC, disassembly tools and compiler available to it.

```bash
mkdir -p build/original
git archive 8952468 micromojo | tar -xf - -C build/original
for f in steps replay
do
    for v in before current
    do
        pkg=.
        suffix=
        if [ "$v" = before ]; then pkg=build/original; suffix=-before; fi
        pixi run --locked mojo build -O3 -I "$pkg" benchmarks/"$f".mojo -o build/"$f$suffix"
        pixi run --locked mojo build -O3 -I "$pkg" -D BF16=1 benchmarks/"$f".mojo -o build/"$f$suffix"-bf16
    done
done
export DEV='CUDA;CPU:CLANG' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=2
taskset -c 33,81 python benchmarks/run_steps.py cuda build/gpu-raw --reps 64 --trials 3 \
    --replay-before build/replay-before
taskset -c 33,81 python benchmarks/run_steps.py cuda build/gpu-raw --reps 64 --trials 3 \
    --bf16 --replay-before build/replay-before-bf16
python3 benchmarks/score.py build/gpu.csv.gz --collect build/gpu-raw --summary build/gpu.csv
python3 benchmarks/score.py benchmarks/results/h200-steps.csv.gz --detail
```

## A100 PCIe

[Mixed windows](results/a100-steps.csv.gz) · [Snapshot checks](results/a100-steps.checks.csv) ·
[Hardware and matrix products](a100.md)

The starting revision for this comparison is `241d4bc`. The original
`8952468` exceeds the static shared memory limit on this target. Each
cell gives **median µs** for that earlier replay, replay with the
narrow BF16 kernel in `11ee82b`, then the fastest PyTorch variant.
All windows contain 64 calls. The GPU and single-core affinity stayed
fixed for the three trials.

| Model and batch | Infer one | Infer batch | Train batch | Train p95 |
|---|---:|---:|---:|---:|
| Residual 1,024 | 13.69 / 8.74 / 11.35 | 31.61 / 31.62 / 28.63 | 89.86 / 89.60 / 64.68 | 89.78 |
| MLP 1,024 | 14.22 / 9.49 / 15.75 | 23.86 / 23.82 / 24.25 | 87.92 / 88.87 / 83.44 | 89.18 |
| Ragged MLP 127 | 14.68 / 9.66 / 17.10 | 18.10 / 18.10 / 28.92 | 64.25 / 64.52 / 86.97 | 64.82 |
| CNN 16 | 18.27 / 15.74 / 16.67 | 21.63 / 21.91 / 19.67 | 68.31 / 69.12 / 55.97 | 69.15 |
| Decoder 4 | 35.92 / 36.04 / 56.95 | 45.07 / 44.31 / 54.48 | 132.52 / 131.65 / 152.30 | 131.68 |

Rounding during the row reduction saves a packing launch at batch one.
Inference throughput rose **1.153×** over the previous replay. Relative
to the fastest PyTorch medians, replay reached **1.264×** for inference
(8/10 wins, 6/10 p95 targets) and **0.969×** for training (2/5 wins).
Training changed little from the previous replay at 0.997×. The largest
relative median absolute deviation across replay cases was 0.29% rounded
up. Eager execution reached 0.969× and 0.751× of the inference and
training references respectively.

All 18,053,586 replay values matched eager bit for bit. Against PyTorch
with fused AdamW the same 149 second-step residual predictions as on
H200 fell outside the FP32 band. Seven weights rounded differently
after step one. Each run's outputs agreed with its own independently
rounded FP64 reconstruction to `1.55e-6`. Gradients, parameters and
moments passed the ordinary FP32 check.

The three compiled PyTorch variants flagged on H200 also had one weight
outside the band on A100. Independent reconstruction found 271 different
rounded weights after step one and 1,973 different rounded seeds at
step two. The strict audit still rejects that weight. Keeping the
faster 64.68 µs result is conservative. Replacing just that case with
the fastest passing residual training result (119.23 µs) gives a
training ratio of 1.095×.

Use the [GPU commands](#reproduce-the-gpu-run) with `241d4bc` as the
archive, affinity `43,91` on this worker and only the `--bf16` run.
To recompute the scores, run
`python3 benchmarks/score.py benchmarks/results/a100-steps.csv.gz --detail`.

### A100 FP32 after tuning image workloads

[Raw windows](results/a100-classic-repeat.csv.gz) · [Bitwise checks](results/a100-classic-repeat.checks.csv)

This repeat checks whether the [image changes](a100.md#partial-rows-in-fp32)
hurt the other five workloads. It compares Mojo replay at `9fe4d68`
and `cc1b414` with FP32 products. The control ran first in trials
one and three and second in trial two. Each trial measured seven
windows of 64 calls. Times are **control / updated medians in µs**.

| Model and batch | Infer one | Infer batch | Train batch | Updated train p95 |
|---|---:|---:|---:|---:|
| Residual 1,024 | 8.29 / 8.30 | 151.22 / 151.69 | 321.67 / 321.67 | 322.40 |
| MLP 1,024 | 9.49 / 9.50 | 59.25 / 59.28 | 186.38 / 186.51 | 186.57 |
| Ragged MLP 127 | 9.38 / 9.38 | 27.36 / 26.98 | 85.55 / 84.10 | 84.13 |
| CNN 16 | 15.69 / 15.75 | 19.00 / 18.89 | 60.69 / 60.02 | 60.06 |
| Decoder 4 | 43.51 / 43.48 | 56.45 / 56.53 | 162.10 / 161.69 | 161.96 |

Across all five workloads training improved by 1.006× and inference
by 1.001× by geometric mean. The largest slowdown was 0.4%, in
single-image CNN inference. The two builds agreed bit for bit over
18,053,586 values, including two updates. We did not retime the
other frameworks in this repeat.

Compile [replay.mojo](replay.mojo) with `-O3` and `-I` pointing at
each package. Use `taskset -c 43,91 build/replay 64` for timing and
`taskset -c 43,91 build/replay 2 all DIR` with separate empty
directories for the [exact comparison](verify.py). Rescore with
`python -S benchmarks/score.py benchmarks/results/a100-classic-repeat.csv.gz`.

## RTX PRO 4500 Blackwell

The [repeat after tuning](#after-tuning-the-rectangular-products-and-adamw)
keeps the original and the updated measurements separate.

### Initial comparison

[Windows](results/blackwell-steps.csv.gz) · [Snapshot checks](results/blackwell-steps.checks.csv) ·
[Hardware and matrix products](blackwell.md)

GPULab cluster 104, driver 615.71.09, GPU 1, Xeon w5-3535X, logical
CPUs 17 and 37. Use the H200 commands above with that affinity and
`CUDA_VISIBLE_DEVICES=1`. The two Mojo columns use replay. The
control is `8952468`. The updated build used `968dab6` plus the
SM120 attention schedule of `757a7a9`. We used the same reference
modes, warmup and 64 calls per window as on H200. Tinygrad used
its CUDA backend and Clang 15.0.7 for the host.

| Precision, model and batch | Infer one | Infer batch | Train batch | Train p95 |
|---|---:|---:|---:|---:|
| FP32 residual 1,024 | 6.2 / 6.2 / 6.5 | 92.2 / 87.9 / 92.1 | 187.3 / 185.7 / 184.3 | 196.4 |
| FP32 MLP 1,024 | 6.9 / 6.2 / 6.2 | 41.3 / 41.0 / 34.8 | 114.8 / 112.2 / 97.6 | 112.9 |
| FP32 ragged MLP 127 | 8.3 / 6.2 / 7.3 | 16.4 / 18.5 / 16.5 | 47.2 / 51.0 / 49.3 | 51.2 |
| FP32 CNN 16 | 10.3 / 10.3 / 8.3 | 10.3 / 10.3 / 10.3 | 30.8 / 32.8 / 35.9 | 32.8 |
| FP32 decoder 4 | 24.6 / 24.6 / 39.0 | 31.6 / 29.4 / 45.1 | 91.9 / 86.9 / 116.9 | 87.2 |
| Mixed residual 1,024 | 8.3 / 6.2 / 10.4 | 32.0 / 24.6 / 24.8 | 78.3 / 65.2 / 55.4 | 65.5 |
| Mixed MLP 1,024 | 8.3 / 6.2 / 9.9 | 18.5 / 16.4 / 24.6 | 55.4 / 51.3 / 74.0 | 52.6 |
| Mixed ragged MLP 127 | 8.3 / 6.2 / 14.4 | 10.3 / 10.3 / 16.4 | 33.5 / 33.1 / 45.9 | 33.8 |
| Mixed CNN 16 | 10.3 / 9.9 / 10.3 | 12.3 / 12.3 / 10.3 | 34.9 / 36.2 / 33.8 | 36.8 |
| Mixed decoder 4 | 20.5 / 20.5 / 28.8 | 28.7 / 28.7 / 29.0 | 81.7 / 80.1 / 82.0 | 80.4 |

| Execution | Train vs original | Train vs ref | Wins | Infer vs original | Infer vs ref | Wins | Infer p95 goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 replay | 0.989× | 1.042× | 2/5 | 1.041× | 1.069× | 7/10 | 4/10 |
| FP32 eager | 0.984× | 0.940× | 2/5 | 1.026× | 1.007× | 5/10 | 3/10 |
| Mixed replay | 1.052× | 1.102× | 3/5 | 1.137× | 1.340× | 9/10 | 6/10 |
| Mixed eager | — | 0.943× | 2/5 | — | 1.247× | 7/10 | 5/10 |

The FP32 ragged MLP and CNN training regressions exceeded 5%.
Replay relative median absolute deviations were below 0.84% in
FP32 and 1.64% in mixed precision. Warming the FP32 decoder training
step took a median 1.19 ms in eager Mojo, 1.24 ms on replay, 19.88 ms
in eager PyTorch with fused AdamW and 342.79 ms with Inductor,
graph capture and fused AdamW.

All 288,857,376 FP32 comparisons passed with maximum absolute error
below `1.50e-6`. Both precisions matched their eager Mojo snapshots
bit for bit. Against fused PyTorch the mixed residual had the same
149 second-step predictions outside the FP32 band as on H200. Seven
weights and then 198 gradient seeds rounded differently. The FP64
reconstruction using each run's own inputs matched predictions within
`1.27e-6` and weights within `1.89e-9`. After the first update, taking
the FP64 AdamW result through FP32 to BF16 matched all 1,048,576
rounded Mojo weights and differed at seven PyTorch weights.

The same three compiled PyTorch variants as on H200 failed the strict
check at one residual weight. We kept them in the reference scores.
Removing them from that case alone would move the mixed training
reference from 55.4 to 153.5 µs and the replay ratio from 1.102× to
1.351×. The complete file retains all 234,696,618 mixed comparisons,
including the other PyTorch differences.

### After tuning the rectangular products and AdamW

[Repeated windows](results/blackwell-steps-repeat.csv.gz) · [Snapshot checks](results/blackwell-steps-repeat.checks.csv) ·
[Isolating the changes](blackwell.md#rectangular-products-and-short-optimizer-lists)

We repeated the entire timing sweep on GPU 0 with logical CPUs 16 and
36 at `9655763`, using the same baseline, harness and reference settings
as above. Compare versions **within** this table. It has its own timings
for all 16 FP32 and 13 mixed programs.

| Precision, model and batch | Infer one | Infer batch | Train batch | Train p95 |
|---|---:|---:|---:|---:|
| FP32 residual 1,024 | 6.2 / 6.2 / 6.9 | 92.2 / 86.7 / 91.2 | 186.8 / 183.3 / 183.1 | 191.3 |
| FP32 MLP 1,024 | 6.8 / 6.2 / 6.2 | 41.0 / 35.2 / 34.7 | 113.0 / 105.4 / 96.7 | 106.0 |
| FP32 ragged MLP 127 | 8.3 / 6.2 / 7.2 | 16.5 / 16.4 / 16.5 | 47.2 / 43.1 / 49.3 | 43.3 |
| FP32 CNN 16 | 10.3 / 10.3 / 8.3 | 10.3 / 10.3 / 10.3 | 30.8 / 30.8 / 36.1 | 30.9 |
| FP32 decoder 4 | 24.6 / 24.6 / 39.0 | 31.2 / 30.5 / 45.1 | 90.7 / 86.4 / 116.9 | 86.9 |
| Mixed residual 1,024 | 8.3 / 6.2 / 10.4 | 31.7 / 24.6 / 25.0 | 77.7 / 64.8 / 55.4 | 65.3 |
| Mixed MLP 1,024 | 8.2 / 6.2 / 9.5 | 18.5 / 16.4 / 24.7 | 55.4 / 51.3 / 74.0 | 53.3 |
| Mixed ragged MLP 127 | 8.3 / 6.2 / 14.4 | 10.3 / 10.3 / 16.4 | 33.6 / 33.1 / 45.8 | 33.3 |
| Mixed CNN 16 | 10.3 / 10.3 / 10.3 | 12.3 / 12.3 / 10.3 | 34.9 / 34.3 / 33.8 | 34.5 |
| Mixed decoder 4 | 20.5 / 19.0 / 28.8 | 28.7 / 28.7 / 29.1 | 80.3 / 80.1 / 82.0 | 81.6 |

| Execution | Train vs original | Train vs ref | Wins | Infer vs original | Infer vs ref | Wins | Infer p95 goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 replay | 1.047× | 1.107× | 3/5 | 1.063× | 1.099× | 8/10 | 4/10 |
| FP32 eager | 1.029× | 0.975× | 3/5 | 1.065× | 1.032× | 6/10 | 4/10 |
| Mixed replay | 1.061× | 1.115× | 3/5 | 1.141× | 1.342× | 9/10 | 6/10 |
| Mixed eager | — | 0.915× | 2/5 | — | 1.224× | 6/10 | 5/10 |

The worst replay throughput relative to the original was 0.9996×
in FP32 and 1.0001× in mixed precision. The FP32 CNN training median
was within 0.04% of the original. The largest relative median absolute
deviations were below 0.78% for FP32 and 0.54% for mixed replay. The
FP32 residual training difference from the compiled PyTorch graph was
within this variation. The throughput-batch MLP still trailed PyTorch
by 8.7 µs per FP32 training step. Mixed replay missed the reference on
residual and CNN training. The p95 goal remains open in both precisions.

We regenerated the two new Mojo programs' snapshots in each precision
and reused the initial checks and saved values for the unchanged
controls. All FP32 comparisons passed with maximum error below
`1.50e-6`. Replay matched eager execution bit for bit in both
precisions. Every mixed Mojo value also matched its initial counterpart,
including the same 149 second-step predictions that required the
independent rounding check.

## Xeon Platinum 8168

[Windows](results/xeon-steps.csv.gz) · [Snapshot checks](results/xeon-steps.checks.csv)

On GPULab cluster 103, the CPU run used three physical cores on one
socket. Each window contains four calls. The table compares FP32 eager
execution at `8952468` and `977183d` with affinity enabled and a 2,000 µs
busy wait. Those are benchmark settings and can increase idle CPU use.
The reference pool includes eager PyTorch with one and three threads,
Inductor with three, and tinygrad with Clang 14. Each uses both optimizer
settings in [the CPU profile](run_steps.py). PyTorch won every reference
comparison on this machine.

| Model and batch | Infer one | Infer batch | Train batch | Train p95 |
|---|---:|---:|---:|---:|
| Residual 1,024 | 96.7 / 130.0 / 122.9 | 5,812.9 / 5,760.8 / 6,203.4 | 12,974.4 / 12,838.2 / 13,641.3 | 13,242.8 |
| MLP 1,024 | 25.0 / 22.3 / 36.3 | 1,552.7 / 1,532.5 / 2,147.7 | 5,473.5 / 5,545.6 / 6,931.9 | 6,114.2 |
| Ragged 127 | 33.6 / 34.0 / 40.8 | 380.2 / 370.8 / 405.1 | 1,227.7 / 1,242.4 / 1,809.2 | 1,323.3 |
| CNN 16 | 64.6 / 64.2 / 72.3 | 317.9 / 324.4 / 266.7 | 716.3 / 712.0 / 1,271.3 | 756.9 |
| Decoder 4 | 339.8 / 283.7 / 380.4 | 607.6 / 612.3 / 663.6 | 2,124.3 / 2,134.2 / 2,834.8 | 2,245.4 |

Training was 1.356× as fast as the best references (5/5 medians) and
inference was 1.151× (8/10 medians, 6/10 p95 targets). Against the
starting revision the ratios were 0.997× and 1.001×. The single-example
decoder improved, while the single-example residual was slower.
With default runtime settings the ratios against the references were
1.339× and 0.986×. The largest relative median absolute deviation in
inference was 23.0% at default settings and 2.8% with affinity and busy
waiting for the updated package.

The residual slowdown varied across runs. In the first sweep the old
single-example median had a 13.7% relative median absolute deviation.
A [repeat](results/xeon-residual.csv) of `cpu 16 block` ran the original,
updated, updated and original binaries in that order three times. The
42-window medians were 94.6 and 99.3 µs. Individual trial medians
overlapped (85–111 and 78–110 µs).

All 12 configurations passed the snapshot comparison against three-thread
eager PyTorch with default AdamW. The 216,643,032 values include both
inference batches, two training predictions, losses, gradients, both
moments and updated weights. The largest absolute error was below
`2.39e-6`. The [JEPA CPU sweep](jepa.md#xeon-platinum-8168) uses the
same three cores.

To reproduce, use the CPU affinity of the allocation and the tinygrad
checkout described above. The runner also measures the default settings.

```bash
mkdir -p build/original
git archive 8952468 micromojo | tar -xf - -C build/original
pixi run --locked mojo build --target-accelerator=none -O3 -I build/original benchmarks/steps.mojo -o build/steps-before
pixi run --locked mojo build --target-accelerator=none -O3 -I . benchmarks/steps.mojo -o build/steps
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=2
taskset -c 35-37 python benchmarks/run_steps.py cpu build/cpu-raw --trials 3 --reps 4
python benchmarks/score.py build/cpu.csv.gz --collect build/cpu-raw --detail
```

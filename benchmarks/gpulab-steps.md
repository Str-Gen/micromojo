# Complete training and inference steps on GPULab

This comparison uses the [same five workloads](steps.md) as the historical
scorecard. The starting revision here is `8952468`. The [JEPA runs](jepa.md)
have their own baseline because that revision had no visual prediction
harness. All runs used Mojo 1.3.0, MAX 26.8.0 and PyTorch 2.8.0+cu126.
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

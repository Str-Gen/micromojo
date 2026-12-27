# RTX 4090 measurements

GPULab cluster 5 provided two 24 GiB RTX 4090s, driver 595.91.07 and a
Xeon Silver 4108. Both GPUs were on NUMA node 0, with PCIe Gen 3 ×8 links
under load. The available host cores were on node 1. The pair used
Flywheel's pinned staging with automatic transport. See the [build and
validation instructions](data_parallel.md#build-and-validate) for the
import roots and revisions.

The timings below used Mojo 1.3.0, MAX 26.8.0 and `-O3`. The driver
process ran on logical CPUs 11 and 27, siblings of one physical core,
with two OpenMP threads unless indicated. Other builds could run on the
other two assigned cores. The pair tests used both GPUs. Each table
reports the median and nearest-rank p95 over 21 synchronized windows,
seven per trial in three fresh processes.

## Gradient staging

[Raw windows and allocations](results/ada-gradient-windows.csv.gz) ·
[Benchmark](data_parallel.mojo) · [Reducer](../examples/gradient_pair.mojo)

For 128 gradients of 1,024 FP32 elements, packing reduced the exchange
count from 128 to one and the median from 6,158 to 508 µs. A single
16 MiB gradient already takes the direct path in either mode.

| Parameters × elements | Calls/window | Separate µs | Packed µs | Packed exchanges | Pinned MiB |
|---|---:|---:|---:|---:|---:|
| 16 × 1,024 | 64 | 812 / 990 | 103 / 141 | 1 | 0.125 |
| 128 × 1,024 | 16 | 6,158 / 7,681 | 508 / 727 | 1 | 1 |
| 1 × 4,194,304 | 30 | 4,222 / 4,460 | 4,421 / 4,695 | 1 | 12 |
| 16 × 262,144 | 30 | 6,680 / 7,225 | 4,422 / 5,145 | 1 | 12 |
| 128 × 32,768 | 12 | 12,612 / 14,140 | 4,535 / 5,124 | 1 | 12 |
| 4 × 4,194,304 | 8 | 17,702 / 19,881 | 17,678 / 19,426 | 4 | 12 |
| 17 × 1,048,577 | 6 | 19,656 / 22,087 | 18,476 / 20,186 | 5 | 12 |

Pinned MiB counts retained host memory for both directions in the packed
run at `63761bf` (`bpcap2`). The earlier `e6e978a` (`bp`) retained 32 MiB
in the last five cases. Limiting the staging window saves 20 MiB there.
Packed medians for those five cases ranged from 3.55% lower to 1.30% higher
than before. The speedup for small gradients comes from packing.

The benchmark reuses the same resident gradients. It alternates separate
and packed reductions, with four warmup calls each, then checks every
element of both replicas. To repeat a row, pass the parameter count,
elements per parameter and calls per window after `gradients`.

```sh
pixi run --locked build-data-parallel
taskset -c 11,27 build/data-parallel 1 auto gradients 128 1024 16 1
```

In the archive, trial and build precede the binary's output fields.
The second trial reverses the shape order. The first build alternates
by shape and trial. For `time` records the final three fields are mode
(0 separate, 1 packed), window and µs per reduction. The last five
`buffers` fields give the peer flag, exchanges and bytes transferred,
allocated on the devices and retained on the host.

## Image prediction across PCIe

[Raw pair comparisons](results/ada-jepa-pair.csv.gz) ·
[Model and verification](jepa_pair.mojo) · [Reader](run_pair.py)

The global batch stays the same when switching from one card to two.
Each step includes loss, backward, averaging, AdamW and the momentum
teacher update. The two-card timing includes the gradient exchange.
The benchmark times two target blocks and selected output queries.
It alternates one and two GPUs and rotates the build order. The earlier
`bj` uses `e6e978a`. The table shows `bjcap2` with the smaller pinned
window in `63761bf`, with ten steps per window.

| Width | Patches | Images | One GPU µs | Two GPUs µs | One / two |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 8 | 239 / 240 | 571 / 676 | 0.42× |
| 128 | 196 | 5 | 310 / 328 | 651 / 738 | 0.48× |
| 128 | 196 | 8 | 383 / 386 | 702 / 780 | 0.55× |
| 128 | 576 | 8 | 695 / 729 | 903 / 959 | 0.77× |
| 128 | 1,024 | 8 | 1,047 / 1,095 | 1,109 / 1,161 | 0.94× |
| 128 | 2,304 | 8 | 3,073 / 3,099 | 2,304 / 2,386 | 1.33× |
| 384 | 64 | 8 | 455 / 460 | 2,121 / 2,481 | 0.21× |
| 384 | 196 | 8 | 1,063 / 1,074 | 2,574 / 2,857 | 0.41× |
| 384 | 576 | 8 | 1,847 / 1,859 | 2,989 / 3,277 | 0.62× |
| 768 | 64 | 8 | 1,084 / 1,127 | 7,470 / 8,187 | 0.15× |
| 768 | 196 | 8 | 2,591 / 2,687 | 8,468 / 9,300 | 0.31× |
| 768 | 576 | 8 | 4,605 / 4,713 | 9,543 / 10,357 | 0.48× |

Both builds won only at 2,304 patches. Each verified 72 updates,
including the split of two and three images. Both replicas agreed
bit for bit. The largest absolute difference from a full batch was
`3.12e-6` rounded up.

The [batch sweep](results/ada-jepa-batches.csv.gz) keeps the same model
and transport, using four steps per window on `bjcap2`. Each entry divides
the one-card median by the two-card median. A value above one favors the
pair. The 576-patch sweep stops at 64 images.

| Width | Patches | B8 | B16 | B32 | B64 | B128 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 196 | 0.56× | 0.75× | 0.95× | 1.09× | 1.35× |
| 128 | 576 | 0.80× | 0.94× | 1.20× | 1.40× | — |
| 384 | 196 | 0.42× | 0.57× | 0.81× | 1.05× | 1.45× |
| 384 | 576 | 0.60× | 0.85× | 1.23× | 1.55× | — |
| 768 | 196 | 0.30× | 0.45× | 0.68× | 0.96× | 1.36× |
| 768 | 576 | 0.46× | 0.73× | 1.10× | 1.46× | — |

The pair won 11 of 27 medians and 10 of 27 p95s. At width 768 and
196 patches, each step stages 52,202,496 bytes of gradients. Increasing
the batch from 64 to 128 images left that cost fixed and moved the pair
ahead, at 20.56 ms against 28.06 ms. All 162 verification updates passed.
The largest absolute difference from a full batch was below `3.58e-6`.

To repeat the two sweeps on one build with the same CPU allocation,
set the two import roots as above and run

```bash
pixi run --locked bench-jepa-pair -- auto 14 5 0
export OMP_NUM_THREADS=2
taskset -c 11,27 python3 -S benchmarks/run_pair.py build/pair.csv.gz \
  --model jepa --binaries build/jepa-pair --method auto --reps 10
taskset -c 11,27 python3 -S benchmarks/run_pair.py build/batches.csv.gz \
  --model jepa --binaries build/jepa-pair --method auto --reps 4 --batch-sweep
```

## Short image attention

[Main grid](results/ada-short.csv.gz) ·
[Boundary grid](results/ada-short-boundary.csv.gz) ·
[Replay harness](attention.mojo) · [Scorer](short_attention.py)

Short image sequences used the independent-row kernels on Ada in
`e6e978a` (`sstock`). Build `34f5cc0` (`sship`) uses shared-memory tiles
for some of these grids. In both paths the forward pass computes exact
softmax attention and backward recomputes probabilities from saved row
statistics. The VJP columns include the forward pass.

Divide batch × heads × queries by the number of SMs (128 here).
The new tiles need at least eight rows per SM at head width 32.
At width 64, they need eight rows with fewer than 64 keys, four
when there are at least 64 keys and twice as many keys as queries,
and six otherwise. Both widths require at least 24 queries and 32 keys,
at least as many keys as queries, equal head counts and no causal mask.
These thresholds apply when the shorter sequence has fewer than 128
tokens. For width 32, the forward pass uses one query per team when
16-row tiles fit in one wave.

| Grid | Shapes | Forward median / p95 | Wins | Forward + VJP median / p95 | Wins |
|---|---:|---:|---:|---:|---:|
| Main, all | 448 | 1.809× / 1.801× | 383 | 1.700× / 1.691× | 388 |
| Main, newly tiled | 254 | 2.773× / 2.611× | 252 | 2.544× / 2.517× | 254 |
| Boundary, all | 324 | 2.039× / 1.943× | 316 | 1.966× / 1.961× | 320 |
| Boundary, newly tiled | 305 | 2.131× / 2.034× | 305 | 2.051× / 2.044× | 305 |

Ratios are geometric means of baseline time divided by candidate time.
Wins count smaller medians. On the main grid 28 forward medians fell
below 0.95×. Two used the new tiles, both with four images and 32
queries, keys and channels per head. With eight heads the median rose
from 4.56 to 4.85 µs. With twelve it rose from 5.37 to 6.53 µs.
The other 26 followed the same independent-row path in both builds.
All 559 newly tiled forward-plus-backward cases improved across the
two grids, counting each grid independently.

The scorer checks mean squares of the output and all three input
gradients across builds and trials. For elementwise checks against a
separate dense implementation, see [test_attention.mojo](../tests/test_attention.mojo).
Each synchronized window contains 32 replays on the main grid and
48 at the boundary. Compile `benchmarks/attention.mojo` with `-O3` and
`-I` pointing to each package, then run

```bash
taskset -c 11,27 python3 -S benchmarks/short_attention.py build/short.csv.gz \
  --sms 128 --binaries build/sstock build/sship
taskset -c 11,27 python3 -S benchmarks/short_attention.py build/boundary.csv.gz \
  --boundary --sms 128 --binaries build/sstock build/sship
```

## Full FP32 image updates

[Image model windows](results/ada-jepa.csv.gz) ·
[Two-step checks](results/ada-jepa.checks.csv) ·
[Rectangles](results/ada-rectangles.csv.gz) ·
[Patch products](results/ada-patches.csv.gz)

The Ada schedule combines the short attention tiles above with different
FP32 matrix tiles. It allows a partial last panel for an untransposed
left operand. With too few output blocks to fill the SMs it can halve the
tile height before splitting the reduction. Large aligned projections can
pack inputs once and reuse aligned copies, subject to the device cache
limit. A transposed left operand can still use the wider register tile.

The control (`jstock`) is `e6e978a`. The prototype (`jada1`) uses the
same FP32 choices as `2d0e0c7`. It also tried a BF16 schedule which these
FP32 runs never invoke. Batch four uses two target blocks, 64, 196 or
576 patches, and widths 128, 384 or 768. These are replay times on GPU
0, with 16 calls per window. Training includes the teacher pass, loss,
backward, AdamW and moving average. Each ratio divides the control time
by the prototype time.

| Work | Cases | Median ratio | p95 ratio | Median wins | Lowest median ratio |
|---|---:|---:|---:|---:|---:|
| Encoder | 9 | 1.0856× | 1.0779× | 9 | 1.0024× |
| Prediction | 9 | 1.0752× | 1.0669× | 8 | 0.9984× |
| Both inference tasks | 18 | 1.0804× | 1.0724× | 17 | 0.9984× |
| Training | 9 | 1.0855× | 1.0852× | 8 | 0.9996× |

At width 768 and 196 patches, encoder time fell from 314.49 to
282.51 µs, prediction from 407.85 to 327.64 µs and training from
1,784.95 to 1,478.24 µs. At 576 patches the same training step took
2,806.76 and 2,705.27 µs respectively. Both small losses came at
width 128 and 64 patches.

All 251,982,866 values in the replay comparison passed the FP32 bound,
maximum absolute difference 1.91e-6. Each replay matched its own eager
build bit for bit over the same number of values. On the prototype at
196 patches, Compute Sanitizer found zero errors in memcheck and
initcheck at width 384 and synccheck at 768. The leak check reported
zero live bytes with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0`.

### Matrix products

The product sweeps used GPU 1 and logical CPUs 12 and 28, with 28
calls per window. The inputs are binary fractions. All 682,257,744
outputs on the general grid and 363,184,128 on the patch grid matched
cuBLAS exactly in each build and trial.

| Grid | Cases | Median ratio | p95 ratio | Median wins | Lowest median ratio |
|---|---:|---:|---:|---:|---:|
| General | 860 | 1.0907× | 1.0792× | 543 | 0.4799× |
| Partial | 360 | 1.1346× | 1.1297× | 280 | 0.7637× |
| Aligned | 297 | 0.9906× | 0.9662× | 114 | 0.5609× |
| Narrow | 203 | 1.1709× | 1.1699× | 149 | 0.4799× |
| Patch products | 600 | 1.0646× | 1.0343× | 381 | 0.5735× |

On the general grid, 59 medians fell below 0.95×. On the patch grid
82 did. Individual calls include dispatch and some of these medians are
under 10 µs. The largest general loss was a 16 × 8192 × 128 NT
product. The aligned subset also lost in aggregate. The image model
shows the combined effect of attention and matrix changes.

Build [jepa_steps.mojo](jepa_steps.mojo) and
[rectangles.mojo](rectangles.mojo) for each revision. Use the same
driver and import roots for both revisions, then run

```bash
taskset -c 11,27 python3 benchmarks/compare_jepa.py build/image.csv.gz \
  --sides 8 14 24 --reps 16 --binaries build/jstock build/jada1 --scratch /dev/shm
python3 -S benchmarks/run_jepa.py build/image.csv.gz --compare jstock
taskset -c 12,28 python3 -S benchmarks/run_rectangles.py build/general.csv.gz \
  --binaries build/rstock build/rada1
taskset -c 12,28 python3 -S benchmarks/run_rectangles.py build/patches.csv.gz \
  --patches --binaries build/rstock build/rada1
```

## Decoder residuals

The decoder [ramp examples](../examples/ramp_models.mojo) add the skip
tensor in the output projections. For a routed feed-forward block the
second add still follows the scatter. The [resident decoder](steps.mojo)
has two dense projections that accept a skip. With `-D FUSE_RESIDUAL=1`,
their multiplications consume the full residual tensor as an addend.
The comparison used the package at `e6e978a` with that harness switch
as the only change. The FP32 skip remains FP32 in both precision modes.

[GPU 0 windows](results/ada-decoder-0.csv.gz) ·
[GPU 1 windows](results/ada-decoder-1.csv.gz) ·
[Workload](reproduce.md#what-counts-as-one-step)

Each row gives replay medians in µs for separate and fused adds.
The last column uses the same order for p95 on GPU 0. GPU 1 ran on
logical CPUs 12 and 28. Each synchronized window used 64 calls.
In each precision on each GPU, all 1,417,218 inference and two-step
values agreed bit for bit, including both AdamW moments.

| Projection | Batch | Mode | GPU 0 median | GPU 1 median | GPU 0 p95 |
|---|---:|---|---:|---:|---:|
| FP32 | 1 | Inference | 25.503 / 24.124 | 25.520 / 24.093 | 25.648 / 24.194 |
| FP32 | 4 | Inference | 30.094 / 28.717 | 30.141 / 28.714 | 30.178 / 28.821 |
| FP32 | 4 | Training | 88.437 / 87.468 | 88.415 / 87.406 | 88.677 / 87.648 |
| BF16 | 1 | Inference | 21.046 / 19.139 | 21.065 / 19.125 | 21.133 / 19.252 |
| BF16 | 4 | Inference | 29.180 / 27.303 | 29.190 / 27.287 | 29.340 / 27.448 |
| BF16 | 4 | Training | 82.126 / 80.012 | 81.859 / 79.836 | 82.209 / 80.093 |

Run the following on each GPU. Repeat with `-D BF16=1` on both build
commands and a fresh snapshot directory. The CSV files store warmup
and per-call times in milliseconds.

```bash
mkdir -p build/check/{skip,add}
pixi run --locked mojo build -O3 -I . benchmarks/replay.mojo -o build/add
pixi run --locked mojo build -O3 -I . -D FUSE_RESIDUAL=1 benchmarks/replay.mojo -o build/skip
build/add 1 decoder build/check/add
build/skip 1 decoder build/check/skip
python benchmarks/verify.py build/check/skip build/check/add --case decoder --exact
for exe in add skip skip add skip add
do
    "build/$exe" 64 decoder
done
```

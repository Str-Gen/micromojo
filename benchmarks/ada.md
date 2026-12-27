# RTX 4090 measurements

GPULab cluster 5 provided two 24 GiB RTX 4090s, driver 595.91.07 and a
Xeon Silver 4108. Both GPUs were on NUMA node 0, with PCIe Gen 3 ×8 links
under load. The available host cores were on node 1. The pair used
Flywheel's pinned staging with automatic transport. See the [build and
validation instructions](data_parallel.md#build-and-validate) for the
import roots and revisions.

The timings below used Mojo 1.3.0, MAX 26.8.0 and `-O3`. The driver
process ran on logical CPUs 11 and 27, siblings of one physical core,
with two OpenMP threads. Other builds could run on the other two assigned
cores. Both GPUs were dedicated to the pair during timing. Each table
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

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

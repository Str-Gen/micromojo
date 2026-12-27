# LeJEPA with a new sketch on every update

[Raw windows](results/a100-lejepa.csv.gz) · [Update checks](results/a100-lejepa.checks.csv) · [Runner](run_lejepa.py) · [Workload](lejepa_steps.mojo)

This [teacher-free probe](../examples/lejepa.mojo) follows the
[LeJEPA example](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md).
Each of 32 synthetic 16×16 RGB images contributes two views. The second
flips the first horizontally and maps pixel values to `0.8 * x + 0.1`.
A shared 128-channel encoder reads 16 patches with 48 channels each.
The projector maps each pooled vector to 128 features. The loss is 0.95
times the mean squared deviation from the view average plus 0.05 times
SIGReg, integrated with 17 knots on the positive half of the interval.

Each step draws fresh Gaussian vectors, normalizes them, and overwrites
the direction matrix **before** replay. Capturing the draw itself would
repeat its seed. Replay computes both branches, their loss and gradients.
AdamW follows the replay. Gradients start empty at capture so each replay
overwrites the previous step's gradients. Inputs stay on device.

## A100 80 GB PCIe

GPULab cluster 101, driver 615.71.09, Xeon Gold 6240R, Mojo 1.3.0 and
MAX 26.8.0. These are **median / nearest-rank p95 µs** across three
alternating trials, each with four warmup updates and seven synchronized
windows of eight updates. Setup and capture are outside the timed windows.

| Directions | Host draw | Device draw | Full step before | Full step after | Training speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 224.79 / 252.02 | 13.72 / 14.10 | 506.08 / 507.37 | 451.42 / 451.66 | 1.12× |
| 256 | 871.26 / 876.41 | 14.74 / 15.14 | 995.80 / 1,007.56 | 490.37 / 490.81 | 2.03× |
| 1,024 | 3,671.55 / 3,721.57 | 17.27 / 17.62 | 3,819.24 / 3,862.27 | 632.75 / 633.62 | 6.04× |

The draw columns time the complete redraw in isolation. The step columns
already include it. CPU generation and work on the GPU can overlap across
updates, so the isolated times do not add to the step time.

Two updates per shape checked 5,219,346 values against the host control.
The largest differences were `2.54e-7` for directions, `9.54e-7` for the
two objective terms, `5.97e-8` for the weighted loss and `3.17e-7` for
gradients, Adam moments and updated weights, all rounded up. Both runs
also had to change their directions between steps. Independent scalar
[quadrature and derivative checks](../tests/test_lejepa.mojo) cover the
small probe.

Two separate runs isolate the contributions.

* Moving normalized directions to the [training stream](results/a100-lejepa-draw.csv.gz)
  took the 1,024-direction step from 3,860.50 to 661.72 µs.
  [Snapshot checks](results/a100-lejepa-draw.checks.csv)
* Computing a [single-axis reduction](results/a100-lejepa-mean.csv.gz)
  by constant strides saved another 26–29 µs across these sizes.
  [All snapshot differences were zero](results/a100-lejepa-mean.checks.csv).

## Reproduce

Use the [GPULab environment](reproduce.md#gpulab-storage) with NumPy
and adjust the CPU affinity to the reservation. The host control
(`f78f41c`) already has indexed parameter initialization. The device
draw comes from `6117289`. The two trees for the combined comparison
differ only in the example and the single-axis reduction in
`tensor.mojo`. Run the same harness against each.

```sh
mkdir -p build/host build/device
git archive f78f41c micromojo examples | tar xf - -C build/host
git archive 6117289 micromojo examples | tar xf - -C build/device
git show 570686b:micromojo/tensor.mojo > build/device/micromojo/tensor.mojo
for tree in host device; do
    pixi run --locked mojo build -O3 -I build/$tree -I build/$tree/examples \
        benchmarks/lejepa_steps.mojo -o build/lejepa-$tree
done
taskset -c 43,91 python benchmarks/run_lejepa.py build/call.csv.gz \
    --before build/lejepa-host --binary build/lejepa-device --scratch /dev/shm
```

For the first isolated comparison, omit the `git show` line. For the
second, export `6117289` into both directories and keep that line.

## Initializing parameters

[Uniform samples](results/a100-sampling.csv.gz) · [Initial sweep](results/a100-sampling-initial.csv.gz) · [Harness](sampling.mojo)

The same [generator](../micromojo/random.mojo) also fills parameters.
Each lane can compute its SplitMix64 draw from the starting state and
its index. This avoids constructing a list of FP32 values and transferring
it from host memory. A device without FP64 falls back to CPU generation.
Before timing, the harness checks every FP32 bit, the resulting state
and the next draw against sequential host sampling for nine lengths
and four ranges. The Gaussian path used by SIGReg consumes pairs of
uniforms. It discards the last unused value at odd sizes and uses FP32
trigonometry, so it has separate numerical checks.

Median / p95 in µs for allocating and filling one tensor, including the
upload for the host version on GPU. The CPU and GPU runs used different
cores on the same worker. These times measure initialization only.

| Elements | CPU host | CPU indexed | A100 host | A100 indexed |
|---:|---:|---:|---:|---:|
| 16 | 8.30 / 11.07 | 0.29 / 0.34 | 7.86 / 8.03 | 2.87 / 2.94 |
| 6,144 | 35.75 / 38.96 | 5.05 / 5.30 | 27.31 / 29.62 | 2.81 / 2.91 |
| 16,384 | 77.04 / 80.27 | 13.06 / 13.31 | 59.73 / 60.17 | 2.85 / 2.91 |
| 294,912 | 1,139.66 / 1,180.42 | 442.24 / 459.03 | 1,109.73 / 1,122.62 | 5.37 / 5.53 |
| 1,179,648 | 5,125.03 / 6,857.81 | 1,485.10 / 1,612.91 | 4,532.89 / 6,121.80 | 11.76 / 12.41 |
| 16,777,216 | 89,913.77 / 97,555.70 | 9,386.73 / 14,897.15 | 92,497.45 / 108,887.47 | 52.74 / 53.88 |

In the initial sweep, the indexed CPU path took 131.45 µs at 16,384
elements. The host control in that run took 43.88 µs. Short fills now
stay on one CPU worker below 65,536 elements. Compare each version
with the control in its own run since the controls varied too.

Build with the threshold from `3648193` or use `b5669b1` for the
initial version. Each trial discards window zero and keeps seven windows
of `max(1, min(64, 1048576 // count))` fills. Both devices use a 128 MiB
buffer cache.

```sh
pixi run --locked mojo build -O3 -I . benchmarks/sampling.mojo -o build/sampling
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for order in 0 1 0; do taskset -c 44,45 build/sampling cpu "$order"; done
for order in 0 1 0; do taskset -c 43,91 build/sampling gpu "$order"; done
```

## Two-GPU training

[SketchShard](../examples/sketch_pair.mojo) · [Unequal-shard check](../tests/test_lejepa_pair.mojo) · [Full update](lejepa_pair.mojo)

The consistency term averages over samples independently. SIGReg
squares a **batch mean**. Averaging already squared local errors loses
the cross terms between shards. Both GPUs therefore use the same
random directions and exchange one message before backward. Choose
either of two exact decompositions.

* `features` sends the projected samples and concatenates them in rank
  order. Both GPUs evaluate the sketch on all samples. For V views,
  global batch N and feature width D the two directions together
  transfer `4 V N D` bytes in FP32.
* `moments` sends the real and imaginary local means at each knot.
  Combine them in rank order with weights `n_i / N` before subtracting
  the Gaussian or squaring. For S directions and K knots the two
  directions together transfer `16 V S K` bytes. Each GPU evaluates
  the trigonometric functions only on its own samples.

Let `C_i` be local consistency and `P` the global penalty, including its
factor N. The objective is `0.95 * sum_i (n_i / N) C_i + 0.05 * P`.
Received values are detached, so the derivative of P on each device
already represents that shard's contribution. Seed backward on
`[C_i, P]` with `[0.95, 0.05 * N / n_i]`. This cancels the weight that
`GradientPair.average` will apply to the second derivative contribution.
For reporting, weight the local consistency terms and count P once.
The backward seeds are not the reporting weights.

The [eager test](../tests/test_lejepa_pair.mojo) deliberately puts two
different distributions on shards of two and three samples. It checks
that the naive local penalties disagree and compares both corrected
values and every input gradient to a full batch on two successive draws.
The recorded version splits each graph at the exchange. Replay both
local projections, exchange, replay both backwards, average gradients
by shard size and step two independent optimizers. The first two steps
compare the two loss terms, directions, gradients, weights and both
Adam moments to a full batch. Both replicas must agree exactly on
parameter state and gradients.

Use the [optional import roots](data_parallel.md) and two CUDA devices.
The benchmark arguments select the transport, message, global batch,
number of directions and steps per window. Zero steps verifies only.
The first GPU receives the shorter shard for odd batches.

```sh
export FLYWHEEL_SRC=$PWD/../../flywheel/src
export IO_URING_SRC=$PWD/../../io_uring
pixi run --locked test-lejepa-pair auto
pixi run --locked bench-lejepa-pair -- auto moments 5 11 0
build/lejepa-pair auto features 32 256 8
build/lejepa-pair auto moments 32 256 8
```

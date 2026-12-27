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

On a GPU worker, `pixi run --locked bench-lejepa -- 8` times eight
steps per window for 64, 256 and 1,024 random directions. Pass `0`
instead to print the number and total bytes of buffers held by each
recording. See the [storage measurement](#computing-both-moments-in-one-pass)
for what this count includes.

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

## Two resolutions in one update

The `--crops` option in [the runner](run_lejepa.py) adds the six local
views from [probe 60](../README.md#joint-embedding-prediction) to each
pair of global views. In both implementations, each 16×16 image supplies
two views on a 4×4 patch grid and six 8×8 crops on a 2×2 grid. The crops
start at rows 0 and 8 and columns 0, 4 and 8. They stay fixed during the run.
This tests the [multi-crop objective](https://arxiv.org/html/2511.08544v1)
with synthetic inputs. It does not measure augmentation or decoding.

The two encoder calls share all trainable tensors and process 56 tokens
per image, with 608 query-key pairs per head. The projector operates once
on all eight pooled outputs. The two global projections supply the mean
that all eight predict. Local crops contribute to its gradient. Each
view has a separate characteristic function over the batch, using the
same fresh directions. Weighting, optimizer and two-step checks match
the two-view comparison. The raw timing column `local_views` is six here
and zero for the original workload.

```sh
pixi run --locked bench-lejepa -- 0 '' 32 crops
python benchmarks/run_lejepa.py build/crops.csv.gz --batch 32 --torch --crops
```

On one RTX 4090, the eight-view model in `3f9c265` passed 19,501,128
FP32 comparisons to PyTorch 2.8 eager and CUDA graph at batches 32
and 128. This includes 64, 256 and 1,024 directions and two updates per
case. The largest absolute difference was `1.785e-5` rounded up.

At batch 512 both PyTorch runs failed the first update with 256
directions. One of 812,547 values exceeded the same FP32 bound. The
gradient of element 26,833 of the encoder feed-forward output matrix
was `-1.979e-9` in Mojo and `1.630e-9` in PyTorch eager. With AdamW's
`1e-8` epsilon, that changed the first updated weight by `3.054e-5`.
Recomputing AdamW in FP64 from each run's own moments reproduced all
updated weights within `1.5e-8` on both steps. A separate diagnostic
found that the same weight still exceeded tolerance on step two.
The benchmark stops on a failed check before timing. These comparisons
use a serial sum per Fourier coefficient.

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

### Two RTX PRO 4500 Blackwell GPUs

[Raw timings and checks](results/blackwell-lejepa-pair.csv.gz)

GPULab cluster 104, driver 615.71.09, Xeon w5-3535X, logical CPUs
16 and 36, Mojo 1.3.0 and MAX 26.8.0 at `8345a88`. The two GPUs share
a NUMA node across PCIe host bridges. Both the driver topology and
PyTorch 2.8+cu128 reported bidirectional peer capability, but MAX
reported it unavailable. Flywheel's `auto` used **pinned host staging**
for both exchanges. Explicit `peer` raised an error. Each update moved
1,625,088 gradient bytes, in addition to the message for the penalty.

Median / p95 in µs per complete update, using the same patch encoder
and views as the one-GPU experiment above. Variant 0 runs the unsplit
graph, variant 1 uses the two shards. Each process alternated them for
seven windows of eight steps after four warmups per variant. Three
trials switched the order of the strategies and reversed the shape
order on trial two. Each two-GPU column has its own one-GPU control.
The final column divides the single-GPU median by the two-GPU median
for the moments strategy.

| Global batch | Directions | One, features control | Two, features | One, moments control | Two, moments | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 11 | 152 / 153 | 242 / 243 | 152 / 153 | 250 / 253 | 0.61× |
| 32 | 64 | 233 / 234 | 296 / 303 | 234 / 235 | 296 / 304 | 0.79× |
| 32 | 256 | 251 / 251 | 312 / 314 | 251 / 251 | 302 / 303 | 0.83× |
| 32 | 1,024 | 355 / 355 | 408 / 410 | 353 / 354 | 367 / 369 | 0.96× |
| 128 | 64 | 519 / 521 | 468 / 469 | 521 / 522 | 451 / 457 | 1.16× |
| 128 | 256 | 617 / 618 | 573 / 577 | 616 / 617 | 492 / 493 | 1.25× |
| 128 | 1,024 | 995 / 1,006 | 964 / 985 | 996 / 998 | 708 / 712 | 1.41× |
| 512 | 64 | 1,583 / 1,602 | 1,091 / 1,098 | 1,583 / 1,605 | 964 / 970 | 1.64× |
| 512 | 256 | 1,970 / 2,002 | 1,472 / 1,482 | 1,953 / 2,003 | 1,145 / 1,153 | 1.71× |
| 512 | 1,024 | 4,444 / 4,463 | 3,919 / 3,937 | 4,451 / 4,477 | 2,071 / 2,084 | 2.15× |

At 512 images and 1,024 directions the moments message used 557,056
bytes against 524,288 bytes for features. Its advantage here comes
with less duplicated calculation despite a larger message. The two
shards have different kernel shapes and working sets from the full
batch. A ratio above two at this one size does not predict scaling to
more devices. At 32 images even the faster exchange lost to one GPU.

Across 120 verification updates the two replicas agreed exactly.
The largest differences from the corresponding joint batches were
`5.83e-11` in consistency, `3.06e-5` in the batch-scaled penalty and
`6.26e-7` in gradients, weights or moments, rounded up. Every value
met the absolute plus relative tolerance. To reproduce a cell, run
the command below for each policy in three separate processes.
The archive prefixes each benchmark line with trial and binary name.

```sh
taskset -c 16,36 build/lejepa-pair auto moments 512 1024 8
```

## Computing both moments in one pass

[32 images](results/blackwell-lejepa-32.csv.gz) ([checks](results/blackwell-lejepa-32.checks.csv)) ·
[128 images](results/blackwell-lejepa-128.csv.gz) ([checks](results/blackwell-lejepa-128.checks.csv)) ·
[512 images](results/blackwell-lejepa-512.csv.gz) ([checks](results/blackwell-lejepa-512.checks.csv)) ·
[Recorded buffer requests](results/blackwell-lejepa-memory.csv)

The previous two-GPU experiment exposed the cost of the single-GPU
baseline at large batch sizes. The original implementation created an
angle, cosine and sine for every sample, direction and frequency. At
512 images, two views, 1,024 directions and 17 knots, each such FP32
tensor is 68 MiB. Parallelizing the strided reductions alone helped the
old model but added overhead at larger sizes after fusion. The final
implementation leaves those general reductions unchanged.

[Fourier means](../examples/fourier.mojo) use the existing custom VJP
API. One worker accumulates both means at a fixed frequency for one
channel and view. In reverse, one worker recomputes all frequencies
for a single sample and channel. For angle `t * x` and incoming real
and imaginary gradients `a` and `b`, its contribution is
`t * (b * cos(t * x) - a * sin(t * x)) / batch`. Frequency gradients
are unsupported and passing tracked frequencies raises an error.
This still evaluates every sample at every knot. The operation retains
the input and fixed frequencies and writes just two means per view,
direction and knot. It never writes the full angle grid.

### One RTX PRO 4500 Blackwell

Same host and versions as the staged comparison, GPU 1 and logical CPUs
17 and 37. Both versions use fresh device draws. Each step includes
the draw, forward, loss, reverse pass and AdamW. Entries give median /
p95 µs over 21 windows of eight steps, and the sum of tensor storage
requests made **during capture** in MiB before / after. That sum excludes
inputs, weights, work outside the recording and driver overhead. It is
not peak GPU memory.

| Batch | Directions | Original | Fused | Speedup | Captured MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 238.22 / 238.60 | 211.94 / 212.26 | 1.12× | 21.45 / 19.07 |
| 32 | 256 | 254.93 / 255.26 | 211.44 / 212.03 | 1.21× | 28.94 / 19.42 |
| 32 | 1,024 | 361.72 / 362.68 | 235.52 / 236.29 | 1.54× | 58.91 / 20.81 |
| 128 | 64 | 535.47 / 536.40 | 452.78 / 453.36 | 1.18× | 90.74 / 81.19 |
| 128 | 256 | 628.95 / 630.32 | 458.53 / 459.33 | 1.37× | 120.03 / 81.82 |
| 128 | 1,024 | 1,026.96 / 1,047.58 | 492.13 / 493.23 | 2.09× | 238.44 / 85.59 |
| 512 | 64 | 1,606.86 / 1,616.57 | 1,357.08 / 1,358.84 | 1.18× | 339.19 / 300.95 |
| 512 | 256 | 2,058.03 / 2,065.95 | 1,450.73 / 1,460.18 | 1.42× | 455.67 / 302.71 |
| 512 | 1,024 | 4,538.91 / 4,566.57 | 1,522.39 / 1,528.95 | 2.98× | 921.58 / 309.73 |

Two updates per shape compared 15,658,038 values, all within the FP32
bounds. Direction matrices were identical. The largest differences
were `1.53e-5` in the unscaled terms, `9.54e-7` in the loss and `8.95e-8`
in the gradients and optimizer state, rounded up. The
[direct test](../tests/test_lejepa.mojo) also compares against scalar
FP64 means and derivatives with irregular frequencies and independent
upstream gradients for each component.

Use the harness at `0f30990` against both examples. Only
`examples/lejepa.mojo` needs to be overridden for the single-device
control. Use an empty directory for the original example.

```sh
mkdir -p build/control
git show 04d0f28:examples/lejepa.mojo > build/control/lejepa.mojo
pixi run --locked mojo build -O3 -I . -I build/control -I examples benchmarks/lejepa_steps.mojo -o build/ljref
pixi run --locked mojo build -O3 -I . -I examples benchmarks/lejepa_steps.mojo -o build/ljfusion
export CUDA_VISIBLE_DEVICES=1
for n in 32 128 512; do
    taskset -c 17,37 python benchmarks/run_lejepa.py build/lj-$n.csv.gz \
        --before build/ljref --binary build/ljfusion --scratch /dev/shm --batch "$n"
    build/ljref 0 "" "$n"
    build/ljfusion 0 "" "$n"
done
```

### Scaling after fusion

[Raw windows and checks](results/blackwell-lejepa-fused-pair.csv.gz)

The previous two-GPU table used the unfused single-GPU control. Repeating
the [same experiment](#two-rtx-pro-4500-blackwell-gpus) with `d9442e9`
on **both** sides gives the following medians / p95 in µs. The
single-GPU column and the speedup use the moments run's control
on GPU 0. Feature exchange has a separate control in the archive.

| Batch | Directions | One GPU | Two, features | Two, moments | Speedup |
|---:|---:|---:|---:|---:|---:|
| 5 | 11 | 138 / 138 | 228 / 229 | 227 / 229 | 0.61× |
| 32 | 64 | 208 / 209 | 270 / 272 | 271 / 272 | 0.77× |
| 32 | 256 | 208 / 208 | 271 / 280 | 268 / 270 | 0.78× |
| 32 | 1,024 | 231 / 232 | 292 / 294 | 296 / 298 | 0.78× |
| 128 | 64 | 446 / 447 | 404 / 405 | 404 / 406 | 1.10× |
| 128 | 256 | 451 / 453 | 406 / 408 | 404 / 406 | 1.12× |
| 128 | 1,024 | 484 / 485 | 436 / 438 | 435 / 437 | 1.11× |
| 512 | 64 | 1,344 / 1,383 | 843 / 853 | 828 / 838 | 1.62× |
| 512 | 256 | 1,353 / 1,411 | 853 / 863 | 832 / 846 | 1.63× |
| 512 | 1,024 | 1,421 / 1,488 | 922 / 940 | 884 / 896 | 1.61× |

At 512 images and 1,024 directions the two-device moments step
dropped from 2,071 to 884 µs. The faster single-GPU control reduced
the speedup from 2.15× to 1.61×. At 128 images the transport choices
came within 2 µs of each other. At 32 images the single GPU still won
at every sketch size.

Across the 120 checked updates, both replicas again matched exactly.
The largest differences from the full batch were `5.83e-11` in
consistency, `3.06e-5` in the penalty and `6.49e-7` in gradients and
optimizer state, rounded up. Both the three-view derivative test
and a separate 16+17 split passed with automatic and explicit staged
transfers.

## Matching PyTorch on Blackwell

On GPU 1 of the same host, the [fused example](../examples/fourier.mojo)
achieved a **1.32× geometric mean speedup** for full FP32 updates
over the fastest of three [PyTorch 2.8.0 CUDA 12.8 implementations](lejepa_reference.py).
The compiled graph won among those three in every case. The Mojo median
was lower in all nine cases. Its p95 was at most 90% of the fastest
reference p95 in eight. Batch 512 with 256 directions missed that target.

Median / nearest-rank p95 in **µs** for 21 windows of eight updates.
Each trial used a fresh process for each engine. Trials two and three
reversed and rotated the starting order. Preparation of the two views,
graph setup, compilation and four warmup updates are outside the windows.

| Batch | Directions | Eager | CUDA graph | Compiled graph | Mojo replay | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 1480.33 / 1661.37 | 424.96 / 425.45 | 360.98 / 364.05 | 211.76 / 212.02 | 1.70× |
| 32 | 256 | 1477.64 / 1499.78 | 435.66 / 436.79 | 361.21 / 361.93 | 209.89 / 210.11 | 1.72× |
| 32 | 1,024 | 1475.40 / 1501.85 | 468.89 / 470.15 | 375.08 / 375.42 | 234.49 / 235.21 | 1.60× |
| 128 | 64 | 1471.40 / 1532.46 | 627.48 / 628.79 | 564.53 / 567.34 | 449.51 / 450.52 | 1.26× |
| 128 | 256 | 1452.56 / 1475.21 | 680.30 / 681.53 | 567.92 / 568.66 | 455.49 / 456.12 | 1.25× |
| 128 | 1,024 | 1460.59 / 1538.32 | 943.68 / 945.41 | 602.15 / 603.40 | 489.02 / 489.92 | 1.23× |
| 512 | 64 | 1634.88 / 1639.95 | 1579.98 / 1582.53 | 1507.49 / 1510.49 | 1346.33 / 1348.10 | 1.12× |
| 512 | 256 | 1883.46 / 1898.33 | 1838.54 / 1846.31 | 1542.04 / 1543.10 | 1434.19 / 1446.97 | 1.08× |
| 512 | 1,024 | 4109.40 / 4122.07 | 4053.08 / 4069.49 | 1712.49 / 1714.37 | 1513.40 / 1516.52 | 1.13× |

**Timed draws are independent.** Every update includes fresh normalized
Gaussian directions, the shared encoder and projection, both objective
terms, backward and AdamW. PyTorch uses scaled dot product attention
and fused AdamW with TF32 disabled. Its graphs capture the draw and
optimizer too. The compiled case uses Inductor for the objective with
backward and for the optimizer step. Mojo draws before replay and applies
AdamW afterwards, all inside the timed interval.

**Checks share draws.** For two consecutive updates per shape, the runner
reads the Mojo directions, checks unit norm and resampling, then gives
each reference those directions. All 43,877,538 comparisons passed
`2e-5 + 2e-4 * abs(reference)`. Maximum absolute errors, rounded up,
were `2.33e-10` in consistency, `4.58e-5` in the unscaled penalty,
`2.87e-6` in the loss and `6.27e-6` across gradients, Adam moments
and updated weights.

| Batch | Raw data | Two steps per reference |
|---:|---|---|
| 32 | [Windows](results/blackwell-lejepa-torch-32.csv.gz) | [Checks](results/blackwell-lejepa-torch-32.checks.csv) |
| 128 | [Windows](results/blackwell-lejepa-torch-128.csv.gz) | [Checks](results/blackwell-lejepa-torch-128.checks.csv) |
| 512 | [Windows](results/blackwell-lejepa-torch-512.csv.gz) | [Checks](results/blackwell-lejepa-torch-512.checks.csv) |

Reproduce with `ac6c484`, the same `build/ljfusion` as above and
the CPU affinity of the second GPU on this host.

```sh
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for n in 32 128 512; do
    taskset -c 17,37 python benchmarks/run_lejepa.py build/lj-torch-$n.csv.gz \
        --torch --binary build/ljfusion --scratch /dev/shm --batch "$n"
done
```

## Two and eight views on Blackwell

At `86e73a9`, the full FP32 update achieved a **1.43× speedup**
over 15 two-view cases and **1.59×** over nine eight-view cases.
These are geometric means of the fastest reference median divided by
the Mojo median. Compiled CUDA graphs led PyTorch 2.8.0+cu128 in all
24 cases. Mojo won all 24 medians and its p95 was below 90% of the
winning reference p95 in every case.

The GPULab host had two RTX PRO 4500 Blackwell cards, driver 615.71.09
and a Xeon w5-3535X. The two-view runs used GPU 0 and CPUs 10,30. The
eight-view runs used GPU 1 and CPUs 11,31. Compare engines within a row.
The inputs, redraws, optimizer and three references follow the preceding
section. Each of three processes per engine recorded seven synchronized
windows of 16 full updates. Each cell below gives the **Mojo / compiled
PyTorch median in µs**. Links include the other engines and every window.

| Views | Batch | 64 directions | 256 | 1,024 | Raw data |
|---:|---:|---:|---:|---:|---|
| 2 | 32 | 197 / 354 | 197 / 356 | 221 / 370 | [Windows](results/blackwell-views-32.csv.gz) · [Checks](results/blackwell-views-32.checks.csv) |
| 2 | 128 | 387 / 555 | 395 / 560 | 430 / 595 | [Windows](results/blackwell-views-128.csv.gz) · [Checks](results/blackwell-views-128.checks.csv) |
| 2 | 512 | 1,030 / 1,489 | 1,108 / 1,528 | 1,207 / 1,697 | [Windows](results/blackwell-views-512.csv.gz) · [Checks](results/blackwell-views-512.checks.csv) |
| 2 | 1,024 | 2,227 / 2,876 | 2,277 / 2,960 | 2,455 / 3,292 | [Windows](results/blackwell-views-1024.csv.gz) · [Checks](results/blackwell-views-1024.checks.csv) |
| 2 | 2,048 | 4,692 / 6,009 | 4,795 / 6,193 | 5,097 / 6,886 | [Windows](results/blackwell-views-2048.csv.gz) · [Checks](results/blackwell-views-2048.checks.csv) |
| 8 | 32 | 326 / 553 | 336 / 565 | 391 / 621 | [Windows](results/blackwell-crops-32.csv.gz) · [Checks](results/blackwell-crops-32.checks.csv) |
| 8 | 128 | 681 / 1,034 | 735 / 1,071 | 859 / 1,258 | [Windows](results/blackwell-crops-128.csv.gz) · [Checks](results/blackwell-crops-128.checks.csv) |
| 8 | 512 | 1,977 / 3,162 | 2,082 / 3,349 | 2,443 / 4,121 | [Windows](results/blackwell-crops-512.csv.gz) · [Checks](results/blackwell-crops-512.checks.csv) |

All 117,006,768 comparisons passed the original FP32 bound. Maximum
absolute error over gradients, Adam moments and weights was below
`9.18e-6`. The unscaled penalty grows with batch size. Its maximum
absolute error was `9.77e-4` rounded up. The implementation splits long
sample sums across warp lanes, uses the equivalent sigmoid expression
for cubic GELU and shares the same small-angle sine and cosine series
between the forward and reverse passes.

### Where the check stops

At batch 4,096 with two views, [eager and graph](results/blackwell-views-4096.checks.csv)
passed all 9,750,564 comparisons. The compiled check failed at 256
directions. The harness stopped before timing this batch. The
[diagnostic](lejepa_audit.py) repeated the same draws and found
[one weight outside tolerance](results/blackwell-views-4096-engines.csv)
on step one and 297 values on step two. Compiled PyTorch also differed
from eager PyTorch at one and 292 values respectively.

The [first projection weight at offset 3,901](results/blackwell-views-4096-weight.csv)
in parameter 7 had first-step gradients of −8.85e-8 in the FP64
recomputation, −8.87e-8 in Mojo, −7.96e-8 in eager PyTorch and +4.95e-8
in compiled PyTorch. AdamW divides that first gradient by its magnitude
plus 1e-8. Replaying the scalar update in FP64 with each observed
gradient reproduces the resulting 0.000173 weight gap. This isolates the
effect of the sign change. The compiled comparison remains a failure.

### Fixed global batch on two GPUs

The [small two-view](results/blackwell-views-pair.csv.gz) and
[small eight-view](results/blackwell-crops-pair.csv.gz) runs covered
5, 32, 128 and 512 images. The [large two-view](results/blackwell-views-scale.csv.gz)
and [large eight-view](results/blackwell-crops-scale.csv.gz) runs covered
512, 1,024, 2,048 and 4,096 images at 64 and 1,024 directions. Both
message formats used pinned staging through Flywheel. MAX declined peer
access. Each trial measured the full batch and split batch, with
eight updates per window. These medians in µs use the moments exchange.

| Views | Images | Directions | One GPU | Two GPUs | Speedup |
|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 11 | 134.02 | 250.00 | 0.54× |
| 2 | 128 | 1,024 | 420.76 | 422.39 | 1.00× |
| 2 | 512 | 1,024 | 1,140.63 | 775.02 | 1.47× |
| 2 | 4,096 | 1,024 | 10,805.66 | 5,199.96 | 2.08× |
| 8 | 32 | 1,024 | 385.80 | 502.63 | 0.77× |
| 8 | 128 | 1,024 | 817.49 | 745.08 | 1.10× |
| 8 | 512 | 1,024 | 2,353.02 | 1,497.17 | 1.57× |
| 8 | 4,096 | 1,024 | 20,673.01 | 9,840.19 | 2.10× |

All 432 checked updates had bitwise matching replicas. Gradients and
optimizer state differed from the unsplit computation by at most
`2.31e-6` rounded up. Across both message types, two GPUs won 23 of
40 small cases and 32 of 32 large cases. Halving the local batch changes
the kernel shapes and working set. Ratios above two apply to these
specific shapes.

To reproduce, build the single and pair executables as above. Use
`8c7a3cf` for the diagnostic. Repeat the single-device command with
the batches in the table and add `--crops` for eight views. Drop
`--batch-sweep` for the smaller pairs and use `--model lejepa` for two
views. Set the affinity to match the available cores on the new host.

```sh
CUDA_VISIBLE_DEVICES=0 taskset -c 10,30 python benchmarks/run_lejepa.py build/views.csv.gz \
    --binary build/lejepa-steps --torch --batch 2048 --reps 16 --scratch /dev/shm
CUDA_VISIBLE_DEVICES=1 taskset -c 11,31 python benchmarks/lejepa_audit.py \
    --batch 4096 --directions 256 --scratch /dev/shm
taskset -c 10,30 python -S benchmarks/run_pair.py build/crops-scale.csv.gz \
    --model lejepa-crops --batch-sweep --method auto --reps 8 --binaries build/lejepa-pair
```

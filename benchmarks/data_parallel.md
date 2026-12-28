# Exchange and average FP32 gradients on two devices

[GradientPair](../examples/gradient_pair.mojo) is an optional data-parallel
training example. It uses two micromojo streams, typed MAX buffers and
the Flywheel DeviceLink. The micromojo package has no new
dependency. The example uses its internal storage and stream APIs. Keep
the example at the same revision as micromojo.

For disjoint training inputs from one Flywheel reader, see the
[two-device RGB benchmark](jepa-batches.md#two-devices).

## Contract

Give the constructor two lists of distinct tracked leaves. The lists must
have the same order and shapes. Create a separate Device and optimizer
per replica. Initialize corresponding weights and optimizer states
identically. The pair retains handles to these leaves. Rebuild it after
replacing any of them. A minimal step with two local mean losses is

```mojo
from gradient_pair import GradientPair
from micromojo import SGD

# Once, before training
var pair = GradientPair(left, right, method="auto")
var first = SGD(left, lr=0.1)
var second = SGD(right, lr=0.1)

# Once per update, with both streams under exclusive control
first.zero_grad()
second.zero_grad()
loss_left.backward()
loss_right.backward()
pair.average(samples_left, samples_right)
first.step()
second.step()
```

- Counts are positive denominators for the two local means. For the same
  number of examples, use `pair.average()`. For masked data supply the
  actual contributing counts. A shard with no contribution needs a
  separate policy. Batch statistics, model buffers, random streams and
  inputs remain the caller's responsibility.
- The example validates every gradient before changing any of them. Each
  replica computes the same weighted sum in the same operand order.
  Weights are FP32 ratios with FP64 host intermediates. Expect rounding
  differences compared with accumulating one batch in a different order.
  Clip gradients **after** the exchange. Gradient handles observe the
  in-place update. On a device failure discard both sets of gradients
  and redo backward before stepping.
- Keep graph recordings and all their inputs alive. Capture forward and
  backward separately on each stream and call `average` after both replays.
  Do not clear the gradient handles between graph replays. The graph
  writes to its original addresses. Capture cannot encompass the host
  coordination in `average`.
- `method="peer"` requires mutual access. `"auto"` also permits bounded
  pinned staging. `"staged"` forces it, including on two distinct streams
  of one GPU. Calls complete on both streams. One host thread issues all
  work. The reducer does not overlap communication with backward.
- `bucket_bytes` defaults to 16 MiB per buffer. The plan splits large
  parameters across buckets and optionally combines adjacent gradients.
  Buckets containing a single parameter slice use that storage directly.
  Otherwise a packing kernel reads up to 16 adjacent slices per launch.
  A second grouped kernel blends received slices into each local gradient.
  Both streams fuse the multiply by the first shard's weight into the
  final addition to keep replicas bitwise equal for unequal shard sizes.
  `pack=False` disables combining small parameters. Each replica holds one
  receive buffer and at most one gather buffer. `device_bytes()` reports
  requested scratch across both replicas, `staged_bytes()` counts retained
  host storage, `transfer_bytes()` counts useful bytes in both directions
  per reduction and `exchanges()` counts the synchronous exchanges.
- Staging retains at most 6 MiB of pinned memory per direction, even for
  16 MiB device buckets. Flywheel rotates through three slots of up to
  2 MiB each. Larger transfers reuse these slots. The regression test
  sends 8 MiB plus 12 bytes in a single exchange, checks the entire
  weighted result on both streams and checks the retained allocation.
  Peer transfers need no pinned memory.

## Build and validate

The example uses Flywheel's typed `LinkMethod` API. The launcher defaults
to `../../flywheel/src` and the io_uring submodule in that checkout.
Set `FLYWHEEL_SRC` and `IO_URING_SRC` to use separate checkouts. Both
paths name import roots. The second dependency is needed to package
Flywheel even though gradient exchange reads no files and needs no
kernel support for io_uring.

The two-GPU checks on Quadro RTX 4000 used Flywheel
`96dceb74c4bb92eb86e1da1aa7457e1dfbd48bf7` and io_uring
`64aeba92f33736d1ce8621c4b3fd2396398df231`. Automatic and staged
exchange passed. MAX rejected forced peer access on that pair.

```bash
export FLYWHEEL_SRC="$PWD/../../flywheel/src"
export IO_URING_SRC="$PWD/../../io_uring"
pixi run --locked test-gradient-pair 0 staged
pixi run --locked test-gradient-package 0 staged
# With two devices
for method in auto peer staged
do
    pixi run --locked test-gradient-pair 1 "$method"
    pixi run --locked test-jepa-pair "$method"
done
pixi run --locked test-gradient-package 1 peer
pixi run --locked build-data-parallel
```

[Checks](../tests/test_gradient_pair.mojo) cover matching parameters,
storage aliases, empty tensors, tiny and misaligned buckets, missing and
replaced gradients, oversized counts, fixed-address graph replay and
convergence. A 3 + 5 split matches an eight-example regression with
SGD for 50 steps and AdamW for 120 steps within 2e-5 at each step.
Replicas agreed exactly in both tests. Staging passed on an RTX 5090
with two contexts. Peer, staged and automatic modes passed on two H200s.
The isolated precompiled consumer passed on both hosts.

The [JEPA check](../tests/test_jepa_pair.mojo) splits three images into
shards of one and two. The local means are weighted by image count, since
all images have the same number of targets. The two replicas must agree
exactly on gradients, AdamW moments, student parameters and momentum
encoder weights. Each is also compared to a single full-query batch
(`atol=2e-5`, `rtol=2e-4`). Each reduction exchanged 93,312 bytes
across both directions.

On two H200 NVLs on GPULab cluster 11, two steps with different inputs
and two fixed target blocks passed with automatic, peer and staged
transport. Automatic selected peer transfer.

On two RTX PRO 4500 Blackwell GPUs on cluster 104, the extended check
passed with automatic and explicit staging. We tested two quadrants
and six strips per image. With six strips the predictor shares context
projections. After two steps with fixed masks, two more steps redraw
the targets. Consuming the same random stream in shard order must
match a single draw for all three images, including every target ID.
Automatic transport used pinned host staging on this pair.

For a loss that depends on the entire batch, see the
[LeJEPA example](lejepa.md#two-gpu-training). It combines statistics
before differentiating and uses the same gradient exchange afterwards.

On GPULab cluster 5, two RTX 4090s passed the gradient, image and
LeJEPA tests at `e6e978a`. Automatic transport used pinned host staging.
The image test included the six-strip redraw. The LeJEPA test compared
feature and moment exchange on a split of two samples and three samples.
Compute Sanitizer 2025.3.1.0 reported zero errors for all nine runs
below. All three full leak checks reported zero bytes with the
[MAX pool disabled](reproduce.md).

```bash
pixi run --locked test-gradient-pair -- 1 auto
pixi run --locked test-jepa-pair -- auto
pixi run --locked test-lejepa-pair -- auto
for target in gradient jepa lejepa
do
    args=(auto)
    if [[ $target == gradient ]]; then args=(1 auto); fi
    for tool in memcheck synccheck initcheck
    do
        flags=()
        if [[ $tool == memcheck ]]; then flags=(--leak-check full); fi
        MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 compute-sanitizer \
            --tool "$tool" --error-exitcode 21 "${flags[@]}" \
            "build/test-$target-pair" "${args[@]}"
    done
done
```

For a larger [JEPA comparison](jepa_pair.mojo), use the same import roots
and run the following commands on a pair of CUDA GPUs.

```bash
pixi run --locked bench-jepa-pair -- auto 14 5 0
build/jepa-pair peer 32 8 16
build/jepa-pair staged 32 8 16
build/jepa-pair auto 14 8 0 768
```

Arguments select the transport, even patch-grid side, global batch and
steps per window. Zero steps runs only the two verification updates.
An optional final argument sets the encoder width, a multiple of 64
that defaults to 128. The output includes that field when supplied.
At width 768 the FP32 gradients span two 16 MiB buckets per replica.
The benchmark uses the [same draws and masks](jepa_steps.mojo) on one GPU
and on two shards. It compares predictions, targets, the weighted mean loss,
gradients, weights, moments and the frozen teacher. The two replicas must
match exactly. The global batch allows the same FP32 tolerances as the tests.
Timing rotates between one GPU (variant 0) and both (variant 1) for seven
windows after warmup. Each step includes replay, any exchange, AdamW and
the teacher update. Times are synchronized wall microseconds per global step.

### Sweep and validate both models

The [pair runner](run_pair.py) runs three trials of each of the 12 image
shapes or 20 [LeJEPA](lejepa.md#scaling-after-fusion) combinations below.
It alternates the shape order, checks both verification updates and
requires seven windows per variant per trial. Each row reports the
actual transport, median and p95 in µs for one and two GPUs, the ratio
of medians and the largest reported absolute difference. `gradient_bytes`
and `loss_bytes` count traffic per step in both directions together.
The last four columns give the gradient exchange count, gradient scratch
on both GPUs and retained pinned storage for gradients and loss messages.

```sh
pixi run --locked bench-jepa-pair -- auto 14 5 0
pixi run --locked bench-lejepa-pair -- auto moments 5 11 0
python3 -S benchmarks/run_pair.py build/images.csv.gz
python3 -S benchmarks/run_pair.py build/sketches.csv.gz --model lejepa
python3 -S benchmarks/run_pair.py build/crops.csv.gz --model lejepa-crops
python3 -S benchmarks/run_pair.py benchmarks/results/blackwell-jepa-pair-tiled.csv.gz --report
python3 -S benchmarks/run_pair.py benchmarks/results/blackwell-lejepa-fused-pair.csv.gz --report
```

Use `--method peer` or `--method staged` to require one transport.
Pass `--binaries` followed by multiple builds of the same benchmark to
rotate their order within each shape. The older H200 NVL archive below
uses a separate table format.

`--model lejepa-crops` uses the same binary and grids as `lejepa`.
All views of an image go to the same shard. With eight views each
loss message grows by a factor of four while the parameters and
gradient volume stay fixed. The reader checks the message size against
the [two exchange formulas](lejepa.md#two-gpu-training) for both models.

Use `--batch-sweep` to increase the work between gradient exchanges.
The image run tests widths 128, 384 and 768 at batches 8, 16, 32, 64
and 128 for 196 patches, stopping at 64 images for 576 patches. The
LeJEPA run compares both messages at batches 512, 1,024, 2,048 and
4,096 for 64 and 1,024 directions. Each sweep requires the same
gradient volume, exchange count and buffer sizes across all batch
sizes for a given build and width or message. LeJEPA's separate
loss message can change size.

```sh
python3 -S benchmarks/run_pair.py build/images-large.csv.gz --batch-sweep --reps 4
python3 -S benchmarks/run_pair.py build/sketches-large.csv.gz --model lejepa --batch-sweep
python3 -S benchmarks/run_pair.py build/images-large.csv.gz --report --batch-sweep
python3 -S benchmarks/run_pair.py build/sketches-large.csv.gz --report --batch-sweep
```

## Image prediction on two H200 NVLs

The [raw windows](results/h200-pair.csv.gz) cover seven splits on GPULab
cluster 11 with the Flywheel and io_uring revisions above. The host was an
EPYC 9275F. The GPUs had an NV6 link and driver 580.196.11. The process used
logical CPUs 33 and 81. Use Mojo 1.3.0 and MAX 26.8.0 with the package at
`977183d` to reproduce this run.

Each cell is **median / p95 µs** over 21 windows of 24 updates, from three
processes. The one-GPU column comes from the same processes as the peer
column. The last column divides the single-GPU median by the peer median.
The inputs, masks, initial weights and number of updates stay fixed.

| Patches | Images per GPU | One GPU | Two, peer | Two, staged | Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 4 + 4 | 309 / 310 | 338 / 339 | 363 / 363 | 0.92× |
| 196 | 2 + 3 | 396 / 396 | 412 / 412 | 436 / 437 | 0.96× |
| 196 | 4 + 4 | 464 / 465 | 428 / 429 | 453 / 455 | 1.08× |
| 576 | 4 + 4 | 798 / 801 | 635 / 637 | 660 / 661 | 1.26× |
| 1,024 | 4 + 4 | 1,158 / 1,160 | 861 / 864 | 885 / 887 | 1.34× |
| 2,304 | 4 + 4 | 3,257 / 3,266 | 1,992 / 1,999 | 2,016 / 2,020 | 1.63× |
| 1,024 | 8 + 8 | 1,757 / 1,760 | 1,203 / 1,207 | 1,226 / 1,229 | 1.46× |

With eight images at 64 patches, splitting the batch cost 28 µs. At
1,024 patches it saved 297 µs. Each exchange moved 1,491,456 useful bytes
across the two directions and reserved 2,982,912 bytes on device. Staging
added 1,491,456 pinned host bytes and 23–25 µs per step. Across the 42
verification runs the largest absolute difference from a joint batch was
`1.20e-6` rounded up. Both replica states stayed bitwise equal.

```bash
for method in peer staged
do
    for shape in '8 8' '14 8' '24 8' '32 8' '48 8' '32 16' '14 5'
    do
        set -- $shape
        for trial in 1 2 3
        do
            taskset -c 33,81 build/jepa-pair "$method" "$1" "$2" 24
        done
    done
done
```

## Image prediction across PCIe on Blackwell

[Raw windows and checks](results/blackwell-jepa-pair.csv.gz)

GPULab cluster 104, two RTX PRO 4500 Blackwell cards, driver 615.71.09,
Xeon w5-3535X, logical CPUs 16 and 36. Mojo 1.3.0 and MAX 26.8.0 built
the benchmark from `3ee6b78`. MAX reported peer access unavailable on
this pair, so automatic transport used pinned host staging throughout.

Each cell is **median / p95 µs** across 21 synchronized windows. Run
`taskset -c 16,36 build/jepa-pair auto SIDE BATCH 10 WIDTH` three
times per shape, reversing shape order on trial two. Each process
alternates one and two GPUs. The archive prefixes each benchmark line
with trial and executable name.

| Width | Patches | Images per GPU | One GPU | Two, staged | Speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 4 + 4 | 215 / 216 | 259 / 261 | 0.83× |
| 128 | 196 | 2 + 3 | 305 / 306 | 326 / 328 | 0.94× |
| 128 | 196 | 4 + 4 | 405 / 406 | 355 / 357 | 1.14× |
| 128 | 576 | 4 + 4 | 722 / 725 | 536 / 537 | 1.35× |
| 128 | 1,024 | 4 + 4 | 1,413 / 1,477 | 919 / 940 | 1.54× |
| 128 | 2,304 | 4 + 4 | 4,580 / 4,613 | 2,511 / 2,523 | 1.82× |
| 384 | 64 | 4 + 4 | 517 / 518 | 595 / 597 | 0.87× |
| 384 | 196 | 4 + 4 | 1,394 / 1,449 | 1,058 / 1,071 | 1.32× |
| 384 | 576 | 4 + 4 | 2,786 / 2,810 | 1,762 / 1,774 | 1.58× |
| 768 | 64 | 4 + 4 | 1,347 / 1,349 | 1,854 / 1,885 | 0.73× |
| 768 | 196 | 4 + 4 | 3,770 / 3,792 | 3,244 / 3,261 | 1.16× |
| 768 | 576 | 4 + 4 | 6,930 / 7,112 | 4,792 / 4,864 | 1.45× |

With eight images, one GPU won at 64 patches and two GPUs won at
196 and 576 patches for all widths. Moving from 128 to 384 and 768
channels increased the gradient payload from 1,491,456 to 13,125,120
and 52,202,496 bytes per step. The largest case required two exchanges,
64 MiB total device scratch and 32 MiB of pinned memory. All 72 checked
updates passed with exact replica agreement and a maximum difference
of `2.75e-6` rounded up from the unsplit computation.

### Wider attention tiles on the same pair

[Raw windows and checks](results/blackwell-jepa-pair-tiled.csv.gz)

We repeated all 12 shapes at `757a7a9` on the same devices, with
the same affinity, staging path and number of repetitions. The
[new attention schedule](jepa.md#rtx-pro-4500-blackwell) reduced
the 2,304-patch step from 4.58 to 4.05 ms on one device and from
2.51 to 2.27 ms on two. The crossover with eight images stayed
between 64 and 196 patches. With five images, staging and the
uneven split still cost more than the parallel work saved.

| Width | Patches | Images per GPU | One GPU, µs median / p95 | Two, staged, µs median / p95 | Speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 4 + 4 | 215 / 216 | 261 / 262 | 0.83× |
| 128 | 196 | 2 + 3 | 304 / 304 | 327 / 328 | 0.93× |
| 128 | 196 | 4 + 4 | 404 / 405 | 355 / 356 | 1.14× |
| 128 | 576 | 4 + 4 | 689 / 692 | 503 / 505 | 1.37× |
| 128 | 1,024 | 4 + 4 | 1,298 / 1,358 | 857 / 878 | 1.51× |
| 128 | 2,304 | 4 + 4 | 4,046 / 4,073 | 2,266 / 2,280 | 1.79× |
| 384 | 64 | 4 + 4 | 515 / 517 | 595 / 597 | 0.87× |
| 384 | 196 | 4 + 4 | 1,391 / 1,443 | 1,056 / 1,069 | 1.32× |
| 384 | 576 | 4 + 4 | 2,697 / 2,720 | 1,736 / 1,746 | 1.55× |
| 768 | 64 | 4 + 4 | 1,343 / 1,346 | 1,852 / 1,866 | 0.73× |
| 768 | 196 | 4 + 4 | 3,752 / 3,775 | 3,243 / 3,254 | 1.16× |
| 768 | 576 | 4 + 4 | 6,814 / 7,005 | 4,711 / 4,803 | 1.45× |

The 72 update comparisons kept both replica states bitwise equal.
The maximum absolute difference from a full batch was below `3.09e-6`.
The isolated gradient package consumer and the unequal local batch
tests for both image objectives also passed.

A [repeat at `86e73a9`](results/blackwell-image-pair-repeat.csv.gz)
used another GPULab allocation with the same GPU model, pinned staging
and 12 updates per window. The pair won five of 12 medians. At width
128 and batch eight, the 64-patch median rose from 211 to 280 µs while
the 2,304-patch median fell from 3,959 to 2,262 µs. All 72 checked
updates kept the replicas bitwise equal and the largest difference
from the unsplit run was below `2.99e-6`.

## Earlier H200 SXM measurements

The original measurements used Flywheel from mojopps at
`dfb2d21b98f6e03573038ce3ac531d41ce790a30`.
Cluster 201, two H200 SXM devices on NVLink, one Xeon Platinum 8480C
host, driver 580.178.04, Linux x86-64, Mojo 1.3.0 and MAX 26.8.0.
The benchmark binary was 4,232,176 bytes and took 20.86 s to build
at -O3 with 2,932,456 KiB peak compiler RSS. Its peer graph run and
ELF imports showed no suspect compute libraries under the mojopps
loader and symbol audit. This check can miss hidden static code.

### Message packing

The transfer microbenchmark reuses resident gradients. The final
check validates every element against the mean of the two seeds. Timings include
two directions, stream drains, gradient validation and blending.
Values are median µs per reduction ± sample SD across seven rotated
blocks following four warm-up calls per variant. Throughput counts both
directions once each.

| Parameters × elements | Peer separate | Peer packed | Staged separate | Staged packed |
|---|---:|---:|---:|---:|
| 16 × 1,024 | 433.78 ± 1.33 | 173.53 ± 1.67 | 504.73 ± 2.31 | 180.05 ± 1.56 |
| 128 × 1,024 | 3472.72 ± 3.86 | 1171.23 ± 26.49 | 4015.08 ± 4.74 | 1198.21 ± 3.56 |
| 1 × 4,194,304 | 118.84 ± 0.37 | 118.85 ± 0.22 | 715.43 ± 0.98 | 723.77 ± 0.91 |
| 16 × 262,144 | 536.01 ± 0.85 | 259.05 ± 5.30 | 1185.18 ± 1.51 | 859.12 ± 2.51 |
| 128 × 32,768 | 3560.79 ± 26.48 | 1219.01 ± 7.29 | 4683.84 ± 6.39 | 1811.46 ± 8.93 |
| 4 × 4,194,304 | 476.98 ± 0.75 | 473.57 ± 1.05 | 2847.21 ± 2.66 | 2894.35 ± 3.55 |
| 17 × 1,048,577 | 943.26 ± 13.64 | 773.93 ± 3.18 | 3433.60 ± 2.66 | 3402.88 ± 4.19 |

For a single 16 MiB gradient the two variants use identical paths.
Effective peer reduction reached 282 GB/s, versus about 47 GB/s with
staging. NVLink data counters advanced by the expected 7,180,648,448
bytes per direction per device within 1 KiB in the peer run, and zero
in the staged control. Packing amortizes transfer fences for small
gradients but still issues local copies and kernels per slice.

### Complete training steps

Two dense width × width FP32 layers with bias and one ReLU reconstruct
a resident seeded input with mean squared error. The batch divides in
half exactly. Each timed step includes forward, loss, reverse pass, gradient
exchange on the pair, SGD at 0.1 and completion. Replayed graphs record
the forward and reverse passes once. Optimizer and exchange remain eager.
Inputs, initialization and graph creation are outside the measured
blocks. The controls rotate among one full batch, one half batch and
two simultaneous half batches. Each receives four warm-up updates and
seven measured blocks of the same length. Every paired run reduced loss.
The largest final absolute weight discrepancy from the corresponding
full batch was 3.80e-7 across 36 trials. Final weights matched exactly
between replicas.

Median µs per step ± sample SD, packed graph mode. Efficiencies use the
peer run's matched controls. Strong efficiency is full time divided
by twice paired time. Weak efficiency is half time divided by paired time.

| Rows × width | Full | Half | Peer pair | Staged pair | Strong | Weak |
|---|---:|---:|---:|---:|---:|---:|
| 64 × 129 | 51.12 ± 0.00 | 46.80 ± 0.00 | 111.38 ± 0.81 | 119.79 ± 0.83 | 22.9% | 42.0% |
| 512 × 256 | 63.71 ± 0.03 | 54.64 ± 0.01 | 117.65 ± 1.38 | 139.89 ± 1.44 | 27.1% | 46.4% |
| 4,096 × 512 | 342.90 ± 0.45 | 218.18 ± 0.66 | 291.48 ± 0.43 | 367.04 ± 0.80 | 58.8% | 74.9% |
| 1,024 × 1,024 | 356.49 ± 0.22 | 212.91 ± 0.26 | 327.63 ± 0.60 | 638.11 ± 1.02 | 54.4% | 65.0% |
| 8,192 × 1,024 | 2244.05 ± 2.73 | 1151.27 ± 1.42 | 1266.56 ± 6.99 | 1574.99 ± 1.46 | 88.6% | 90.9% |
| 8,192 × 2,048 | 8501.13 ± 11.98 | 4296.12 ± 4.16 | 4593.71 ± 16.00 | 5832.42 ± 15.78 | 92.5% | 93.5% |

With 8,192 × 2,048, eager full and peer times were 8513.94 ± 7.92
and 4642.71 ± 13.68 µs. Disabling packing barely changed the replayed
pair (4591.40 ± 16.23 µs). At 64 × 129 it went from 111.38 to
169.22 ± 0.90 µs. Prefer one GPU for small batches. These measurements
apply to a fixed dense FP32 problem, with no distributed data loader,
random layers or batch normalization.

### Reproduce

```bash
set -euo pipefail
export FLYWHEEL_SRC="$PWD/../../flywheel/src"
export IO_URING_SRC="$PWD/../../io_uring"
pixi run --locked build-data-parallel
run_trial() {
    taskset -c 56-71 build/data-parallel 1 "$@"
}
for policy in peer staged
do
    for shape in '16 1024 64' '128 1024 16' '1 4194304 30' '16 262144 30' \
        '128 32768 12' '4 4194304 8' '17 1048577 6'
    do
        set -- $shape
        run_trial "$policy" gradients "$1" "$2" "$3" 1
    done
    for shape in '64 129 100' '512 256 64' '4096 512 24' \
        '1024 1024 16' '8192 1024 8' '8192 2048 4'
    do
        set -- $shape
        for mode in eager graph
        do
            run_trial "$policy" "$mode" "$1" "$2" "$3" 1
            if [[ $policy == peer ]]; then
                run_trial "$policy" "$mode" "$1" "$2" "$3" 0
            fi
        done
    done
done
```

Adjust the process affinity to the allocation. Each CSV line starts
with a record type followed by second ordinal, policy, mode, parameter
count or global rows, width, repetitions and packing flag. Gradient
mode always runs both packing choices. The remaining columns are

- `time` gives variant, block and µs per step. Variants 0, 1 and 2 mean
  full, half and pair. In gradient mode 0 and 1 mean separate and packed.
- `buffers` gives label, peer flag, exchanges, useful payload, reserved
  device scratch and pinned host bytes.
- `loss` gives original, final full and final paired losses and maximum
  absolute weight error.

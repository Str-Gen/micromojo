# Streaming RGB into JEPA

[Mojo benchmark](jepa_stream.mojo) · [Raw windows](results/a100-stream.csv.gz) ·
[Resident image model](jepa.md#image-prediction)

The input is a headerless file of interleaved unsigned RGB bytes in
image, row, column, channel order. Each image is `4 * side` pixels on
both axes. The file must contain at least one complete batch and no
partial batches. Use a small file that also fits in GPU memory for the
resident control.

Both paths start from the same sequence of bytes. A kernel maps each
byte to `value / 128 - 1` and writes it into the recording's FP32 patch
buffer. Each thread moves four bytes of a 4×4 patch. This combines
normalization and patch extraction without a separate FP32 image tensor.
The resident control slices an existing device buffer. The streamed
run uses Flywheel's `FileWindows.for_each` on the same execution stream
as the model. A read can contain multiple batches. Each batch still
gets its own forward pass or complete optimizer update.

Before timing, the program compares every decoded window with host
normalization and the ordinary `patchify` operator. It checks sequential
offsets and full coverage every pass. Two identical models process
the two input paths. Their final patches and outputs must match exactly
after warmup and again after the seven timed passes. Training also
checks targets, loss, gradients, both AdamW moments, all updated model
parameters and the frozen teacher. A short final window is valid if
it contains only whole batches.

For a disk-backed comparison with loose files and indexed shards, see
[JEPA batches](jepa-batches.md). It uses the same decode kernel, training
step and exact model checks, and generates its own fixtures in Mojo.

## Run

Use the [same Flywheel and io_uring checkouts as the replica test](data_parallel.md#build-and-validate).
The locked environment needs no extra packages. The two directories
are passed to Mojo with `-I`. For example, from the checkout root on
a GPU worker with both siblings available, create temporary test data
and compile once. NumPy is only used to generate these files.

```bash
export FLYWHEEL_SRC=$PWD/../../flywheel/src
export IO_URING_SRC=$PWD/../../io_uring
rgb=$(mktemp -d /dev/shm/rgb.XXXXXXXX)
python - "$rgb" <<'PY'
from pathlib import Path
import sys
import numpy as np
rng = np.random.default_rng(378)
for side in (8, 14, 24, 32, 48):
    shape = (16, 4, side * 4, side * 4, 3)
    rng.integers(0, 256, size=shape, dtype=np.uint8).tofile(Path(sys.argv[1]) / f"{side}.rgb")
PY
pixi run --locked bench-jepa-stream -- "$rgb/14.rgb" 14 4 auto 1
```

The arguments after the filename are grid side, images per batch,
read method, batches per window and optional encoder width. Width
defaults to 128 and must be a positive multiple of 64. The first
output line reports the actual read method, transfer kind and, when
specified, width. Each timing line contains mode,
batch, patch count, steps per pass, input source, window and µs per step.
Use `auto` to allow a fallback when the container blocks io_uring.
Adjust CPU affinity to the worker before repeating the sweep.

Append `--redraw` after the width to add a third mode, `train-redraw`.
This times the [mask sampler](../examples/jepa.mojo) between decoding
each new batch and replaying the training graph. The two paths have
separate random streams with identical seeds. Each image gets a square
target in its top half and another in its bottom half, each covering
one quarter of the grid. The fixed-mask training run still uses opposite
quadrants. Both runs keep the same target count and graph shapes.

```bash
for order in '8 14 24 32 48' '48 32 24 14 8' '24 32 48 8 14'
do
    for side in $order
    do
        for method in auto mmap
        do
            for count in 1 8
            do
                taskset -c 43,91 build/jepa-stream "$rgb/$side.rgb" "$side" 4 "$method" "$count"
            done
        done
    done
done
```

The [sweep runner](run_jepa_stream.py) generates the same fixtures
in a temporary directory, checks that each process verified the requested
configuration and saves every paired window. It also checks for
missing, duplicate or nonfinite measurements. To test a short final
read, use `--steps 11 --groups 1 4`. Adjust the device and CPU IDs to
the allocation.

```bash
export CUDA_VISIBLE_DEVICES=1
taskset -c 17,37 python benchmarks/run_jepa_stream.py build/rgb.csv.gz --scratch /dev/shm
taskset -c 17,37 python benchmarks/run_jepa_stream.py build/wide-rgb.csv.gz \
    --scratch /dev/shm --sides 8 14 24 --widths 384 768
taskset -c 17,37 python benchmarks/run_jepa_stream.py build/redraw.csv.gz \
    --scratch /dev/shm --sides 8 14 24 --widths 128 384 --groups 8 --redraw
python3 -S benchmarks/run_jepa_stream.py --report benchmarks/results/a100-stream.csv.gz
```

## GPULab A100 PCIe

The [A100 worker](a100.md) had no mounted project storage. The files
were on tmpfs, between 192 KiB and 6.75 MiB. These results cover warm
file access, upload, patch extraction and model execution. They say
nothing about disk throughput, compressed image decoding or augmentation.
Explicit `uring` was unavailable. The automatic path chose `pread` with
pinned transfers. The mapped path used pageable transfers.

The model used `d5e6454` and ran at batch four, width 128. Each process
alternated resident and streamed order. The table shows the geometric
mean of streamed / resident median times over five patch counts, with
21 windows of 16 distinct batches for each measurement.

| Method | Batches per window | Encoder | Training |
|---|---:|---:|---:|
| pread | 1 | 1.139× | 1.027× |
| pread | 8 | 1.079× | 1.022× |
| mmap | 1 | 1.069× | 1.017× |
| mmap | 8 | 1.079× | 1.018× |

Larger reads helped the small inputs most. At 196 patches, reading
eight batches at once reduced the pread encoder median from 99.72 to
86.90 µs. At 2,304 patches it rose from 1,369.81 to 1,414.88 µs.
The single-window mmap encoder took 1,364.52 µs there, against a
1,310.91 µs resident control. Model execution dominated training
throughout this sweep.

## GPULab RTX PRO 4500 Blackwell

[Width 128](results/blackwell-stream.csv.gz) · [Widths 384 and 768](results/blackwell-stream-wide.csv.gz)

The commands above use GPU 1 and CPUs 17 and 37 on the
[Blackwell worker](blackwell.md) with the harness at `c59b74f`.
Files were on tmpfs with 16 batches of four images per pass. The
automatic method again selected pinned pread. Explicit io_uring
reported unavailable. The table shows geometric means of
**streamed / resident median time**. The first pair of columns uses
five image sizes. The wider models use 64, 196 and 576 patches.

| Method | Batches per read | 128 encoder | 128 train | 384 encoder | 384 train | 768 encoder | 768 train |
|---|---:|---:|---:|---:|---:|---:|---:|
| pread | 1 | 1.087× | 1.020× | 1.028× | 1.015× | 1.016× | 1.011× |
| pread | 8 | 1.068× | 1.021× | 1.018× | 1.008× | 1.007× | 1.008× |
| mmap | 1 | 1.056× | 1.012× | 1.009× | 1.014× | 1.008× | 1.008× |
| mmap | 8 | 1.054× | 1.013× | 1.012× | 1.011× | 1.006× | 1.009× |

At width 128 and 64 patches, grouping eight batches moved the pread
encoder from 38.38 to 34.17 µs. Its p95 went from 38.98 to 34.47 µs.
At 196 patches the median went from 57.98 to 54.03 µs. The 768-wide
training step with 576 patches took 4,083.78 µs with grouped pread
and 4,078.48 µs with resident input. Computation dominated every
training size in this warm-file test.

All 132 processes checked patch order and matched the corresponding
resident state through the last update. A separate 11-batch input
with groups of four passed with both pread and mmap, including its
three-batch tail. An incomplete image batch and a width of 65 both
raised errors.

### Redrawing both rectangles before every training step

[Widths 128 and 384](results/blackwell-stream-masks.csv.gz) · [Width 768](results/blackwell-stream-masks-wide.csv.gz)

With the sampler and harness at `beccb00`, we repeated the 64, 196
and 576 patch cases with groups of eight batches. The smaller two
widths used GPU 1 and CPUs 17 and 37 as in the `--redraw` command
above. Width 768 used GPU 0 and CPUs 16 and 36 with `--widths 768`.
All 54 processes matched the resident control through 128 updates
per model, including the last set of target IDs and the optimizer and
teacher states. Each median uses 21 synchronized windows.

| Width | Input | Redrawn / fixed training time, streamed | Streamed / resident training time, redrawn |
|---:|---|---:|---:|
| 128 | pinned pread | 1.0125× | 1.0146× |
| 384 | pinned pread | 1.0045× | 1.0026× |
| 768 | pinned pread | 1.0010× | 1.0053× |
| 128 | pageable mmap | 1.0094× | 1.0016× |
| 384 | pageable mmap | 1.0036× | 1.0023× |
| 768 | pageable mmap | 1.0001× | 1.0040× |

Across all nine shapes with changing masks, grouped pread added 0.75%
and mmap 0.26% to resident training time by geometric mean. At width
128 and 196 patches, the pinned read took 274.63 µs per step including
training, compared with 270.46 µs using resident bytes. At 768 and
576 patches the two times were 4,000.42 and 3,990.67 µs. The same
16 batches were already warm in tmpfs. Cold storage, compression and
large-dataset throughput remain unmeasured.

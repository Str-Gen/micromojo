# JEPA training from local files

Use the locked Linux GPU environment and Flywheel `0e3bea1` with its
pinned io_uring 0.3.0 submodule. The default paths assume the two checkouts
used by [the replica examples](data_parallel.md#build-and-validate).
Set `FLYWHEEL_SRC` to Flywheel's `src` directory to use a different checkout.
The core MicroMojo package does not import either transport.
See the measurements for [one GPU](jepa-batch-results.md) and
[two physical GPUs](jepa-pair-results.md) for the comparisons with
resident training.

## One device

Run from the MicroMojo checkout. The first run checks a short tail on
tmpfs. The other runs create disposable files under `build`. Check the
mount and free space there before interpreting disk measurements.

```bash
mkdir -p build
df -hT build /dev/shm
pixi run --locked bench-jepa-batches -- /dev/shm 8 4 64 11 4 2 warm auto
build/jepa-batches build 8 4 64 2048 1 5 cold auto
build/jepa-batches build 14 4 128 2048 16 5 cold auto
build/jepa-batches build 24 4 384 512 8 5 cold auto
build/jepa-batches build 14 4 128 2048 16 3 cold auto --profile
```

Arguments are directory, even patch-grid side, global batch, encoder
width (multiple of 64), steps per pass, steps per read, timed passes,
`warm` or `cold`, and `auto`, `pread`, `uring`, `direct` or `mmap`. Repeat the
same command with each required method. Direct single-file windows
must be page aligned. Each layout holds `steps * batch * side² * 48`
RGB bytes. Allow room for all three layouts, filesystem block rounding
and one inode per loose file. The program limits a layout to 65,536
images and 512 MiB. A device-resident control holds the full input.

The generator writes identical NHWC bytes to one file, one file per image
and four interleaved shards. The index recovers the original global image
order. FileWindows reads the single file in groups. BatchReader and
BatchFeed use their default budgets unless the requested group needs more
than 8 MiB. The harness stores the finite sample plans for identical
replays. The reader processes bounded groups. It can hint the next
files before writing to a free slot.

Every transferred byte, sample boundary and source range is checked
before timing. The fused GPU decoder is compared with host normalization
and ordinary patchify across the whole input, in bounded chunks. Training
redraws masks with identical independent RNGs. The same initialization,
graphs and update count are used for resident and streamed paths. Each
pass, including warmup, checks RNG state, masks, patches, targets,
predictions, loss, gradients, both AdamW moments, parameters and frozen
teacher exactly. See [the single-file control](jepa-stream.md).

### Compile against precompiled readers

Run these commands in a clean checkout with the same environment
variables as above. The two `mojo build` commands look up Flywheel and
io_uring in `build/reader-lib`. The model still builds from source.

```bash
mkdir -p build/reader-lib
src=${FLYWHEEL_SRC:-../../flywheel/src}
uring=${IO_URING_SRC:-"$src/../deps/io_uring"}
pixi run --locked mojo precompile "$uring/io_uring" -o build/reader-lib/io_uring.mojoc
pixi run --locked mojo precompile -I build/reader-lib "$src/flywheel" -o build/reader-lib/flywheel.mojoc
pixi run --locked mojo build -O3 -I build/reader-lib -I . -I examples benchmarks/jepa_batches.mojo -o build/batches-pkg
pixi run --locked mojo build -O3 -I build/reader-lib -I . -I examples benchmarks/jepa_batch_pair.mojo -o build/pair-pkg
build/batches-pkg build 8 4 64 37 4 2 cold auto
build/pair-pkg build 8 5 64 37 2 cold auto --same-device --profile
```

Both short runs above use one GPU. Expect 111 updates per model.

## Two devices

These commands use distinct GPUs. The first is a tail check on
tmpfs. The last two request eviction of the generated files.

```bash
pixi run --locked bench-jepa-batch-pair -- /dev/shm 8 5 64 37 2 warm auto --profile
build/jepa-batch-pair /dev/shm 14 8 128 512 5 warm auto
build/jepa-batch-pair build 14 8 128 512 5 cold auto
build/jepa-batch-pair build 14 8 128 512 3 cold auto --profile
```

Here the pass count immediately follows the step count. Select GPUs 0 and
1 by default. Append `--same-device` for two contexts with staged gradient
exchange on GPU 0. This checks scheduling only. The pair uses fixed
opposite-quadrant masks at global batch positions, as in `jepa_pair`.
Replica A gets the first floor(batch / 2) images, B gets the rest.
Each uses the same indices for the resident and streamed controls.
GradientPair averages the two local means weighted by their image counts.
Each replica must match its own resident training run exactly, and
updated parameters must also agree across replicas.

The two devices share one reader. Two alternating one-slot feeds per
device hold at most one current and one upcoming group. Both callbacks
remain live while each step decodes its own slices. After launching the
graphs, prepare the next inputs while backward runs, before waiting for
the gradient exchange. Each replica also passes its following request
slice to `prepare`. If Linux refused the ring, Flywheel can hint that
replica's next loose files without another slot. The timed preparation
includes the hint. Indexed shards keep their ordinary read policy.
Grouping changes only I/O. The default groups
whole steps up to eight images and 8 MiB per side, with a minimum of
one step. A batch of eight gives each GPU four images per step. This
leaves two backward passes per group to prepare the next inputs, one
for each GPU. Larger groups can make a single preparation outlast
the computation. Use `--group=1` for one optimizer step per read.

## Reading the results

A warmup precedes alternating resident and streamed passes. Elapsed time
in nanoseconds includes the final drain. Throughput counts global images
per second. The required input rate is resident images/s times
`side² * 48` bytes. Setup, generation, cache eviction and validation are
outside the timer. Cold passes release retained mappings and any
single window holding the full file, fsync and request eviction of only
these fixtures. Reopening those readers counts as setup. Check the
per-pass Linux `read_bytes` delta. It may include
readahead, block rounding and worker accounting. A tmpfs or network
mount is unsuitable for a local disk claim.

On one GPU the wait percentiles measure time to enter each callback,
including slot backpressure. Resident input has a single callback.
Submit percentiles include host dispatch and any wait since the last
step. CPU microseconds are process time. For the pair, a and b measure
each host preparation, including I/O overlapped by GPU work. Pair step
times include exchange and host dispatch. All percentiles are p50, p95
and p99 in ns. Use enough observations before interpreting a tail.

The final columns separate startup and drain costs using the same host
timestamps. `first_wait_ns` measures pass start to the first callback.
`a_first_ns` and `b_first_ns` give the two initial preparation durations
on the pair, zero for resident input. `first_submit_ns` or `first_step_ns`
includes these waits and the first update submission. `drain_ns` runs
from the last submission through the return of the synchronized loop.
The host can enter a callback before the GPU has finished the upload.
For single-file input the `feed` line reports whether the last scan used
a separate upload stream.

Run `--profile` separately. It adds two one-thread device timestamps per
step, read back after the drain. The two-device variant prints A then B.
Step intervals run from one end stamp to the next. The gap between an end
and the following start includes transfer dependencies, scheduling and
the probes themselves. Compare with resident gaps on the same device.
No cross-device clock subtraction or added per-step host fence is needed.

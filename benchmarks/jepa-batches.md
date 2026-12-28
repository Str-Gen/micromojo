# JEPA training from local files

Use the locked Linux GPU environment and Flywheel `053d368` with its pinned
io_uring 0.3.0 submodule. The default paths assume the two sibling checkouts
used by [the replica examples](data_parallel.md#build-and-validate).
Set `FLYWHEEL_SRC` to Flywheel's `src` directory to use a different checkout.
The core MicroMojo package does not import either transport.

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
`warm` or `cold`, and `auto`, `pread`, `uring` or `direct`. Repeat the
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
replays. The reader needs only the current group.

Every transferred byte, sample boundary and source range is checked
before timing. The fused GPU decoder is compared with host normalization
and ordinary patchify across the whole input, in bounded chunks. Training
redraws masks with identical independent RNGs. The same initialization,
graphs and update count are used for resident and streamed paths. Each
pass, including warmup, checks RNG state, masks, patches, targets,
predictions, loss, gradients, both AdamW moments, parameters and frozen
teacher exactly. See [the single-file control](jepa-stream.md).

## Reading the results

A warmup precedes alternating resident and streamed passes. Elapsed time
in nanoseconds includes the final drain. Throughput counts global images
per second. The required input rate is resident images/s times
`side² * 48` bytes. Setup, generation, cache eviction and validation are
outside the timer. Cold passes fsync and request eviction of only these
fixtures. Check the per-pass Linux `read_bytes` delta. It may include
readahead, block rounding and worker accounting. A tmpfs or network
mount is unsuitable for a local disk claim.

On one GPU the wait percentiles measure time to enter each callback,
including slot backpressure. Resident input has a single callback.
Submit percentiles include host dispatch and any wait since the last
step. CPU microseconds are process time. All percentiles are p50, p95
and p99 in ns. Use enough observations before interpreting a tail.

Run `--profile` separately. It adds two one-thread device timestamps per
step, read back after the drain.
Step intervals run from one end stamp to the next. The gap between an end
and the following start includes transfer dependencies, scheduling and
the probes themselves. Compare with resident gaps on the same device.
No cross-device clock subtraction or added per-step host fence is needed.

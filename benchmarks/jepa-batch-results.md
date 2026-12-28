# JEPA input measurements

Can the reader feed the next optimizer step while the GPU is busy?
For the 14 × 14 model, the sustained single-GPU test on machine A needs
about 142 MB/s of RGB. The reader delivered 15,125 images/s from
loose files and 14,978 from four indexed shards, both within 1% of
their resident controls. The short 8 × 8 step needs less bandwidth
but leaves much less time to open files and wait for individual reads.

Use the [benchmark commands and description](jepa-batches.md) to
repeat these tests. The single-device runs use MicroMojo `21b908a`,
Flywheel `afb5f12`, io_uring `64aeba9` and Mojo 1.3.0 (`421b1046`).
The [two-device results](#two-physical-devices) give separate revisions
for those runs.

- [One GPU on local storage](#disk-backed-training-on-one-gpu)
- [Effect of grouping](#grouping) and [when to request the next files](#when-to-request-the-next-files)
- [Host waits](#host-wait-and-step-distributions) and [device gaps](#device-time-and-gaps)
- [Two GPUs on worker storage](#two-physical-devices)

## What was compared

A single file uses FileWindows. Loose images and indexed shards use
BatchReader and BatchFeed. The resident run includes decoding the same
RGB bytes from device memory. Every case fits the **entire** input on the
device. Each stream has its own matching resident model. The two sides
alternate first position between passes and take the same number of
optimizer steps. Dataset creation, validation and eviction run outside
the timed passes. Timing includes decoding, masks on one GPU, the forward
and backward passes, AdamW and a final drain. The replica runs also
include gradient exchange.

Each layout passed the full byte and patch checks before timing. The
checks after each pass compare final inputs, masks, outputs including
loss, parameter gradients, optimizer moments, parameters and frozen
teacher with the resident control. No tolerances were used in these
comparisons. Different devices or different update counts can produce
different results.

### Machines

| Host | Compute | Fixture storage |
| --- | --- | --- |
| A | Threadripper PRO 9955WX and RTX 5080 | P510 NVMe, ext3 |
| B | A second 9955WX and RTX 5080 | Separate P510 NVMe, ext3 |
| Ryzen | Ryzen 9 5950X and RTX 5090 | 970 EVO NVMe, encrypted btrfs with compression |

### Work per pass on one GPU

| Grid side | Encoder width | Batch | Steps | Steps per read | Useful MB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 64 | 4 | 2,048 | 1 | 25.17 |
| 14 | 128 | 4 | 2,048 | 16 | 77.07 |
| 24 | 384 | 4 | 512 | 8 | 56.62 |

## Disk-backed training on one GPU

Each rate is the median **images/s** across five measured passes after
one warmup. IQR is the interquartile range of the streamed rate. Share
is the ratio to that run's resident rate. Small excursions above 100%
reflect run variation. The fastest explicit rate is the best median of
four separate runs requesting pread, buffered io_uring, direct I/O or
mmap. Explicit share compares the fastest method with its own interleaved
resident control. Auto / best compares the two streamed rates directly.
Clocks may vary between runs.

Need is resident images/s × grid side² × 48 in decimal MB/s.
Read reports the median change in Linux `read_bytes` in MB per streamed
pass after requesting eviction. Page and block rounding, readahead and
accounting for kernel workers can change this number. For example, 8,192
loose files with 3,072 bytes each can require 33.55 MB at 4 KiB per file.
Auto chose shows the last reported method. It can change within a pass.
The loose and indexed BatchFeed runs on one GPU used a separate upload
stream for pinned transfers. FileWindows submitted on the consumer stream.

| Host, grid, input | Auto chose | Auto | Resident | Share | IQR | Need MB/s | Read MB | Best explicit | Explicit share | Auto / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 8 single | uring | 20,619 | 21,545 | 95.70% | 40 | 66.2 | 25.17 | 21,218 mmap | 98.83% | 97.2% |
| A 8 loose | pread | 21,398 | 21,548 | 99.31% | 8 | 66.2 | 33.55 | 21,395 uring | 99.42% | 100.0% |
| A 8 indexed | uring | 21,319 | 21,595 | 98.72% | 41 | 66.3 | 25.17 | 21,268 pread | 98.39% | 100.2% |
| A 14 single | uring | 15,006 | 15,189 | 98.79% | 3 | 142.9 | 77.07 | 15,044 direct | 99.06% | 99.8% |
| A 14 loose | direct | 15,118 | 15,134 | 99.90% | 2 | 142.4 | 79.69 | 15,121 direct | 99.91% | 100.0% |
| A 14 indexed | direct | 15,084 | 15,142 | 99.62% | 8 | 142.5 | 80.74 | 15,080 direct | 99.59% | 100.0% |
| A 24 single | uring | 3,020 | 3,037 | 99.44% | 2 | 84.0 | 56.62 | 3,019 pread | 99.40% | 100.0% |
| A 24 loose | direct | 3,037 | 3,034 | 100.13% | 2 | 83.9 | 56.62 | 3,036 pread | 99.84% | 100.0% |
| A 24 indexed | direct | 3,037 | 3,044 | 99.75% | 4 | 84.2 | 56.62 | 3,027 pread | 99.98% | 100.3% |
| B 8 single | uring | 20,781 | 21,714 | 95.70% | 6 | 66.7 | 25.17 | 21,462 mmap | 98.88% | 96.8% |
| B 8 loose | pread | 21,484 | 21,712 | 98.95% | 3 | 66.7 | 33.55 | 21,467 direct | 98.89% | 100.1% |
| B 8 indexed | uring | 21,459 | 21,708 | 98.86% | 6 | 66.7 | 25.17 | 21,460 direct | 98.85% | 100.0% |
| B 14 single | uring | 15,149 | 15,324 | 98.86% | 4 | 144.2 | 77.07 | 15,182 direct | 99.15% | 99.8% |
| B 14 loose | direct | 15,240 | 15,254 | 99.90% | 1 | 143.5 | 79.69 | 15,240 uring | 99.91% | 100.0% |
| B 14 indexed | direct | 15,210 | 15,263 | 99.65% | 13 | 143.6 | 80.74 | 15,213 pread | 99.67% | 100.0% |
| B 24 single | uring | 3,056 | 3,070 | 99.54% | 4 | 84.9 | 56.62 | 3,049 direct | 99.75% | 100.2% |
| B 24 loose | direct | 3,077 | 3,071 | 100.19% | 1 | 84.9 | 56.62 | 3,068 direct | 100.26% | 100.3% |
| B 24 indexed | direct | 3,059 | 3,057 | 100.06% | 5 | 84.5 | 56.62 | 3,057 direct | 100.07% | 100.1% |
| Ryzen 8 single | uring | 20,415 | 22,127 | 92.26% | 404 | 68.0 | 25.17 | 21,467 mmap | 96.47% | 95.1% |
| Ryzen 8 loose | pread | 21,969 | 21,939 | 100.14% | 301 | 67.4 | 33.55 | 20,924 uring | 95.34% | 105.0% |
| Ryzen 8 indexed | pread | 21,126 | 22,146 | 95.39% | 788 | 68.0 | 25.17 | 21,715 pread | 98.93% | 97.3% |
| Ryzen 14 single | uring | 15,516 | 15,957 | 97.24% | 316 | 150.1 | 77.07 | 15,727 direct | 98.92% | 98.7% |
| Ryzen 14 loose | direct | 15,804 | 15,880 | 99.52% | 498 | 149.4 | 100.66 | 15,732 direct | 99.45% | 100.5% |
| Ryzen 14 indexed | uring | 15,574 | 15,972 | 97.51% | 359 | 150.3 | 77.07 | 15,854 direct | 99.20% | 98.2% |
| Ryzen 24 single | uring | 4,236 | 4,239 | 99.92% | 117 | 117.2 | 56.62 | 4,314 pread | 102.02% | 98.2% |
| Ryzen 24 loose | direct | 4,310 | 4,348 | 99.14% | 99 | 120.2 | 58.72 | 4,342 uring | 100.40% | 99.3% |
| Ryzen 24 indexed | pread | 4,193 | 4,342 | 96.57% | 80 | 120.0 | 56.62 | 4,350 direct | 100.35% | 96.4% |

### Sustained run on A

Each pass of 12,288 updates covers 49,152 images, 462.42 MB of RGB,
with the 14 × 14 model. The three timed passes and warmup give 49,152
updates **per model**. Every input path finished with loss 0.17962202.
Wait includes host backpressure once the two slots fill.

```sh
build/jepa-batches build 14 4 128 12288 16 3 cold auto
```

| Input | Auto | Resident | Share | IQR | Need MB/s | Read MB | Wait µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 14,957 | 15,149 | 98.73% | 1 | 142.5 | 462.42 | 4121 / 4131 / 4139 |
| loose | 15,125 | 15,021 | 100.69% | 1 | 141.3 | 478.15 | 4079 / 4178 / 4196 |
| indexed | 14,978 | 15,027 | 99.68% | 6 | 141.4 | 484.44 | 4121 / 4277 / 4337 |

### Grouping

One optimizer step and one disk read are independent units. For
example, to change just the group size in the short test, run

```sh
build/jepa-batches build 8 4 64 2048 8 5 cold auto
build/jepa-batches build 14 4 128 2048 1 5 cold auto
```

| Host, grid, input | Steps/read | Auto / resident | Share | Wait µs |
| --- | ---: | ---: | ---: | ---: |
| A 8 single | 8 | 21,333 / 21,452 | 99.44% | 1420.3 / 1423.7 / 1428.5 |
| A 8 loose | 8 | 21,414 / 21,454 | 99.81% | 1419.1 / 1420.3 / 1420.7 |
| A 8 indexed | 8 | 21,409 / 21,465 | 99.74% | 1418.6 / 1472.1 / 1475.2 |
| A 14 single | 1 | 14,578 / 15,139 | 96.30% | 265.7 / 267.3 / 267.7 |
| A 14 loose | 1 | 15,091 / 15,099 | 99.95% | 253.5 / 277.8 / 283.1 |
| A 14 indexed | 1 | 15,023 / 15,024 | 99.99% | 252.2 / 296.0 / 302.6 |
| B 8 single | 8 | 21,530 / 21,686 | 99.28% | 1404.0 / 1410.2 / 1417.3 |
| B 8 loose | 8 | 21,647 / 21,689 | 99.81% | 1398.7 / 1407.5 / 1408.1 |
| B 8 indexed | 8 | 21,605 / 21,674 | 99.68% | 1405.8 / 1462.5 / 1465.1 |
| B 14 single | 1 | 14,875 / 15,301 | 97.22% | 257.4 / 265.4 / 266.9 |
| B 14 loose | 1 | 15,254 / 15,255 | 99.99% | 251.6 / 275.5 / 279.5 |
| B 14 indexed | 1 | 15,232 / 15,194 | 100.25% | 249.3 / 295.1 / 299.7 |
| Ryzen 8 single | 8 | 21,748 / 22,118 | 98.33% | 1328.3 / 1540.0 / 1615.4 |
| Ryzen 8 loose | 8 | 21,797 / 21,815 | 99.92% | 1320.3 / 1550.0 / 1649.8 |
| Ryzen 8 indexed | 8 | 21,222 / 21,793 | 97.38% | 1324.9 / 1586.9 / 1674.7 |
| Ryzen 14 single | 1 | 14,965 / 15,811 | 94.65% | 239.7 / 312.5 / 487.3 |
| Ryzen 14 loose | 1 | 14,737 / 15,935 | 92.48% | 239.0 / 343.1 / 538.4 |
| Ryzen 14 indexed | 1 | 15,695 / 15,829 | 99.15% | 234.4 / 244.2 / 437.6 |

With one step per read, the single file on Ryzen reached 20,415 images/s
against 22,127 resident. The best individual method, mmap, reached
21,467. In the separate device profile, the single-file p99 gap was
160.3 µs, versus 0.6 µs resident and 2.2 µs for loose images. This
leaves room to improve small FileWindows transfers. With eight steps
per read, the single file reached 21,748 images/s against 22,118
resident (98.33%). This also delays the first callback until eight
steps of input are ready. Each optimizer update still uses four images.

### When to request the next files

On Ryzen the short step left about 179 µs for a group of four loose
images. The resident run needed only 69 MB/s. Waiting for the previous
upload to release the host slot before asking the kernel for the next
files still left the GPU idle. The feed can request those pages earlier
without writing to the busy slot. For a known sequence of whole files
it can also advise the next group, within the same depth and file limits.

We isolated that change with three rotations of the three schedules,
five measured cold passes per block, on the 8 × 8 grid with one step per
read. Each streamed pass read 33.55 MB for 25.17 MB of useful RGB.
The wait columns show the medians of the 15 per-pass percentiles.

| When the feed advises the kernel | Images/s | Resident | Wait p50 / p95 / p99 µs |
| --- | ---: | ---: | ---: |
| After the slot wait (`665545f`) | 20,734 | 22,345 | 162.5 / 214.1 / 261.8 |
| Before the wait, current group only | 21,441 | 22,335 | 166.0 / 198.3 / 251.6 |
| Before the wait, including one following group | 21,918 | 22,339 | 165.6 / 169.7 / 196.2 |

The median wait changed little. The slower steps improved. In a separate
three-pass profile the median p99 gap between device steps fell from
79.8 to 1.9 µs between the first and last schedules. This particular test
isolates the loose path. Its rates are independent of the full sweep
above.

### Host wait and step distributions

These use the original group sizes of 1, 16 and 8 steps. Wait runs from
the preceding host submission to entry in the callback. A full pipeline
can spend nearly a whole group waiting for a slot. Host step includes that wait in the
first submission of the group. Δ is the signed time per step relative
to resident, derived from the two fully drained rates. CPU is process
time in core equivalents. Setup is the original reader and transfer setup.

All distribution cells are medians of per-pass p50 / p95 / p99, in µs.
For groups with fewer than 100 observations per pass we omit p99.
This also applies to the preparation times for the two replicas below.

| Host, grid, input | Setup ms | Wait µs | Host step µs | Δ µs | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 8 single | 0.23 | 184 / 197 / 200 | 194 / 207 / 211 | +8.3 | 1.00 |
| A 8 loose | 2.70 | 181 / 181 / 181 | 190 / 191 / 191 | +1.3 | 1.00 |
| A 8 indexed | 2.44 | 181 / 182 / 230 | 190 / 191 / 240 | +2.4 | 1.00 |
| A 14 single | 0.43 | 4106 / 4116 / 4117 | 10 / 4108 / 4125 | +3.2 | 1.03 |
| A 14 loose | 2.55 | 4075 / 4178 / 4192 | 9 / 4071 / 4099 | +0.3 | 0.96 |
| A 14 indexed | 2.30 | 4087 / 4137 / 4149 | 9 / 4061 / 4128 | +1.0 | 0.90 |
| A 24 single | 0.42 | 10508 / 10517 | 10 / 10521 / 10527 | +7.4 | 1.02 |
| A 24 loose | 2.40 | 10455 / 10521 | 9 / 10475 / 10513 | -1.7 | 0.98 |
| A 24 indexed | 2.23 | 10456 / 10487 | 9 / 10471 / 10491 | +3.3 | 0.98 |
| B 8 single | 0.23 | 182 / 197 / 197 | 192 / 207 / 208 | +8.3 | 1.00 |
| B 8 loose | 2.86 | 178 / 181 / 181 | 188 / 191 / 191 | +2.0 | 1.00 |
| B 8 indexed | 2.60 | 179 / 182 / 229 | 189 / 191 / 239 | +2.1 | 1.00 |
| B 14 single | 0.43 | 4064 / 4078 / 4079 | 10 / 4067 / 4080 | +3.0 | 1.03 |
| B 14 loose | 2.82 | 4041 / 4134 / 4155 | 9 / 4036 / 4066 | +0.3 | 0.96 |
| B 14 indexed | 2.52 | 4044 / 4101 / 4116 | 9 / 4028 / 4095 | +0.9 | 0.90 |
| B 24 single | 0.41 | 10392 / 10405 | 10 / 10404 / 10411 | +6.0 | 1.02 |
| B 24 loose | 2.92 | 10313 / 10388 | 9 / 10340 / 10386 | -2.5 | 0.98 |
| B 24 indexed | 2.50 | 10387 / 10414 | 9 / 10401 / 10422 | -0.8 | 0.98 |
| Ryzen 8 single | 0.22 | 170 / 180 / 388 | 185 / 196 / 403 | +15.2 | 0.96 |
| Ryzen 8 loose | 5.39 | 165 / 170 / 198 | 182 / 190 / 219 | -0.2 | 0.96 |
| Ryzen 8 indexed | 4.80 | 167 / 169 / 378 | 181 / 186 / 391 | +8.7 | 0.96 |
| Ryzen 14 single | 0.62 | 3785 / 4255 / 4335 | 14 / 3790 / 3826 | +7.1 | 1.01 |
| Ryzen 14 loose | 5.40 | 3765 / 4356 / 4529 | 13 / 3669 / 4003 | +1.2 | 0.94 |
| Ryzen 14 indexed | 4.64 | 3736 / 4336 / 5120 | 13 / 3740 / 3961 | +6.4 | 0.97 |
| Ryzen 24 single | 0.78 | 7163 / 8010 | 14 / 7190 / 7782 | +0.7 | 0.98 |
| Ryzen 24 loose | 5.19 | 7163 / 8054 | 13 / 7228 / 7826 | +8.0 | 0.91 |
| Ryzen 24 indexed | 4.96 | 7188 / 8221 | 13 / 7213 / 8169 | +32.7 | 0.97 |

### Device time and gaps

These are separate three-pass profile runs with the same inputs.
The device step is the interval between consecutive step completions.
Gap is from the preceding end stamp to the next start, including
transfer dependencies, host launch delays and the probes themselves.
Compare to the corresponding resident gap. The difference is a measure
of exposed delay, with no attempt to attribute all of it to storage.

| Host, grid, input | Step | Resident step | Gap | Resident gap |
| --- | ---: | ---: | ---: | ---: |
| A 8 single | 194.6 / 200.7 / 200.8 | 188.4 / 188.5 / 188.5 | 8.1 / 12.8 / 12.9 | 0.6 / 0.7 / 0.7 |
| A 8 loose | 188.4 / 188.5 / 189.4 | 188.4 / 188.5 / 189.4 | 1.7 / 1.8 / 1.8 | 0.6 / 0.7 / 0.7 |
| A 8 indexed | 188.4 / 188.5 / 189.4 | 188.4 / 188.5 / 188.5 | 1.8 / 1.8 / 1.8 | 0.6 / 0.7 / 0.7 |
| A 14 single | 264.3 / 291.0 / 300.1 | 264.1 / 264.3 / 266.1 | 0.6 / 26.3 / 34.5 | 0.6 / 0.7 / 0.7 |
| A 14 loose | 264.2 / 266.1 / 275.3 | 264.2 / 266.2 / 267.1 | 0.6 / 1.0 / 6.3 | 0.6 / 0.7 / 0.7 |
| A 14 indexed | 264.2 / 266.2 / 275.3 | 266.2 / 266.3 / 268.3 | 0.6 / 1.0 / 6.4 | 0.6 / 0.7 / 0.7 |
| A 24 single | 1324.3 / 1366.3 / 1371.9 | 1322.5 / 1326.1 / 1327.4 | 1.1 / 39.2 / 45.6 | 1.0 / 1.1 / 1.2 |
| A 24 loose | 1321.7 / 1325.9 / 1328.1 | 1322.0 / 1325.1 / 1326.4 | 1.1 / 3.0 / 3.5 | 1.0 / 1.1 / 1.2 |
| A 24 indexed | 1325.4 / 1329.8 / 1332.2 | 1324.8 / 1328.7 / 1330.3 | 1.1 / 2.6 / 3.3 | 1.0 / 1.1 / 1.2 |
| B 8 single | 192.5 / 194.6 / 196.6 | 186.4 / 186.5 / 187.4 | 8.1 / 8.8 / 10.8 | 0.6 / 0.6 / 0.7 |
| B 8 loose | 186.4 / 186.4 / 187.4 | 186.4 / 186.4 / 186.5 | 1.8 / 1.8 / 1.8 | 0.6 / 0.6 / 0.7 |
| B 8 indexed | 186.4 / 186.5 / 187.4 | 186.4 / 186.4 / 186.5 | 1.8 / 1.8 / 1.9 | 0.6 / 0.6 / 0.7 |
| B 14 single | 262.2 / 290.7 / 298.0 | 262.0 / 262.2 / 263.0 | 0.6 / 26.4 / 34.7 | 0.6 / 0.6 / 0.6 |
| B 14 loose | 262.1 / 263.2 / 265.3 | 262.1 / 263.2 / 264.2 | 0.6 / 1.0 / 1.0 | 0.6 / 0.6 / 0.6 |
| B 14 indexed | 262.1 / 263.2 / 266.3 | 264.1 / 264.3 / 265.1 | 0.6 / 1.0 / 1.0 | 0.6 / 0.6 / 0.6 |
| B 24 single | 1311.9 / 1351.9 / 1356.6 | 1310.6 / 1313.5 / 1314.1 | 1.1 / 38.0 / 45.6 | 1.0 / 1.1 / 1.2 |
| B 24 loose | 1309.6 / 1313.8 / 1315.1 | 1312.0 / 1314.7 / 1315.8 | 1.1 / 1.6 / 2.1 | 1.0 / 1.1 / 1.2 |
| B 24 indexed | 1310.2 / 1313.1 / 1314.7 | 1307.8 / 1310.7 / 1311.6 | 1.0 / 1.9 / 2.1 | 1.0 / 1.1 / 1.2 |
| Ryzen 8 single | 188.4 / 192.5 / 341.1 | 180.2 / 181.2 / 181.3 | 8.8 / 12.9 / 160.3 | 0.6 / 0.6 / 0.6 |
| Ryzen 8 loose | 180.2 / 180.3 / 452.3 | 181.8 / 182.3 / 337.4 | 1.8 / 1.9 / 2.2 | 0.6 / 0.6 / 0.6 |
| Ryzen 8 indexed | 180.2 / 180.3 / 181.3 | 180.3 / 181.3 / 370.0 | 1.8 / 1.9 / 1.9 | 0.6 / 0.6 / 0.6 |
| Ryzen 14 single | 249.9 / 285.6 / 289.7 | 249.9 / 250.9 / 469.5 | 0.6 / 35.4 / 38.1 | 0.6 / 0.6 / 0.6 |
| Ryzen 14 loose | 249.9 / 252.9 / 515.1 | 249.9 / 250.0 / 511.6 | 0.6 / 1.5 / 1.6 | 0.6 / 0.6 / 0.6 |
| Ryzen 14 indexed | 249.9 / 253.0 / 555.6 | 249.9 / 250.9 / 520.6 | 0.6 / 1.5 / 1.6 | 0.6 / 0.6 / 0.6 |
| Ryzen 24 single | 908.9 / 958.2 / 1235.9 | 908.6 / 1240.6 / 1298.1 | 1.0 / 45.8 / 47.7 | 1.0 / 1.1 / 1.3 |
| Ryzen 24 loose | 908.2 / 1237.0 / 1293.3 | 906.0 / 1159.7 / 1264.1 | 1.0 / 2.5 / 4.8 | 1.0 / 1.1 / 1.2 |
| Ryzen 24 indexed | 909.5 / 1250.7 / 1299.8 | 908.0 / 1161.0 / 1286.3 | 1.0 / 2.7 / 3.2 | 1.0 / 1.1 / 1.2 |

In an earlier 14 × 14 test on A with four steps per read, ordering a
second upload stream with events reduced the indexed p95 gap from
20.16 to 3.02 µs. The streamed rate rose from 14,907 to 15,090 images/s
against 15,142 resident. Even the slower single-GPU link in these tests
moved 27.8 GB/s from registered memory in a bulk copy. A 142 MB/s
stream uses about 0.5% of that rate. Individual copy and launch
latencies, the cost of file opens and when the CPU can start the next
group matter more here than peak link bandwidth.

## Two physical devices

Two GPULab allocations used eight CPU threads and 32 GiB of RAM
each. Both had distinct devices with host-staged gradient exchange.
Neither exercised a peer link. Kernel io_uring setup returned EPERM.
Auto used pread with bounded read-ahead on cold scattered inputs.
Requiring a queue reported the failure.

The 4500 runs used two RTX PRO 4500 Blackwell cards, Flywheel `0e4da1f`
and MicroMojo `21b908a`. The A100 runs used two A100 80 GB PCIe cards
and the earlier `08692aa` / `0ce1a80` pair. All used io_uring `64aeba9`.
The 4500 package rows use both precompiled Mojo packages on the worker.
Both physical pairs predate Flywheel `afb5f12`. Only the one-GPU runs,
including the two-context controls below, cover the later read-ahead
change. The replica code uses `prepare` for one group at a time.

Each GPU checks its own disjoint input bytes against global positions
and matches its resident replica after weighted gradient averaging.
Both replicas also agree on updated parameters. A separate 37-step
global batch of five exercised the uneven split of two and three
images with a short last group. Both sides matched through 111 updates
including warmup.

The 8 × 8 test uses a global batch of four for 1,024 steps. The
14 × 14 and 24 × 24 tests use eight images for 512 and 192 steps.
**2×** repeats the 14 × 14 test at 1,024 steps. On the 4500 we read four steps
at a time on the small grid and two on the larger grids. G8 and the earlier
A100 throughput tests use eight steps per read. All rates count images across
both devices.

```sh
build/jepa-batch-pair build 8 4 64 1024 5 cold auto
build/jepa-batch-pair build 14 8 128 512 5 cold auto
build/jepa-batch-pair build 14 8 128 512 5 cold auto --group=8
build/jepa-batch-pair /dev/shm 14 8 128 512 5 warm auto
build/jepa-batch-pair build 24 8 384 192 5 cold auto
build/jepa-batch-pair build 14 8 128 1024 5 cold auto
build/jepa-batch-pair build 14 8 128 512 3 cold auto --profile
```

### Evicted worker files

These are five measured passes on **overlay storage** with process
storage counters. The backing device was not independently identified.
Only the single-GPU tests above establish local NVMe performance.

| Device, grid, input | Auto | Resident | Share | IQR | Need MB/s | Read MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4500 14 loose | 24,065 | 24,401 | 98.62% | 190 | 229.6 | 50.33 |
| 4500 14 indexed | 24,150 | 24,371 | 99.09% | 53 | 229.3 | 38.54 |
| 4500 8 loose | 16,108 | 16,329 | 98.65% | 18 | 50.2 | 16.78 |
| 4500 8 indexed | 16,133 | 16,365 | 98.58% | 17 | 50.3 | 12.58 |
| 4500 24 loose | 4,750 | 4,729 | 100.46% | 4 | 130.7 | 44.04 |
| 4500 24 indexed | 4,726 | 4,704 | 100.46% | 24 | 130.0 | 42.47 |
| 4500 14 loose 2× | 23,688 | 24,221 | 97.80% | 67 | 227.9 | 100.66 |
| 4500 14 indexed 2× | 24,073 | 24,213 | 99.42% | 62 | 227.8 | 77.07 |
| A100 14 loose | 11,103 | 11,241 | 98.77% | 116 | 105.8 | 50.33 |
| A100 14 indexed | 11,181 | 11,264 | 99.26% | 6 | 106.0 | 38.54 |
| 4500 pkg 14 loose G2 | 23,832 | 24,420 | 97.59% | 52 | 229.7 | 50.33 |
| 4500 pkg 14 indexed G2 | 24,087 | 24,326 | 99.02% | 10 | 228.9 | 38.54 |
| 4500 pkg 14 loose G8 | 22,895 | 24,353 | 94.02% | 172 | 229.1 | 50.33 |
| 4500 pkg 14 indexed G8 | 23,867 | 24,347 | 98.03% | 43 | 229.1 | 38.54 |

On the 4500, preparing too large a read during backward can delay
the exchange. In the 24 × 24 trial, a preparation took about 3.17 ms
against a step budget near 1.68 ms. Limiting the default to eight
images per replica per group brought typical preparation below 0.1 ms.
The package rows above compare group sizes of two and eight for the
14 × 14 model on the same worker.

### Cached worker files

These 14 × 14 controls used tmpfs. The disk counter stayed at zero.

| Device, grid, input | Auto / resident | Share | Read MB |
| --- | ---: | ---: | ---: |
| 4500 14 loose | 24,139 / 24,333 | 99.20% | 0.00 |
| 4500 14 indexed | 24,134 / 24,331 | 99.19% | 0.00 |
| A100 14 loose | 11,262 / 11,198 | 100.57% | 0.00 |
| A100 14 indexed | 11,317 / 11,239 | 100.69% | 0.00 |

### Explicit controls on the 4500

The entries give aggregate images/s. A dash means the method was not
timed. The available methods in this container exclude queued reads.

| Grid, input, cache | Auto | pread | mmap |
| --- | ---: | ---: | ---: |
| 4500 14 loose cold | 24,065 | 23,463 | 22,793 |
| 4500 14 indexed cold | 24,150 | 24,098 | 23,997 |
| 4500 14 loose warm | 24,139 | 24,092 | 24,118 |
| 4500 14 indexed warm | 24,134 | 24,093 | 24,042 |
| 4500 8 loose cold | 16,108 | 15,857 | — |
| 4500 8 indexed cold | 16,133 | 16,125 | — |
| 4500 24 loose cold | 4,750 | 4,722 | — |
| 4500 24 indexed cold | 4,726 | 4,702 | — |

### Replica stalls

Preparation times include any storage wait that could run while the
previous group was executing. The host step includes the exchange and
optimizer launches. Each device profile uses the GPU’s own clock. All times are µs.

| Device, grid, input | Host step | Prep 0 | Prep 1 |
| --- | ---: | ---: | ---: |
| 4500 14 loose | 330.5 / 336.3 / 391.3 | 58.6 / 69.9 / 298.3 | 58.5 / 71.9 / 170.0 |
| 4500 14 indexed | 330.4 / 335.1 / 336.5 | 8.4 / 85.7 / 92.8 | 9.8 / 79.4 / 88.1 |
| 4500 8 loose | 246.4 / 254.6 / 260.1 | 37.7 / 46.0 / 117.6 | 37.7 / 44.1 / 92.1 |
| 4500 8 indexed | 246.0 / 253.6 / 256.0 | 4.0 / 32.6 / 33.8 | 3.9 / 31.7 / 34.8 |
| 4500 24 loose | 1685.7 / 1707.7 / 1715.4 | 96.4 / 323.8 | 93.6 / 276.1 |
| 4500 24 indexed | 1691.6 / 1714.0 / 1719.7 | 23.5 / 118.4 | 23.7 / 114.6 |
| 4500 14 loose 2× | 333.4 / 353.6 / 423.6 | 64.7 / 270.3 / 335.9 | 63.9 / 154.1 / 306.5 |
| 4500 14 indexed 2× | 332.1 / 336.6 / 339.2 | 8.7 / 108.1 / 113.1 | 10.0 / 103.6 / 111.9 |
| A100 14 loose | 710.6 / 754.2 / 801.3 | 487.5 / 533.8 | 477.9 / 512.3 |
| A100 14 indexed | 710.8 / 743.1 / 748.8 | 323.2 / 364.0 | 232.5 / 267.8 |
| 4500 pkg 14 loose G2 | 331.5 / 366.4 / 403.3 | 60.1 / 296.5 / 308.9 | 59.4 / 236.9 / 295.9 |
| 4500 pkg 14 indexed G2 | 331.6 / 336.2 / 339.6 | 8.7 / 88.8 / 94.0 | 9.9 / 79.6 / 89.3 |
| 4500 pkg 14 loose G8 | 328.5 / 411.0 / 864.5 | 258.1 / 740.5 | 235.8 / 636.2 |
| 4500 pkg 14 indexed G8 | 328.5 / 344.2 / 348.0 | 105.4 / 193.7 | 39.9 / 121.2 |

| Device, grid, input, rank | Step | Resident step | Gap | Resident gap |
| --- | ---: | ---: | ---: | ---: |
| 4500 14 loose 0 | 337.4 / 343.9 / 393.3 | 334.6 / 337.2 / 339.4 | 7.9 / 10.3 / 10.9 | 3.6 / 4.8 / 5.0 |
| 4500 14 loose 1 | 337.2 / 343.9 / 393.8 | 334.6 / 337.3 / 340.4 | 11.0 / 14.0 / 15.4 | 6.9 / 8.5 / 8.7 |
| 4500 14 indexed 0 | 337.0 / 341.7 / 344.2 | 335.0 / 337.4 / 340.0 | 5.2 / 10.1 / 10.4 | 3.6 / 4.8 / 4.9 |
| 4500 14 indexed 1 | 337.0 / 341.5 / 344.7 | 335.0 / 337.7 / 340.5 | 9.2 / 13.6 / 14.4 | 7.0 / 8.5 / 8.7 |
| 4500 8 loose 0 | 251.9 / 259.5 / 264.2 | 250.7 / 252.8 / 255.5 | 3.5 / 10.4 / 12.1 | 3.3 / 3.6 / 4.0 |
| 4500 8 loose 1 | 252.0 / 259.8 / 264.4 | 250.7 / 252.9 / 255.8 | 7.6 / 14.4 / 15.9 | 7.4 / 7.7 / 8.0 |
| 4500 8 indexed 0 | 252.6 / 259.2 / 261.4 | 251.0 / 254.5 / 256.1 | 3.4 / 10.0 / 11.0 | 3.3 / 3.7 / 4.6 |
| 4500 8 indexed 1 | 252.6 / 259.1 / 261.4 | 251.0 / 254.6 / 256.1 | 7.5 / 13.9 / 14.7 | 7.4 / 7.8 / 8.3 |
| 4500 24 loose 0 | 1697.8 / 1718.6 / 1721.2 | 1705.4 / 1710.4 / 1712.6 | 1.4 / 17.8 / 20.8 | 1.1 / 1.2 / 1.3 |
| 4500 24 loose 1 | 1698.0 / 1718.8 / 1721.0 | 1705.4 / 1710.3 / 1712.7 | 1.2 / 18.6 / 19.3 | 1.1 / 1.2 / 1.2 |
| 4500 24 indexed 0 | 1700.5 / 1719.6 / 1728.3 | 1712.6 / 1718.0 / 1720.0 | 1.3 / 16.7 / 18.0 | 1.1 / 1.2 / 1.3 |
| 4500 24 indexed 1 | 1700.8 / 1719.3 / 1726.6 | 1712.8 / 1717.6 / 1721.0 | 1.4 / 18.8 / 25.5 | 1.1 / 1.2 / 1.2 |
| A100 14 loose 0 | 722.9 / 771.1 / 825.3 | 724.0 / 730.1 / 738.3 | 6.1 / 50.2 / 53.2 | 6.1 / 15.4 / 16.4 |
| A100 14 loose 1 | 724.0 / 769.0 / 830.5 | 724.0 / 732.2 / 737.3 | 19.5 / 53.2 / 55.3 | 18.4 / 20.5 / 21.5 |
| A100 14 indexed 0 | 722.9 / 745.5 / 750.6 | 724.0 / 727.0 / 738.3 | 6.1 / 48.1 / 50.2 | 6.1 / 15.4 / 16.4 |
| A100 14 indexed 1 | 724.0 / 744.4 / 750.6 | 724.0 / 731.1 / 737.3 | 19.5 / 47.1 / 49.2 | 18.4 / 20.5 / 21.5 |

### Two contexts on one GPU

These 14 × 14, global batch eight tests use one physical GPU per host,
with five measured cold passes of 512 steps and a separate three-pass
profile. They check the host schedule and staged exchange locally.

| Host, input | Auto / resident | Share | Prep 0 µs | Prep 1 µs | Gap p95 GPU contexts 0 / 1 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| A loose | 18,822 / 18,909 | 99.54% | 131.6 / 134.7 / 135.8 | 130.9 / 133.6 / 135.4 | 11.2 / 11.9 |
| A indexed | 18,804 / 18,866 | 99.67% | 116.4 / 150.9 / 159.1 | 118.6 / 152.4 / 158.3 | 11.3 / 11.4 |
| B loose | 18,940 / 19,052 | 99.41% | 131.2 / 136.9 / 138.9 | 130.9 / 136.9 / 138.0 | 11.3 / 11.6 |
| B indexed | 18,973 / 19,077 | 99.46% | 117.5 / 151.3 / 159.4 | 119.0 / 156.1 / 159.4 | 11.1 / 11.4 |
| Ryzen loose | 16,953 / 17,964 | 94.37% | 194.6 / 251.6 / 377.4 | 194.5 / 249.8 / 378.3 | 15.9 / 19.4 |
| Ryzen indexed | 17,182 / 17,882 | 96.09% | 8.1 / 18.0 / 418.3 | 7.7 / 9.4 / 13.7 | 14.7 / 17.3 |

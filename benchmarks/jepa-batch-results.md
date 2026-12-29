# JEPA input measurements

On an RTX 5080, the sustained 14 × 14 training run used roughly
142 MB/s of RGB. Loose files delivered **15,123 images/s** and four
indexed shards **14,980 images/s**. Both rates were within 1% of
training on the same bytes already in device memory. The shorter
8 × 8 step needs less bandwidth but gives the reader much less time
to get the next batch ready.

Use the [benchmark commands](jepa-batches.md) to reproduce the runs.
We measured MicroMojo `60f0197` with Flywheel `0e3bea1`, io_uring
`64aeba9` (v0.3.0), Mojo 1.3.0 (`421b1046`) and MAX 26.8.0. The
experiments below use Linux machines with local NVMe storage.
See [two physical GPUs](jepa-pair-results.md) for the separate
container runs, including their different storage and I/O limits.

- [Disk-backed training](#disk-backed-training-on-one-gpu) and
  [sustained runs on all three GPUs](#sustained-runs-on-all-three-gpus)
- [Memory and descriptors](#memory-and-descriptors)
- [Grouping](#grouping) and [the short training step](#short-steps-and-cold-starts)
- [Host waits](#host-wait-and-step-distributions) and
  [device gaps](#device-time-and-gaps)
- [Precompiled readers](#precompiled-readers) and
  [two contexts on one GPU](#two-contexts-on-one-gpu)

## What was compared

A single file uses `FileWindows`. Loose files and indexed shards use
`BatchReader` and `BatchFeed`. Each layout has a separate resident
control with the **full input** in device memory. Both models decode
identical RGB bytes in the same order. They start from the same
weights and use identical masks and optimizer updates. The two
models alternate which runs first on each pass.

The timer covers input delivery, decoding, mask draws, forward and
backward passes, AdamW and the final drain. Fixture construction,
verification, eviction and reader construction are outside that
timer. The benchmark checks the bytes, boundaries and decoded patches
before timing. Each pass ends with exact comparisons of final input,
masks, outputs including loss, gradients, optimizer moments, parameters
and the frozen teacher. There is no tolerance in these checks.

Each GPU ran 69 configurations including the two-context and profiling
controls, with 308 timed streamed/resident pairs. The precompiled
comparison added 27 configurations and 98 pairs per GPU. These totals
exclude the sustained runs and the extra short-step repetitions. Within
a host, the printed final losses also agreed for the 22 configurations
common to both builds. We compare a model against its own resident
control on the same device. In the shorter controls, we also compared
12 final losses between A and Ryzen. Four differed in the printed
digits, by at most 0.000000684.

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
one warmup. IQR is the interquartile range of the streamed rate in
images/s. Share is the median of the five ratios of streamed to
resident rate, pairing each pass with its own control. It can differ
from dividing the displayed medians. Small excursions above 100%
reflect variation between passes.

The fastest explicit rate is the best median of four runs requesting
pread, buffered io_uring, direct I/O or mmap. Explicit share compares
that method with its own resident passes. Auto / best compares the
streamed medians. Each device used a separate upload stream with
pinned host slots for all three default layouts at these sizes.
The method column gives the methods reported at pass end. The reader
can switch during a pass.

Need is resident images/s × grid side² × 48 in decimal MB/s.
Read reports the median change in Linux `read_bytes` per streamed pass
after requesting eviction. Page and block rounding, readahead and
accounting for kernel workers can change that number. For example,
8,192 files of 3,072 bytes can require 33.55 MB at 4 KiB per file.

| Host · grid · input | Auto chose | Auto | Resident | Share | IQR | Need MB/s | Read MB | Best explicit | Explicit share | Auto / best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 8 · single | uring | 21,525 | 21,565 | 99.89% | 46 | 66.2 | 25.17 | pread 21,615 | 99.92% | 99.59% |
| A · 8 · loose | pread | 21,327 | 21,528 | 99.02% | 12 | 66.1 | 33.55 | pread 21,382 | 99.08% | 99.74% |
| A · 8 · indexed | uring | 21,346 | 21,635 | 98.60% | 59 | 66.5 | 25.17 | pread 21,366 | 98.65% | 99.90% |
| A · 14 · single | uring | 15,086 | 15,182 | 99.37% | 2 | 142.8 | 77.07 | direct 15,097 | 99.39% | 99.92% |
| A · 14 · loose | direct | 15,103 | 15,133 | 99.81% | 11 | 142.4 | 79.69 | direct 15,118 | 99.90% | 99.90% |
| A · 14 · indexed | direct | 15,077 | 15,141 | 99.58% | 13 | 142.5 | 80.74 | direct 15,086 | 99.63% | 99.94% |
| A · 24 · single | uring | 3,033 | 3,040 | 99.78% | 4 | 84.0 | 56.62 | pread 3,032 | 99.79% | 100.01% |
| A · 24 · loose | direct | 3,040 | 3,042 | 99.94% | 0 | 84.1 | 56.62 | pread 3,034 | 99.78% | 100.21% |
| A · 24 · indexed | direct | 3,032 | 3,046 | 99.61% | 5 | 84.2 | 56.62 | mmap 3,025 | 99.67% | 100.26% |
| B · 8 · single | uring | 21,710 | 21,715 | 99.98% | 13 | 66.7 | 25.17 | direct 21,695 | 99.98% | 100.07% |
| B · 8 · loose | pread | 21,476 | 21,712 | 98.91% | 3 | 66.7 | 33.55 | direct 21,467 | 98.89% | 100.05% |
| B · 8 · indexed | uring | 21,470 | 21,750 | 98.73% | 10 | 66.8 | 25.17 | uring 21,464 | 98.87% | 100.03% |
| B · 14 · single | uring | 15,230 | 15,333 | 99.29% | 11 | 144.3 | 77.07 | direct 15,235 | 99.47% | 99.97% |
| B · 14 · loose | direct | 15,248 | 15,257 | 99.94% | 14 | 143.5 | 79.69 | uring 15,245 | 99.93% | 100.02% |
| B · 14 · indexed | direct | 15,225 | 15,264 | 99.74% | 13 | 143.6 | 80.74 | uring 15,225 | 99.75% | 100.01% |
| B · 24 · single | uring | 3,066 | 3,069 | 99.87% | 0 | 84.9 | 56.62 | pread 3,056 | 99.83% | 100.33% |
| B · 24 · loose | direct | 3,071 | 3,071 | 99.94% | 5 | 84.9 | 56.62 | direct 3,061 | 100.33% | 100.33% |
| B · 24 · indexed | direct | 3,060 | 3,068 | 99.69% | 5 | 84.8 | 56.62 | direct 3,062 | 100.41% | 99.93% |
| Ryzen · 8 · single | uring | 22,274 | 22,320 | 99.57% | 148 | 68.6 | 25.17 | uring 22,176 | 99.31% | 100.44% |
| Ryzen · 8 · loose | pread | 21,307 | 22,218 | 96.73% | 725 | 68.3 | 33.55 | direct 22,036 | 99.28% | 96.69% |
| Ryzen · 8 · indexed | pread | 21,945 | 22,307 | 98.38% | 668 | 68.5 | 25.17 | uring 21,918 | 98.55% | 100.13% |
| Ryzen · 14 · single | uring | 15,915 | 16,103 | 99.08% | 172 | 151.5 | 77.07 | direct 16,014 | 99.56% | 99.38% |
| Ryzen · 14 · loose | direct | 15,852 | 16,080 | 98.79% | 186 | 151.3 | 100.66 | direct 15,969 | 99.17% | 99.27% |
| Ryzen · 14 · indexed | uring | 16,076 | 16,040 | 100.22% | 83 | 150.9 | 77.07 | pread 15,880 | 98.82% | 101.23% |
| Ryzen · 24 · single | uring | 4,333 | 4,398 | 99.23% | 72 | 121.6 | 56.62 | direct 4,386 | 100.22% | 98.79% |
| Ryzen · 24 · loose | direct | 4,322 | 4,376 | 99.60% | 82 | 121.0 | 58.72 | direct 4,373 | 99.76% | 98.83% |
| Ryzen · 24 · indexed | uring,pread | 4,326 | 4,388 | 99.01% | 41 | 121.3 | 56.62 | direct 4,360 | 99.49% | 99.24% |

The largest shortfall against an explicit reader was 3.31%, on Ryzen
with four small loose files per step. The
[first wait](#short-steps-and-cold-starts) accounts for much of the
elapsed-time difference on that workload.

### Sustained run on A

Each pass of 12,288 updates covers 49,152 images, 462.42 MB of RGB,
with the 14 × 14 model. The warmup and three measured passes give
49,152 updates **per model for each layout**. Every layout finished
with loss 0.17962202. Wait gives the median of each pass's p50, p95
and p99 in µs. It includes backpressure when both slots are busy.

| Input | Auto | Resident | Share | IQR | Need MB/s | Read MB | Wait µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 15,038 | 15,148 | 99.27% | 9 | 142.5 | 462.42 | 4096.5 / 4101.9 / 4103.7 |
| loose | 15,123 | 15,019 | 100.55% | 24 | 141.3 | 478.15 | 4078.2 / 4179.7 / 4206.4 |
| indexed | 14,980 | 15,026 | 99.69% | 13 | 141.4 | 484.44 | 4118.8 / 4261.1 / 4335.4 |

```sh
build/jepa-batches build 14 4 128 12288 16 3 cold auto
```

### Sustained runs on all three GPUs

We repeated the 49,152-image workload above in seven fresh processes
per host. Each process regenerated all three layouts, then ran one
warmup and three timed pairs per layout. We ran auto from source
first and last. In between, we tried all four explicit methods from
source, varying the order across machines. The middle process used
the precompiled readers from A with automatic selection.

The auto and resident columns pool six passes each. IQR and Read MB
refer to auto. Best explicit gives the highest three-pass median
among the four controls. Auto / best compares streamed rates. The
last column gives images/s and paired share for the precompiled run.

| Host | Input | Auto | Resident | Share | IQR | Read MB | Best explicit | Auto / best | Precompiled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | single | 15,121 | 15,228 | 99.26% | 15 | 462.42 | 15,130 direct | 99.94% | 15,105 (99.18%) |
| A | loose | 15,126 | 15,045 | 100.55% | 4 | 478.15 | 15,126 direct | 100.00% | 15,124 (100.56%) |
| A | indexed | 15,016 | 15,090 | 99.51% | 5 | 484.44 | 15,019 pread | 99.98% | 15,013 (99.48%) |
| B | single | 15,247 | 15,371 | 99.19% | 15 | 462.42 | 15,255 direct | 99.94% | 15,246 (99.18%) |
| B | loose | 15,254 | 15,178 | 100.49% | 2 | 478.15 | 15,254 direct | 100.00% | 15,252 (100.51%) |
| B | indexed | 15,139 | 15,244 | 99.32% | 1 | 484.44 | 15,140 direct | 99.99% | 15,140 (99.32%) |
| Ryzen | single | 15,958 | 16,014 | 99.62% | 50 | 462.42 | 16,013 direct | 99.65% | 15,965 (99.49%) |
| Ryzen | loose | 15,915 | 15,911 | 100.03% | 58 | 603.98 | 16,000 direct | 99.47% | 15,929 (100.05%) |
| Ryzen | indexed | 15,943 | 15,897 | 100.22% | 39 | 462.42 | 16,025 direct | 99.49% | 15,997 (100.76%) |

Auto reached at least 99.47% of the fastest explicit rate on every
layout and host. Method choice mattered most for loose files on
Ryzen. All methods read 603.98 MB per pass. The resident model
needed about 4 ms to process a group of 64 images. Median host
waits were 7.01 ms with pread and 7.51 ms with mmap, limiting
throughput to 9,160 and 8,590 images/s. Auto finished on direct
I/O with a median wait of about 3.77 ms.

With indexed input on Ryzen, auto finished on buffered io_uring.
Forcing direct I/O increased storage traffic from 462.42 to 660.60 MB
for a 0.5% increase in throughput.

On each host every layout, method and build finished with the same
printed loss after 49,152 updates per model. The two 5080s both
reported 0.17962202. The 5090 reported 0.17949602. Every streamed
model matched its resident control exactly on its own device.

### Memory and descriptors

Separate runs of the source benchmark measured resource use with
one warmup and three cold passes. The cells show **peak host MiB /
sampled GPU MiB / open descriptors / open RGB descriptors**. The first
number is Linux `ru_maxrss` for the process. We sampled that process's
GPU memory with `nvidia-smi` every 250 ms and inspected `/proc/PID/fd`
about every 25 ms. These samples can miss short peaks.

| Grid, images per pass | A | B | Ryzen |
| --- | ---: | ---: | ---: |
| 8 × 8, 8,192 | 292 / 318 / 110 / 65 | 292 / 318 / 110 / 65 | 291 / 556 / 110 / 64 |
| 14 × 14, 8,192 | 415 / 398 / 111 / 65 | 415 / 398 / 111 / 65 | 415 / 636 / 111 / 64 |
| 14 × 14, 4,096, two contexts | 341 / 506 / 111 / 65 | 341 / 498 / 111 / 65 | 337 / 740 / 110 / 64 |
| 14 × 14, 49,152 | 1,154 / 766 / 111 / 65 | 1,154 / 766 / 111 / 65 | 1,154 / 1,004 / 111 / 65 |

These figures cover fixture generation, verification, both models,
their optimizers, the full resident input and the runtime. The two
contexts share one GPU. Increasing the 14 × 14 input sixfold raised
the sampled device peak by 368 MiB on each machine. The extra RGB
alone occupies 367.5 MiB. The loose and indexed feeds each kept two
8 MiB host slots and two 8 MiB device slots, used in separate runs.
The two-context test used four one-slot feeds and one reader.

The reader caches at most 64 file handles by default. The benchmark
also opens files during eviction. We observed at most 65 RGB
descriptors and one queue descriptor. On the sustained run the
reader reported 64 outstanding requests at peak for both layouts.
Counting the verification pass, warmup and three timed passes,
it issued 245,760 reads and opened files 245,763 times for loose
input. The indexed workload issued the same number of reads with
six opens on A and B and 14 on Ryzen.

### Grouping

One read can supply several consecutive optimizer updates. Changing
the read size leaves the input order, model batch and number of
optimizer steps unchanged. The callback waits for a complete group.
The following runs used five measured passes. A longer wait per
group can coexist with the same rate per image.

```sh
build/jepa-batches build 8 4 64 2048 8 5 cold auto
build/jepa-batches build 14 4 128 2048 1 5 cold auto
```

| Host · grid · input | Steps/read | Auto / resident | Share | Wait µs |
| --- | ---: | ---: | ---: | ---: |
| A · 8 · single | 1 | 21,525 / 21,565 | 99.89% | 176.5 / 176.9 / 177.3 |
| A · 8 · single | 8 | 21,412 / 21,450 | 99.82% | 1417.0 / 1417.6 / 1418.8 |
| A · 8 · loose | 1 | 21,327 / 21,528 | 99.02% | 180.6 / 181.1 / 181.3 |
| A · 8 · loose | 8 | 21,409 / 21,453 | 99.79% | 1419.7 / 1420.7 / 1421.2 |
| A · 8 · indexed | 1 | 21,346 / 21,635 | 98.60% | 180.7 / 181.8 / 234.1 |
| A · 8 · indexed | 8 | 21,407 / 21,464 | 99.74% | 1418.7 / 1475.0 / 1477.8 |
| A · 14 · single | 1 | 15,017 / 15,138 | 99.20% | 256.5 / 256.9 / 257.6 |
| A · 14 · single | 16 | 15,086 / 15,182 | 99.37% | 4082.3 / 4086.3 / 4088.8 |
| A · 14 · loose | 1 | 15,026 / 15,043 | 99.89% | 253.3 / 281.1 / 286.2 |
| A · 14 · loose | 16 | 15,103 / 15,133 | 99.81% | 4078.2 / 4177.9 / 4193.8 |
| A · 14 · indexed | 1 | 15,018 / 15,087 | 99.54% | 253.3 / 297.1 / 309.1 |
| A · 14 · indexed | 16 | 15,077 / 15,141 | 99.58% | 4085.6 / 4140.1 / 4154.2 |
| B · 8 · single | 1 | 21,710 / 21,715 | 99.98% | 174.5 / 174.8 / 175.2 |
| B · 8 · single | 8 | 21,628 / 21,673 | 99.79% | 1400.6 / 1402.8 / 1403.9 |
| B · 8 · loose | 1 | 21,476 / 21,712 | 98.91% | 177.4 / 181.0 / 181.1 |
| B · 8 · loose | 8 | 21,644 / 21,688 | 99.79% | 1398.7 / 1407.3 / 1407.7 |
| B · 8 · indexed | 1 | 21,470 / 21,750 | 98.73% | 178.9 / 181.5 / 228.5 |
| B · 8 · indexed | 8 | 21,606 / 21,677 | 99.68% | 1405.6 / 1461.4 / 1462.8 |
| B · 14 · single | 1 | 15,225 / 15,291 | 99.56% | 252.4 / 254.3 / 254.6 |
| B · 14 · single | 16 | 15,230 / 15,333 | 99.29% | 4040.0 / 4041.8 / 4043.3 |
| B · 14 · loose | 1 | 15,246 / 15,254 | 99.95% | 250.5 / 275.6 / 279.2 |
| B · 14 · loose | 16 | 15,248 / 15,257 | 99.94% | 4037.5 / 4148.3 / 4163.6 |
| B · 14 · indexed | 1 | 15,215 / 15,259 | 99.71% | 249.6 / 295.7 / 300.2 |
| B · 14 · indexed | 16 | 15,225 / 15,264 | 99.74% | 4044.4 / 4097.1 / 4108.6 |
| Ryzen · 8 · single | 1 | 22,274 / 22,320 | 99.57% | 164.8 / 165.6 / 169.7 |
| Ryzen · 8 · single | 8 | 22,101 / 22,357 | 98.84% | 1325.0 / 1327.9 / 1579.0 |
| Ryzen · 8 · loose | 1 | 21,307 / 22,218 | 96.73% | 164.1 / 169.5 / 209.3 |
| Ryzen · 8 · loose | 8 | 21,484 / 22,115 | 96.95% | 1316.9 / 1332.6 / 1583.5 |
| Ryzen · 8 · indexed | 1 | 21,945 / 22,307 | 98.38% | 167.4 / 169.0 / 173.6 |
| Ryzen · 8 · indexed | 8 | 21,462 / 22,071 | 98.07% | 1324.1 / 1328.7 / 1607.6 |
| Ryzen · 14 · single | 1 | 15,818 / 16,091 | 98.39% | 234.0 / 235.4 / 241.0 |
| Ryzen · 14 · single | 16 | 15,915 / 16,103 | 99.08% | 3759.9 / 4033.4 / 4283.1 |
| Ryzen · 14 · loose | 1 | 15,689 / 16,047 | 97.61% | 232.3 / 300.3 / 361.5 |
| Ryzen · 14 · loose | 16 | 15,852 / 16,080 | 98.79% | 3767.7 / 4071.9 / 4292.1 |
| Ryzen · 14 · indexed | 1 | 15,410 / 16,058 | 95.54% | 234.6 / 244.3 / 467.0 |
| Ryzen · 14 · indexed | 16 | 16,076 / 16,040 | 100.22% | 3758.2 / 3781.3 / 4983.8 |

### Short steps and cold starts

With one 8 × 8 step per read, the single file on Ryzen previously
ran at 20,415 images/s versus 22,127 resident (Flywheel `afb5f12`,
MicroMojo `21b908a`). Its p99 device gap was 160.3 µs against 0.6
resident. In the current run it reached **22,274 versus 22,320** and
both p99 gaps were **0.6 µs**. `FileWindows` now rotates two device
destinations for long pinned scans. A copy completion releases host
storage while an event after each callback protects the corresponding
device destination. This lets the next transfer overlap training.

An earlier interleaved comparison on the same machine isolated the
change. Over 15 cold passes per schedule, the median paired share
rose from 92.61% to 98.76% and the p99 device gap fell from 186.8
to 0.6 µs. The corresponding change on A was 95.73% to 99.95% and
12.8 to 0.7 µs. Those comparisons used a single file only.

The table below repeats the 8 × 8 workload with the source and
precompiled readers. Each throughput run used seven measured passes
on local files, with separate five-pass profiles. Cold and warm
columns give images/s and paired share. Each timing column gives
**cold / warm** in µs. First wait ends at the first host callback.
The gap is measured between device steps, so it excludes startup.

| Host · build · input | Steps/read | Cold | Warm | First wait | Gap p99 | Resident gap p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · src · single | 1 | 21,460 (99.96%) | 21,449 (99.99%) | 110 / 20 | 0.7 / 0.7 | 0.7 / 0.7 |
| A · src · loose | 1 | 21,231 (98.89%) | 21,236 (98.93%) | 123 / 11 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · src · indexed | 1 | 21,233 (98.84%) | 21,234 (98.91%) | 83 / 9 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · src · single | 8 | 21,428 (99.81%) | 21,437 (99.84%) | 212 / 49 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · src · loose | 8 | 21,456 (99.93%) | 21,434 (99.86%) | 230 / 47 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · src · indexed | 8 | 21,427 (99.79%) | 21,434 (99.85%) | 273 / 16 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · pkg · single | 1 | 21,461 (99.96%) | 21,469 (99.99%) | 129 / 23 | 0.7 / 0.7 | 0.7 / 0.7 |
| A · pkg · loose | 1 | 21,332 (99.37%) | 21,233 (98.93%) | 137 / 12 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · pkg · indexed | 1 | 21,233 (98.78%) | 21,234 (98.91%) | 84 / 9 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · pkg · single | 8 | 21,431 (99.81%) | 21,438 (99.86%) | 166 / 45 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · pkg · loose | 8 | 21,464 (99.97%) | 21,436 (99.85%) | 239 / 41 | 1.8 / 1.8 | 0.7 / 0.7 |
| A · pkg · indexed | 8 | 21,424 (99.69%) | 21,440 (99.78%) | 280 / 15 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · src · single | 1 | 21,662 (99.99%) | 21,679 (100.05%) | 119 / 27 | 0.7 / 0.7 | 0.7 / 0.7 |
| B · src · loose | 1 | 21,462 (98.86%) | 21,446 (98.92%) | 131 / 13 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · src · indexed | 1 | 21,459 (98.86%) | 21,442 (98.87%) | 99 / 11 | 1.9 / 1.9 | 0.7 / 0.7 |
| B · src · single | 8 | 21,663 (99.81%) | 21,674 (99.85%) | 159 / 38 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · src · loose | 8 | 21,665 (99.81%) | 21,675 (99.86%) | 242 / 46 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · src · indexed | 8 | 21,657 (99.77%) | 21,677 (99.82%) | 277 / 15 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · pkg · single | 1 | 21,693 (99.97%) | 21,704 (99.99%) | 120 / 17 | 0.7 / 0.7 | 0.7 / 0.7 |
| B · pkg · loose | 1 | 21,466 (98.88%) | 21,466 (98.92%) | 88 / 14 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · pkg · indexed | 1 | 21,461 (98.86%) | 21,464 (98.89%) | 92 / 10 | 1.9 / 1.9 | 0.7 / 0.7 |
| B · pkg · single | 8 | 21,663 (99.82%) | 21,675 (99.86%) | 186 / 38 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · pkg · loose | 8 | 21,666 (99.80%) | 21,675 (99.86%) | 241 / 39 | 1.8 / 1.8 | 0.7 / 0.7 |
| B · pkg · indexed | 8 | 21,658 (99.75%) | 21,674 (99.85%) | 296 / 14 | 1.8 / 1.8 | 0.7 / 0.7 |
| Ryzen · src · single | 1 | 22,206 (99.52%) | 22,341 (99.84%) | 899 / 41 | 0.6 / 0.6 | 0.6 / 0.6 |
| Ryzen · src · loose | 1 | 21,914 (99.27%) | 22,072 (100.14%) | 488 / 32 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · src · indexed | 1 | 21,170 (96.66%) | 22,069 (99.74%) | 14236 / 22 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · src · single | 8 | 22,074 (99.31%) | 22,267 (99.88%) | 1576 / 50 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · src · loose | 8 | 21,541 (97.41%) | 22,291 (100.91%) | 14215 / 125 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · src · indexed | 8 | 21,435 (96.99%) | 22,277 (101.11%) | 14478 / 33 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · pkg · single | 1 | 22,104 (98.83%) | 22,298 (99.97%) | 2287 / 35 | 0.6 / 0.6 | 0.6 / 0.6 |
| Ryzen · pkg · loose | 1 | 21,288 (96.56%) | 22,096 (99.93%) | 14062 / 31 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · pkg · indexed | 1 | 21,301 (96.49%) | 22,053 (99.56%) | 14170 / 30 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · pkg · single | 8 | 22,167 (99.38%) | 22,257 (99.55%) | 1904 / 51 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · pkg · loose | 8 | 22,040 (99.81%) | 22,307 (101.33%) | 3186 / 121 | 1.9 / 1.9 | 0.6 / 0.6 |
| Ryzen · pkg · indexed | 8 | 21,415 (96.30%) | 22,157 (100.48%) | 15405 / 37 | 1.9 / 1.9 | 0.6 / 0.6 |

On Ryzen a cold run could spend roughly 14 ms waiting for its first
input and then run close to the resident rate. In the main loose-file
test the median excess elapsed time was 12.60 ms per pass. The median
excess first wait was 14.00 ms. Subtracting the initial wait **within
each pair** left a median difference of 1.96 ms. Medians need not add.
For the same workload with direct I/O the median first wait difference
was 0.16 ms, and the total difference was 2.66 ms.

A separate CPU-only test on this filesystem read the first 12 KiB
of a 24 MiB file after requesting eviction. The median first read
took 0.30 ms immediately and 14.28 ms after 425 ms of idle time,
with the same 0.33 MB of storage reads. Forced pread and direct
I/O showed similar delays after the pause. That isolates a
storage-path delay without establishing its hardware cause.

### When to request the next files

A four-image step on Ryzen leaves about 180 µs for the next group.
Waiting for the previous upload to release the host slot before
requesting pages can expose extra delay. The feed can request those
pages earlier, including one following group of whole files, without
writing to the busy slot.

The following **earlier** test measured the loose path alone. It
rotated three schedules three times with five cold passes per block
on the 8 × 8 grid and one step per read. Each streamed pass read
33.55 MB for 25.17 MB of useful RGB. The wait columns give the
medians of 15 per-pass percentiles.

| When the feed advises the kernel | Images/s | Resident | Wait p50 / p95 / p99 µs |
| --- | ---: | ---: | ---: |
| After the slot wait (`665545f`) | 20,734 | 22,345 | 162.5 / 214.1 / 261.8 |
| Before the wait, current group only | 21,441 | 22,335 | 166.0 / 198.3 / 251.6 |
| Before the wait, including one following group | 21,918 | 22,339 | 165.6 / 169.7 / 196.2 |

The median wait changed little. The slower steps improved. In a
separate three-pass profile, the median p99 gap between device steps
fell from 79.8 to 1.9 µs between the first and last schedules.

### Host wait and step distributions

These measurements use the main group sizes of 1, 16 and 8 steps.
Wait runs from the preceding host submission to entry in the callback.
A full pipeline can spend nearly a whole group waiting for a slot.
Host step includes that wait in the first submission of the group.
Δ is the median streamed minus resident elapsed time per optimizer step,
including the final drain. CPU is process time in core equivalents.
Setup is the original reader and transfer setup.

All distribution cells are medians of per-pass p50 / p95 / p99, in µs.
For groups with fewer than 100 observations per pass we omit p99.

| Host · grid · input | Setup ms | Wait µs | Host step µs | Δ µs | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · 8 · single | 0.23 | 176.5 / 176.9 / 177.3 | 186.1 / 186.7 / 187.3 | +0.21 | 1.00 |
| A · 8 · loose | 1.86 | 180.6 / 181.1 / 181.3 | 190.3 / 190.8 / 191.3 | +1.84 | 1.00 |
| A · 8 · indexed | 1.43 | 180.7 / 181.8 / 234.1 | 190.3 / 191.5 / 244.2 | +2.62 | 1.00 |
| A · 14 · single | 0.57 | 4082.3 / 4086.3 / 4088.8 | 9.3 / 4092.3 / 4097.6 | +1.67 | 1.03 |
| A · 14 · loose | 1.60 | 4078.2 / 4177.9 / 4193.8 | 9.4 / 4074.6 / 4102.1 | +0.51 | 0.96 |
| A · 14 · indexed | 1.42 | 4085.6 / 4140.1 / 4154.2 | 9.4 / 4067.7 / 4133.4 | +1.12 | 0.90 |
| A · 24 · single | 0.38 | 10458.8 / 10469.6 | 9.4 / 10474.0 / 10479.8 | +2.91 | 1.02 |
| A · 24 · loose | 1.58 | 10446.3 / 10513.7 | 9.4 / 10465.0 / 10508.8 | +0.74 | 0.98 |
| A · 24 · indexed | 1.40 | 10464.9 / 10501.2 | 9.3 / 10481.8 / 10501.2 | +5.11 | 0.98 |
| B · 8 · single | 0.23 | 174.5 / 174.8 / 175.2 | 184.3 / 184.7 / 185.4 | +0.03 | 1.00 |
| B · 8 · loose | 1.67 | 177.4 / 181.0 / 181.1 | 188.2 / 190.8 / 191.1 | +2.03 | 1.00 |
| B · 8 · indexed | 1.52 | 178.9 / 181.5 / 228.5 | 188.8 / 191.2 / 238.7 | +2.36 | 1.00 |
| B · 14 · single | 0.41 | 4040.0 / 4041.8 / 4043.3 | 9.5 / 4050.9 / 4054.2 | +1.87 | 1.03 |
| B · 14 · loose | 1.65 | 4037.5 / 4148.3 / 4163.6 | 9.5 / 4028.7 / 4065.2 | +0.16 | 0.96 |
| B · 14 · indexed | 1.41 | 4044.4 / 4097.1 / 4108.6 | 9.5 / 4019.6 / 4091.5 | +0.67 | 0.90 |
| B · 24 · single | 0.41 | 10345.4 / 10355.6 | 9.5 / 10359.5 / 10367.1 | +1.70 | 1.02 |
| B · 24 · loose | 1.63 | 10333.3 / 10398.3 | 9.4 / 10355.3 / 10398.6 | +0.79 | 0.98 |
| B · 24 · indexed | 1.47 | 10385.5 / 10418.6 | 9.5 / 10399.3 / 10426.6 | +4.08 | 0.98 |
| Ryzen · 8 · single | 0.31 | 164.8 / 165.6 / 169.7 | 178.1 / 180.9 / 185.7 | +0.77 | 0.99 |
| Ryzen · 8 · loose | 1.30 | 164.1 / 169.5 / 209.3 | 181.6 / 189.5 / 230.1 | +6.15 | 0.93 |
| Ryzen · 8 · indexed | 1.09 | 167.4 / 169.0 / 173.6 | 180.9 / 184.4 / 190.5 | +2.95 | 0.99 |
| Ryzen · 14 · single | 0.62 | 3759.9 / 4033.4 / 4283.1 | 12.4 / 3772.1 / 3783.1 | +2.31 | 1.01 |
| Ryzen · 14 · loose | 1.44 | 3767.7 / 4071.9 / 4292.1 | 12.4 / 3685.4 / 3956.6 | +3.06 | 0.94 |
| Ryzen · 14 · indexed | 1.11 | 3758.2 / 3781.3 / 4983.8 | 12.3 / 3763.1 / 3787.2 | -0.55 | 0.99 |
| Ryzen · 24 · single | 0.72 | 7137.8 / 7652.0 | 12.5 / 7158.1 / 7175.6 | +7.03 | 1.00 |
| Ryzen · 24 · loose | 1.25 | 7183.9 / 7644.5 | 12.5 / 7248.5 / 7624.5 | +3.71 | 0.90 |
| Ryzen · 24 · indexed | 1.09 | 7165.5 / 7774.5 | 12.5 / 7185.8 / 7702.6 | +9.09 | 0.98 |

First submit includes first wait and the first update submission.
Drain starts at the last update submission and ends when the
synchronized loop returns. All four columns are medians in µs.
A resident run can enqueue many steps before the GPU finishes them.
A longer drain on that side is consistent with the shorter waits
between its host submissions.

| Host · grid · input | First wait | First submit | Drain | Resident drain |
| --- | ---: | ---: | ---: | ---: |
| A · 8 · single | 130.6 | 151.0 | 375.2 | 31533.6 |
| A · 8 · loose | 115.1 | 131.5 | 734.7 | 31564.3 |
| A · 8 · indexed | 90.6 | 106.2 | 729.2 | 31447.6 |
| A · 14 · single | 472.4 | 494.3 | 8333.5 | 44798.3 |
| A · 14 · loose | 740.9 | 758.7 | 16349.5 | 44940.9 |
| A · 14 · indexed | 630.2 | 643.9 | 16240.5 | 44914.1 |
| A · 24 · single | 734.1 | 764.4 | 21017.6 | 223690.5 |
| A · 24 · loose | 286.9 | 301.0 | 41757.3 | 223620.5 |
| A · 24 · indexed | 277.5 | 292.2 | 41830.5 | 223281.3 |
| B · 8 · single | 104.6 | 121.1 | 371.5 | 31318.4 |
| B · 8 · loose | 119.7 | 138.7 | 726.3 | 31320.5 |
| B · 8 · indexed | 90.5 | 105.2 | 729.8 | 31259.3 |
| B · 14 · single | 507.3 | 538.7 | 8248.5 | 44355.4 |
| B · 14 · loose | 441.9 | 459.3 | 16195.9 | 44572.3 |
| B · 14 · indexed | 565.6 | 581.0 | 16060.8 | 44547.8 |
| B · 24 · single | 744.4 | 776.6 | 20795.2 | 221579.5 |
| B · 24 · loose | 350.5 | 374.0 | 41352.9 | 221464.8 |
| B · 24 · indexed | 293.8 | 310.9 | 41534.3 | 221840.5 |
| Ryzen · 8 · single | 1651.1 | 1680.4 | 362.9 | 30278.9 |
| Ryzen · 8 · loose | 14000.5 | 14040.1 | 695.6 | 30495.5 |
| Ryzen · 8 · indexed | 1233.4 | 1261.9 | 693.6 | 30826.8 |
| Ryzen · 14 · single | 2824.7 | 2859.6 | 7751.9 | 42507.6 |
| Ryzen · 14 · loose | 2580.0 | 2620.9 | 14456.8 | 42622.5 |
| Ryzen · 14 · indexed | 2149.8 | 2195.8 | 15548.0 | 42673.2 |
| Ryzen · 24 · single | 2772.5 | 2809.2 | 14428.8 | 155231.1 |
| Ryzen · 24 · loose | 2129.3 | 2181.6 | 27370.8 | 155445.2 |
| Ryzen · 24 · indexed | 4827.0 | 4862.2 | 29520.6 | 155198.3 |

### Device time and gaps

These are separate three-pass profiles of the same workloads.
Device step measures the interval between consecutive completions.
Gap runs from the preceding end stamp to the next start. It includes
transfer dependencies, host launch delays and the probes themselves.
Compare to the corresponding resident gap. The difference measures
exposed delay and cannot attribute all of it to storage.

| Host · grid · input | Step | Resident step | Gap | Resident gap |
| --- | ---: | ---: | ---: | ---: |
| A · 8 · single | 188.4 / 188.5 / 188.5 | 188.4 / 188.5 / 188.5 | 0.6 / 0.7 / 0.7 | 0.6 / 0.7 / 0.7 |
| A · 8 · loose | 188.4 / 188.5 / 189.4 | 188.4 / 188.5 / 189.4 | 1.7 / 1.8 / 1.8 | 0.6 / 0.7 / 0.7 |
| A · 8 · indexed | 188.4 / 188.5 / 188.5 | 188.4 / 188.5 / 188.5 | 1.8 / 1.8 / 1.8 | 0.6 / 0.7 / 0.7 |
| A · 14 · single | 264.4 / 268.3 / 271.3 | 264.2 / 264.3 / 266.1 | 0.6 / 1.0 / 3.0 | 0.6 / 0.7 / 0.7 |
| A · 14 · loose | 264.2 / 266.2 / 276.4 | 264.2 / 266.2 / 267.1 | 0.6 / 1.0 / 6.3 | 0.6 / 0.7 / 0.7 |
| A · 14 · indexed | 264.2 / 266.3 / 277.4 | 266.2 / 266.3 / 268.1 | 0.6 / 1.0 / 6.2 | 0.6 / 0.7 / 0.7 |
| A · 24 · single | 1324.5 / 1329.5 / 1331.8 | 1322.9 / 1326.2 / 1327.3 | 1.1 / 2.8 / 3.1 | 1.0 / 1.1 / 1.2 |
| A · 24 · loose | 1323.3 / 1327.4 / 1328.9 | 1323.2 / 1326.8 / 1328.3 | 1.0 / 2.9 / 3.8 | 1.0 / 1.1 / 1.2 |
| A · 24 · indexed | 1324.8 / 1329.0 / 1330.5 | 1322.1 / 1324.8 / 1326.1 | 1.0 / 2.2 / 3.3 | 1.0 / 1.1 / 1.2 |
| B · 8 · single | 186.4 / 186.5 / 187.4 | 186.4 / 186.4 / 187.4 | 0.6 / 0.6 / 0.7 | 0.6 / 0.6 / 0.7 |
| B · 8 · loose | 186.4 / 186.4 / 187.4 | 186.4 / 186.4 / 187.4 | 1.8 / 1.8 / 1.8 | 0.6 / 0.6 / 0.7 |
| B · 8 · indexed | 186.4 / 186.5 / 187.4 | 186.4 / 186.4 / 187.4 | 1.8 / 1.8 / 1.9 | 0.6 / 0.6 / 0.7 |
| B · 14 · single | 262.2 / 264.2 / 267.3 | 261.1 / 262.2 / 263.0 | 0.6 / 1.0 / 1.9 | 0.6 / 0.6 / 0.6 |
| B · 14 · loose | 262.1 / 263.2 / 265.3 | 262.1 / 263.2 / 264.2 | 0.6 / 1.0 / 1.0 | 0.6 / 0.6 / 0.6 |
| B · 14 · indexed | 262.1 / 263.3 / 266.3 | 264.1 / 264.3 / 264.3 | 0.6 / 1.0 / 1.0 | 0.6 / 0.6 / 0.6 |
| B · 24 · single | 1311.5 / 1316.4 / 1318.0 | 1310.7 / 1313.5 / 1314.2 | 1.1 / 2.9 / 3.1 | 1.0 / 1.1 / 1.2 |
| B · 24 · loose | 1310.1 / 1314.1 / 1315.6 | 1310.0 / 1312.7 / 1313.7 | 1.0 / 3.0 / 3.8 | 1.0 / 1.1 / 1.2 |
| B · 24 · indexed | 1311.6 / 1315.4 / 1316.4 | 1308.9 / 1311.4 / 1312.6 | 1.0 / 2.2 / 3.1 | 1.0 / 1.1 / 1.2 |
| Ryzen · 8 · single | 180.2 / 181.2 / 181.3 | 180.2 / 180.3 / 181.3 | 0.6 / 0.6 / 0.6 | 0.6 / 0.6 / 0.6 |
| Ryzen · 8 · loose | 180.2 / 180.3 / 180.4 | 181.1 / 182.3 / 182.4 | 1.8 / 1.9 / 1.9 | 0.6 / 0.6 / 0.6 |
| Ryzen · 8 · indexed | 180.2 / 180.3 / 181.3 | 180.3 / 181.2 / 402.4 | 1.8 / 1.9 / 1.9 | 0.6 / 0.6 / 0.6 |
| Ryzen · 14 · single | 249.9 / 249.9 / 250.0 | 249.9 / 249.9 / 250.9 | 0.6 / 1.5 / 1.6 | 0.6 / 0.6 / 0.6 |
| Ryzen · 14 · loose | 249.9 / 250.0 / 251.9 | 249.9 / 249.9 / 250.0 | 0.6 / 1.5 / 1.6 | 0.6 / 0.6 / 0.6 |
| Ryzen · 14 · indexed | 249.9 / 250.8 / 253.0 | 249.9 / 249.9 / 250.8 | 0.6 / 1.5 / 1.6 | 0.6 / 0.6 / 0.6 |
| Ryzen · 24 · single | 909.6 / 913.8 / 915.9 | 910.6 / 914.0 / 1214.7 | 1.0 / 2.0 / 2.4 | 1.0 / 1.1 / 1.2 |
| Ryzen · 24 · loose | 907.9 / 918.5 / 1226.2 | 909.8 / 912.5 / 1211.7 | 1.0 / 1.9 / 2.9 | 1.0 / 1.1 / 1.2 |
| Ryzen · 24 · indexed | 907.0 / 914.6 / 1224.1 | 908.9 / 911.7 / 1211.6 | 1.0 / 1.8 / 3.2 | 1.0 / 1.1 / 1.3 |

Even the slowest of the three bulk registered-memory controls moved
27.34 GB/s from host to GPU. The 142 MB/s sustained input requirement
uses about 0.5% of that rate. The cost of opening files, when a copy
can start, and the time before the next group is ready matter more
here than peak link bandwidth.

### Precompiled readers

We precompiled Flywheel and io_uring on A and transferred the same
`.mojoc` files to all three machines. Each host compiled the consumer
against those packages in a directory with no Flywheel or io_uring
source. We repeated the main auto cases, five passes per row. IQR
here refers to the paired share in percentage points. The last column
compares streamed medians from the two builds. As in the short-step
comparison these are separate processes, subject to different cold
starts and clocks.

| Host · grid · input | Method | Package / resident | Share | IQR (pp) | Package / source |
| --- | --- | ---: | ---: | ---: | ---: |
| A · 8 · single | uring | 21,565 / 21,587 | 99.98% | 0.09 | 100.19% |
| A · 8 · loose | pread | 21,269 / 21,469 | 99.07% | 0.02 | 99.73% |
| A · 8 · indexed | uring | 21,233 / 21,472 | 98.88% | 0.01 | 99.47% |
| A · 14 · single | uring | 15,083 / 15,178 | 99.35% | 0.03 | 99.98% |
| A · 14 · loose | direct | 15,102 / 15,132 | 99.81% | 0.06 | 100.00% |
| A · 14 · indexed | direct | 15,072 / 15,141 | 99.54% | 0.10 | 99.97% |
| A · 24 · single | uring | 3,032 / 3,039 | 99.76% | 0.08 | 99.97% |
| A · 24 · loose | direct | 3,040 / 3,042 | 99.94% | 0.10 | 100.00% |
| A · 24 · indexed | direct | 3,033 / 3,045 | 99.61% | 0.01 | 100.01% |
| B · 8 · single | uring | 21,696 / 21,701 | 99.98% | 0.00 | 99.94% |
| B · 8 · loose | pread | 21,465 / 21,709 | 98.87% | 0.01 | 99.95% |
| B · 8 · indexed | uring | 21,459 / 21,708 | 98.86% | 0.01 | 99.95% |
| B · 14 · single | uring | 15,223 / 15,323 | 99.35% | 0.04 | 99.95% |
| B · 14 · loose | direct | 15,230 / 15,254 | 99.84% | 0.08 | 99.88% |
| B · 14 · indexed | direct | 15,214 / 15,262 | 99.68% | 0.07 | 99.92% |
| B · 24 · single | uring | 3,064 / 3,071 | 99.70% | 0.03 | 99.94% |
| B · 24 · loose | direct | 3,077 / 3,076 | 99.92% | 0.02 | 100.19% |
| B · 24 · indexed | direct | 3,062 / 3,076 | 99.51% | 0.42 | 100.07% |
| Ryzen · 8 · single | uring | 21,774 / 22,318 | 98.08% | 3.19 | 97.76% |
| Ryzen · 8 · loose | pread | 21,336 / 22,257 | 95.80% | 3.80 | 100.14% |
| Ryzen · 8 · indexed | pread | 21,283 / 22,280 | 95.52% | 2.55 | 96.98% |
| Ryzen · 14 · single | uring | 15,651 / 16,056 | 97.20% | 2.40 | 98.34% |
| Ryzen · 14 · loose | direct | 16,019 / 16,072 | 99.23% | 2.06 | 101.05% |
| Ryzen · 14 · indexed | uring | 15,998 / 15,935 | 100.32% | 2.49 | 99.52% |
| Ryzen · 24 · single | uring | 4,269 / 4,378 | 98.08% | 1.71 | 98.54% |
| Ryzen · 24 · loose | direct | 4,388 / 4,373 | 100.22% | 0.55 | 101.51% |
| Ryzen · 24 · indexed | uring,pread | 4,357 / 4,378 | 99.45% | 0.46 | 100.71% |

### Two contexts on one GPU

To check the replica schedule locally we also ran the 14 × 14 pair
with `--same-device`. The batch of eight was split 4+4. Each group
covered two steps. The first three timings per replica give p50,
p95 and p99 of host preparation for 512 steps, five measured passes.
Device gaps come from separate three-pass profiles.

| Host · input | Auto / resident | Share | Prep 0 µs | Prep 1 µs | Gap p95, contexts 0 / 1 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · loose | 18,786 / 18,936 | 99.11% | 131.4 / 136.8 / 140.1 | 131.0 / 136.7 / 137.1 | 11.4 / 11.6 |
| A · indexed | 18,813 / 18,928 | 99.38% | 117.0 / 152.3 / 159.2 | 118.3 / 152.8 / 159.7 | 11.3 / 11.4 |
| B · loose | 18,906 / 19,049 | 99.16% | 130.7 / 136.5 / 138.7 | 130.3 / 136.1 / 137.2 | 11.4 / 11.6 |
| B · indexed | 18,887 / 19,013 | 99.39% | 117.3 / 153.2 / 162.3 | 120.0 / 152.7 / 159.8 | 11.3 / 11.4 |
| Ryzen · loose | 17,184 / 18,124 | 94.81% | 250.3 / 320.2 / 364.1 | 250.0 / 318.1 / 366.3 | 16.0 / 18.8 |
| Ryzen · indexed | 16,610 / 18,107 | 92.07% | 8.8 / 18.6 / 426.5 | 8.2 / 10.0 / 13.5 | 14.7 / 17.2 |

On Ryzen, preparing the first two indexed inputs took a median of
14.59 ms. The total difference from resident was 19.54 ms per pass.
We repeated the comparison in two opposite launch orders, five
timed pairs each. Every launch used the same executable and generated
fresh fixtures on the same local mount for both warm and cold tests.
Use `build/jepa-batch-pair build 14 8 128 512 5 cold auto --same-device`
and substitute `warm` or the desired explicit method.

Warm and cold give the median share of resident across ten pairs,
with the cold IQR in percentage points. For cold runs we also show
images/s with auto and with the fastest explicit method. The last
three columns give medians in ms. First is the sum of the initial
two preparations. Δ is the elapsed difference from resident. Rest
subtracts First from Δ within each pair before taking the median.

| Host | Input | Warm | Cold (IQR) | Auto | Best explicit | Auto / best | First | Δ | Rest |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | loose | 99.49% | 99.15% (0.29) | 18,768 | 18,815 direct | 99.75% | 0.49 | 1.85 | 1.17 |
| A | indexed | 99.60% | 99.70% (0.24) | 18,897 | 18,905 uring | 99.96% | 0.26 | 0.65 | 0.35 |
| B | loose | 99.46% | 99.10% (0.33) | 18,937 | 18,952 uring | 99.92% | 0.70 | 1.94 | 1.23 |
| B | indexed | 99.95% | 99.62% (0.36) | 19,028 | 19,024 uring | 100.02% | 0.26 | 0.83 | 0.50 |
| Ryzen | loose | 98.19% | 96.76% (2.94) | 17,479 | 17,572 direct | 99.47% | 1.04 | 7.57 | 6.72 |
| Ryzen | indexed | 99.09% | 95.84% (1.57) | 17,343 | 17,640 direct | 98.32% | 2.46 | 9.84 | 7.34 |

On Ryzen the indexed default used positioned reads and charged
38.54 MB per pass. Explicit direct I/O was slightly faster and
charged 55.05 MB. For loose files, grouping had a larger effect.
One step per read forced the host to prepare both replicas during
the same backward pass and reached 76.65% of resident. Two steps
split the preparations and reached 96.76%. Four and eight steps
increased the work per preparation and reached 92.17% and 86.06%.

The [physical-device measurements](jepa-pair-results.md) use distinct
GPUs and include the 2+3 split, exchange tests and per-device stalls.

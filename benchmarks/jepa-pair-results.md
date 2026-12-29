# JEPA training on two physical GPUs

On two RTX PRO 4500s the default reader delivered **23,817 images/s**
from loose files and **24,005 images/s** from indexed shards, 98.30%
and 99.04% of the corresponding resident rates. This was the 14 × 14
model with a global batch of eight and two steps per read. Both
GPUs trained disjoint halves of every batch and exchanged gradients
on every step.

The main comparisons use the same MicroMojo `60f0197`, Flywheel
`0e3bea1`, io_uring `64aeba9` and Mojo 1.3.0 (`421b1046`) as the
[one-GPU sweep](jepa-batch-results.md). We compared the source and
precompiled versions on each pair. The two older allocations in the
[package comparison](#precompiled-packages) used earlier code.

## Hardware and transport

Both GPULab jobs in the table had two distinct GPUs, eight allowed
CPU threads and 32 GiB of RAM. Both reported NVIDIA driver 615.71.09
and Linux 5.15. The PCI bus IDs came from inside the jobs.

| Pair | GPUs | PCI bus IDs | Path between GPUs | Gradient exchange |
| --- | --- | --- | --- | --- |
| PRO 4500 | RTX PRO 4500 Blackwell, 32 GB each | 16 and AC | NODE, NUMA 0 on both | Host staged |
| RTX 4000 | Quadro RTX 4000, 8 GB each | 18 and 3B | NODE, NUMA 0 on both | Host staged |

`nvidia-smi topo` reported peer reads and writes in both directions
but no native peer atomics. The locked MAX runtime requires native
atomics for this peer path. `DeviceLink` used staging in automatic
mode, and requiring peer access failed explicitly. Neither run
demonstrates GPU peer exchange.

We checked staged transfers with overlap required, registered and
shared host memory, the two-device README example, JEPA targets with
two and six blocks, weighted gradient reduction and the optimizer
update. The 37-step run split a batch of five into two and three
images. A final partial group was required. Both layouts matched the
resident replicas after 111 updates per replica including warmup,
with final loss 0.3022254.

The container refused io_uring setup with EPERM. Explicit buffered
and direct queue modes reported the failure. Automatic input continued
with positioned reads and bounded page hints. Cold passes used the
worker's overlay filesystem. Linux reported storage reads, but the
backing device was unknown. See the
[local NVMe runs](jepa-batch-results.md#disk-backed-training-on-one-gpu)
for measured local storage performance.

## The training loop

One reader serves four one-slot feeds, two per GPU. Each replica
alternates its own slots, issues the next preparation during backward
and exchanges gradients before AdamW. Each preparation can advise the
kernel about that replica's following loose files. A hint fills no
slot. The two sides never share a writable destination. The feeds
reported `transfer pinned pinned overlap False False`. Each one-slot
feed submits its copy on the consumer stream. Here the overlap is
between host preparation and GPU computation.

Within each replica the resident and streamed paths use the same global
positions, masks, initialization, input order and update count.
The benchmark checks the input bytes and decoded patches against those
positions. It compares each replica with its own resident control after
each pass and checks that updated parameters agree across replicas.
The checks use exact equality. All pair runs reported `same device False`
and `peer False`.

Start with [the build and tail check](jepa-batches.md#two-devices).
These examples use the same directory convention. Use storage under
`build` that can hold three copies of the input plus filesystem overhead.

```sh
build/jepa-batch-pair build 8 4 64 1024 5 cold auto
build/jepa-batch-pair build 14 8 128 512 5 cold auto
build/jepa-batch-pair build 14 8 128 512 5 cold auto --group=4
build/jepa-batch-pair build 14 8 128 1024 5 cold auto
build/jepa-batch-pair build 24 8 384 192 5 cold auto
build/jepa-batch-pair build 14 8 128 512 3 cold auto --profile
```

## Evicted worker files

The 8 × 8 grid uses batch four and width 64. The 14 × 14 and
24 × 24 grids use batch eight and widths 128 and 384. The group
counts steps per read per replica. The default supplies eight images
per side for these shapes. The 14 × 14 group-one and group-four rows
change this setting explicitly.

Rates count aggregate images/s across both devices, median of five
passes after one warmup. Share is the median of the five paired
streamed/resident ratios. IQR is the interquartile range of streamed
images/s. Need is resident images/s × grid side² × 48 in decimal MB/s.
Read MB is the process `read_bytes` delta per streamed pass, including
both GPUs. The checks include the final drain.

| Pair · grid · steps · group · layout | Auto | Resident | Share | IQR | Need MB/s | Read MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PRO 4500 · 8 · 1024 · 4 · loose | 16,017 | 16,209 | 98.61% | 10 | 49.8 | 16.78 |
| PRO 4500 · 8 · 1024 · 4 · indexed | 16,020 | 16,239 | 98.53% | 5 | 49.9 | 12.58 |
| PRO 4500 · 14 · 512 · 1 · loose | 23,816 | 24,291 | 98.04% | 17 | 228.5 | 50.33 |
| PRO 4500 · 14 · 512 · 1 · indexed | 23,815 | 24,212 | 98.39% | 22 | 227.8 | 38.54 |
| PRO 4500 · 14 · 512 · 2 · loose | 23,817 | 24,223 | 98.30% | 39 | 227.9 | 50.33 |
| PRO 4500 · 14 · 512 · 2 · indexed | 24,005 | 24,235 | 99.04% | 5 | 228.0 | 38.54 |
| PRO 4500 · 14 · 512 · 4 · loose | 23,789 | 24,177 | 98.51% | 36 | 227.5 | 50.33 |
| PRO 4500 · 14 · 512 · 4 · indexed | 23,981 | 24,203 | 99.08% | 25 | 227.7 | 38.54 |
| PRO 4500 · 14 · 1024 · 2 · loose | 23,723 | 24,026 | 98.69% | 30 | 226.0 | 100.66 |
| PRO 4500 · 14 · 1024 · 2 · indexed | 23,886 | 24,019 | 99.45% | 24 | 226.0 | 77.07 |
| PRO 4500 · 24 · 192 · 2 · loose | 4,656 | 4,638 | 100.55% | 6 | 128.2 | 44.04 |
| PRO 4500 · 24 · 192 · 2 · indexed | 4,650 | 4,613 | 100.92% | 36 | 127.5 | 42.47 |
| RTX 4000 · 8 · 1024 · 4 · loose | 5,051 | 5,107 | 98.88% | 2 | 15.7 | 16.78 |
| RTX 4000 · 8 · 1024 · 4 · indexed | 5,067 | 5,111 | 99.16% | 2 | 15.7 | 12.58 |
| RTX 4000 · 14 · 512 · 1 · loose | 3,896 | 3,937 | 98.49% | 28 | 37.0 | 50.33 |
| RTX 4000 · 14 · 512 · 1 · indexed | 3,854 | 3,902 | 98.81% | 2 | 36.7 | 38.54 |
| RTX 4000 · 14 · 512 · 2 · loose | 3,939 | 3,983 | 98.90% | 7 | 37.5 | 50.33 |
| RTX 4000 · 14 · 512 · 2 · indexed | 3,920 | 3,948 | 99.36% | 8 | 37.1 | 38.54 |
| RTX 4000 · 14 · 512 · 4 · loose | 3,854 | 3,875 | 98.84% | 35 | 36.5 | 50.33 |
| RTX 4000 · 14 · 512 · 4 · indexed | 3,834 | 3,860 | 99.34% | 1 | 36.3 | 38.54 |
| RTX 4000 · 14 · 1024 · 2 · loose | 3,819 | 3,858 | 99.00% | 2 | 36.3 | 100.66 |
| RTX 4000 · 14 · 1024 · 2 · indexed | 3,824 | 3,860 | 99.09% | 13 | 36.3 | 77.07 |
| RTX 4000 · 24 · 192 · 2 · loose | 510 | 511 | 99.69% | 2 | 14.1 | 44.04 |
| RTX 4000 · 24 · 192 · 2 · indexed | 505 | 507 | 99.82% | 0 | 14.0 | 42.47 |

### Sustained run on the PRO 4500s

We also ran 6,144 steps per pass with the 14 × 14 grid, width 128,
a batch of eight and two steps per read. Each pass covers
49,152 images across both GPUs, or 462.42 MB of RGB. One warmup
and three timed passes give 24,576 updates per replica for each
layout and build. All four runs finished with loss 0.15600471. The
last two columns show median p50 / p95 / p99 host preparation
times in µs for each GPU.

Linux charged 141.56 MB more storage reads per pass on the loose
layout. This matches three 4 KiB blocks per 9,408-byte file. The
four indexed shards delivered the same samples in the same order
and the observed read count matched the payload.

| Build | Layout | Auto | Resident | Share | IQR | Need MB/s | Read MB | Prep 0 | Prep 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| source | loose | 23,894 | 24,121 | 99.13% | 67 | 226.9 | 603.98 | 61.5 / 72.4 / 81.7 | 60.8 / 71.2 / 78.2 |
| source | indexed | 24,008 | 24,088 | 99.68% | 18 | 226.6 | 462.42 | 8.8 / 108.0 / 119.0 | 9.9 / 107.2 / 119.7 |
| packages | loose | 23,852 | 24,131 | 98.84% | 3 | 227.0 | 603.98 | 60.1 / 68.2 / 108.1 | 59.4 / 65.6 / 81.0 |
| packages | indexed | 23,966 | 24,037 | 99.74% | 5 | 226.1 | 462.42 | 8.2 / 103.8 / 107.1 | 9.4 / 104.2 / 108.4 |

```sh
build/jepa-batch-pair build 14 8 128 6144 3 cold auto
```

### Conda packages built on another host

We repeated the sustained run on a different PRO 4500 worker, using
MicroMojo `ac8b927` and the same reader and training code. We built
Flywheel `b08a116` and io_uring `64aeba9` on Ryzen and installed both
Conda packages on the worker. We checked both `.mojoc` hashes before
compilation. Neither library's source tree was present. The GPUs on
PCI buses 16 and CA shared NUMA node 0. They used host staging and
the `pread` fallback on overlay storage.

Loose files reached **22,270 images/s** against 22,627 resident
(98.48% paired share). Indexed shards reached **22,330 images/s**
against 22,490 resident (99.33%). Each streamed pass read 603.98 MB
loose or 462.42 MB indexed. Both layouts again finished at loss
0.15600471 after 24,576 updates per replica. Because the resident
rates also changed, use each worker's own control for comparison.

To repeat with two GPUs, put the MicroMojo source under `app/` in a
fresh Pixi workspace with both reader packages installed. Run from
the workspace root with a system C compiler. The first run checks
the uneven 2 + 3 split and a partial final read on tmpfs.

```sh
mkdir -p build
pixi run --locked mojo build -O3 -I app -I app/examples app/benchmarks/jepa_batch_pair.mojo -o build/jepa_batch_pair
build/jepa_batch_pair /dev/shm 8 5 64 37 2 warm auto --profile
build/jepa_batch_pair build 14 8 128 6144 3 cold auto
```

## Cached and explicit controls

The warm control used tmpfs and the same model. Each GPU held a
full copy of the input for the resident comparison.

| Pair · grid · steps · group · layout | Auto / resident | Share | Read MB |
| --- | ---: | ---: | ---: |
| PRO 4500 · 14 · 512 · 2 · loose | 23,982 / 24,186 | 99.16% | 0.00 |
| PRO 4500 · 14 · 512 · 2 · indexed | 24,016 / 24,164 | 99.39% | 0.00 |
| RTX 4000 · 14 · 512 · 2 · loose | 3,833 / 3,866 | 99.16% | 0.00 |
| RTX 4000 · 14 · 512 · 2 · indexed | 3,837 / 3,859 | 99.31% | 0.00 |

For each case below we ran the same five-pass command separately
with `auto`, `pread` and `mmap`. The last column compares the
streamed medians. When the automatic reader and explicit pread
both used positioned reads, their page advice could still differ.

| Pair · grid · steps · group · layout | Cache | Auto | pread | mmap | Auto / best |
| --- | --- | ---: | ---: | ---: | ---: |
| PRO 4500 · 8 · 1024 · 4 · loose | Cold | 16,017 | 15,949 | 15,910 | 100.42% |
| PRO 4500 · 8 · 1024 · 4 · indexed | Cold | 16,020 | 16,031 | 16,021 | 99.93% |
| PRO 4500 · 14 · 512 · 2 · loose | Cold | 23,817 | 22,684 | 23,347 | 102.01% |
| PRO 4500 · 14 · 512 · 2 · loose | Warm | 23,982 | 23,969 | 23,955 | 100.05% |
| PRO 4500 · 14 · 512 · 2 · indexed | Cold | 24,005 | 24,011 | 23,911 | 99.98% |
| PRO 4500 · 14 · 512 · 2 · indexed | Warm | 24,016 | 23,980 | 23,943 | 100.15% |
| PRO 4500 · 24 · 192 · 2 · loose | Cold | 4,656 | 4,648 | 4,640 | 100.16% |
| PRO 4500 · 24 · 192 · 2 · indexed | Cold | 4,650 | 4,641 | 4,632 | 100.20% |
| RTX 4000 · 8 · 1024 · 4 · loose | Cold | 5,051 | 5,059 | 5,048 | 99.84% |
| RTX 4000 · 8 · 1024 · 4 · indexed | Cold | 5,067 | 5,108 | 5,156 | 98.28% |
| RTX 4000 · 14 · 512 · 2 · loose | Cold | 3,939 | 3,892 | 3,846 | 101.20% |
| RTX 4000 · 14 · 512 · 2 · loose | Warm | 3,833 | 3,800 | 3,783 | 100.89% |
| RTX 4000 · 14 · 512 · 2 · indexed | Cold | 3,920 | 3,872 | 3,816 | 101.23% |
| RTX 4000 · 14 · 512 · 2 · indexed | Warm | 3,837 | 3,791 | 3,779 | 101.21% |
| RTX 4000 · 24 · 192 · 2 · loose | Cold | 510 | 508 | 506 | 100.44% |
| RTX 4000 · 24 · 192 · 2 · indexed | Cold | 505 | 506 | 505 | 99.80% |

## Preparing the following group

We compared the loop in MicroMojo `5084cf1` with the loop in
`60f0197` against the same Flywheel build. The only change to the
replica benchmark supplies the following slice of the request list
to `BatchFeed.prepare`. The reader can advise those pages for whole
files after the current read. Indexed requests are a control.

Each comparison ran the earlier loop, the new loop twice and the
earlier loop again. Each block used its own resident control, one
warmup and three measured cold passes of 512 steps at 14 × 14.
Shares are medians over six timed pairs per schedule. Parentheses
show the interquartile range in percentage points. The last columns
give p95 preparation times in µs for GPU 0 / GPU 1. Read MB was
unchanged within each comparison.

| Pair | Layout | Group | Earlier | Following | Earlier p95 | Following p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PRO 4500 | loose | 1 | 96.87% (1.12) | 97.70% (0.32) | 132.7 / 128.8 | 38.5 / 38.1 |
| PRO 4500 | loose | 2 | 96.62% (2.09) | 98.31% (0.29) | 304.4 / 242.0 | 69.6 / 69.0 |
| PRO 4500 | loose | 4 | 91.57% (5.13) | 98.55% (0.02) | 525.7 / 455.7 | 133.5 / 129.7 |
| PRO 4500 | loose | 8 | 87.65% (3.32) | 93.62% (0.85) | 784.9 / 690.7 | 326.9 / 316.3 |
| PRO 4500 | indexed | 1 | 98.40% (0.10) | 98.27% (0.12) | 90.2 / 85.1 | 91.5 / 84.4 |
| PRO 4500 | indexed | 2 | 98.91% (0.02) | 98.97% (0.11) | 103.0 / 96.8 | 104.6 / 96.7 |
| PRO 4500 | indexed | 4 | 99.03% (0.16) | 99.00% (0.12) | 118.5 / 114.1 | 116.3 / 115.8 |
| PRO 4500 | indexed | 8 | 98.10% (0.10) | 98.29% (0.11) | 221.7 / 141.8 | 225.4 / 139.5 |
| RTX 4000 | loose | 1 | 98.57% (0.12) | 98.47% (0.04) | 156.7 / 130.4 | 77.7 / 72.5 |
| RTX 4000 | loose | 2 | 99.09% (0.38) | 99.12% (0.05) | 202.6 / 200.3 | 143.3 / 139.7 |
| RTX 4000 | loose | 4 | 99.10% (0.14) | 98.98% (0.17) | 305.0 / 297.4 | 272.6 / 265.5 |
| RTX 4000 | loose | 8 | 99.30% (0.36) | 98.82% (0.15) | 549.5 / 524.4 | 664.6 / 659.2 |
| RTX 4000 | indexed | 1 | 98.94% (0.13) | 98.84% (0.07) | 205.5 / 200.8 | 203.0 / 200.7 |
| RTX 4000 | indexed | 2 | 99.36% (0.07) | 99.42% (0.21) | 219.5 / 219.9 | 220.8 / 219.5 |
| RTX 4000 | indexed | 4 | 99.28% (0.04) | 99.31% (0.07) | 246.3 / 247.0 | 246.5 / 247.0 |
| RTX 4000 | indexed | 8 | 99.28% (0.03) | 99.29% (0.07) | 476.6 / 295.3 | 482.6 / 293.7 |

The benefit was greatest on the faster pair. With two steps per
read on the PRO 4500s, loose-file throughput rose from 96.62% to
98.31% of resident and the p95 preparation time fell below 70 µs
on both GPUs. With four steps per read the gain was almost seven
percentage points. Indexed throughput moved by less than 0.2
percentage points at every group size.

On the RTX 4000s, preparing the next group already fit inside most
training steps. The p95 times fell at groups of one, two and four
steps with little change in throughput. At eight steps the p95 times
increased and throughput fell by 0.48 percentage points. Keeping the
default of two steps avoids the longer wait on both pairs.

We repeated the two-step comparison with device timestamps on the
PRO 4500s. These are medians of the six per-pass p50 / p95 / p99
gaps between device steps in µs. The reduction in host preparation
time appears only partly in the device gaps. Most of the host work
overlaps computation.

| Layout | GPU | Earlier gap | Resident | Following gap | Resident |
| --- | --- | ---: | ---: | ---: | ---: |
| loose | 0 | 8.4 / 10.6 / 15.3 | 3.7 / 4.9 / 5.1 | 7.8 / 10.6 / 11.8 | 4.0 / 4.9 / 5.0 |
| loose | 1 | 11.8 / 14.6 / 23.5 | 7.2 / 8.5 / 8.9 | 11.4 / 14.1 / 16.3 | 7.2 / 8.4 / 8.7 |
| indexed | 0 | 6.6 / 10.0 / 10.6 | 3.6 / 4.9 / 5.1 | 5.6 / 10.2 / 10.8 | 3.9 / 4.9 / 5.0 |
| indexed | 1 | 11.0 / 13.5 / 14.3 | 7.2 / 8.5 / 8.8 | 10.7 / 13.4 / 14.4 | 7.2 / 8.4 / 8.7 |

## Per-replica latency

Times are in µs. Distributions are the medians of the per-pass p50,
p95 and p99. We omit preparation p99 where there are fewer than 100
groups. Preparations run on the host and include I/O that can overlap
the GPU work. Host step includes dispatch, exchange and optimizer
launches. First step includes both initial preparations. Drain is the
time from the final submission to synchronized completion.

| Pair · grid · steps · group · layout | Host step | Prep 0 | Prep 1 | First prep 0 / 1 | First step | Drain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PRO 4500 · 8 · 1024 · 4 · loose | 247.5 / 256.2 / 263.0 | 41.1 / 52.1 / 117.9 | 41.4 / 49.7 / 69.5 | 95.9 / 136.4 | 573.6 | 4.3 |
| PRO 4500 · 8 · 1024 · 4 · indexed | 247.6 / 255.6 / 259.4 | 4.2 / 40.1 / 45.3 | 4.1 / 39.2 / 44.4 | 147.6 / 149.7 | 588.0 | 4.3 |
| PRO 4500 · 14 · 512 · 2 · loose | 332.6 / 337.9 / 383.0 | 60.8 / 70.3 / 77.6 | 59.7 / 69.7 / 77.9 | 624.8 / 854.1 | 1883.7 | 4.7 |
| PRO 4500 · 14 · 512 · 2 · indexed | 332.4 / 336.8 / 339.5 | 8.6 / 106.2 / 113.4 | 10.0 / 102.9 / 113.1 | 312.1 / 171.7 | 874.6 | 4.7 |
| PRO 4500 · 24 · 192 · 2 · loose | 1718.2 / 1740.1 / 1747.5 | 105.5 / 115.4 | 104.2 / 110.6 | 730.7 / 878.1 | 3323.6 | 41.6 |
| PRO 4500 · 24 · 192 · 2 · indexed | 1723.6 / 1747.0 / 1750.2 | 28.3 / 137.9 | 26.7 / 135.5 | 874.3 / 101.3 | 2714.7 | 42.2 |
| RTX 4000 · 8 · 1024 · 4 · loose | 786.9 / 809.6 / 818.1 | 119.6 / 149.0 / 154.8 | 110.8 / 174.1 / 180.9 | 161.3 / 126.4 | 1133.9 | 13.0 |
| RTX 4000 · 8 · 1024 · 4 · indexed | 783.9 / 805.1 / 809.6 | 11.5 / 101.2 / 107.5 | 10.8 / 95.0 / 103.0 | 236.3 / 228.1 | 1316.2 | 12.1 |
| RTX 4000 · 14 · 512 · 2 · loose | 2026.2 / 2043.3 / 2048.7 | 131.1 / 142.3 / 148.1 | 129.3 / 139.6 / 145.5 | 941.2 / 887.0 | 3974.9 | 59.0 |
| RTX 4000 · 14 · 512 · 2 · indexed | 2038.4 / 2057.3 / 2064.8 | 22.1 / 220.5 / 224.1 | 25.0 / 220.2 / 226.6 | 505.4 / 262.0 | 2859.8 | 48.2 |
| RTX 4000 · 24 · 192 · 2 · loose | 15679.1 / 15820.1 / 15954.6 | 208.1 / 222.1 | 207.7 / 217.5 | 1198.4 / 1162.7 | 16346.4 | 551.0 |
| RTX 4000 · 24 · 192 · 2 · indexed | 15802.9 / 15978.4 / 16002.7 | 50.2 / 253.9 | 52.6 / 247.0 | 1384.5 / 209.8 | 15567.4 | 558.7 |

The device traces come from three additional passes with timestamps
on each GPU. Step runs from one completion to the next. Gap measures
the time from the previous completion to the next start. No comparison
subtracts one GPU's clock from the other's.

| Pair · grid · steps · group · layout | GPU | Step | Resident step | Gap | Resident gap |
| --- | --- | ---: | ---: | ---: | ---: |
| PRO 4500 · 8 · 1024 · 4 · loose | 0 | 253.7 / 261.8 / 269.1 | 252.4 / 255.5 / 259.2 | 3.6 / 11.9 / 13.0 | 3.5 / 4.8 / 4.9 |
| PRO 4500 · 8 · 1024 · 4 · loose | 1 | 253.6 / 261.7 / 269.0 | 252.4 / 255.5 / 259.6 | 7.8 / 14.9 / 16.6 | 7.4 / 8.4 / 9.5 |
| PRO 4500 · 8 · 1024 · 4 · indexed | 0 | 253.6 / 260.4 / 262.8 | 252.1 / 256.7 / 258.8 | 3.4 / 10.3 / 11.6 | 3.4 / 4.5 / 4.7 |
| PRO 4500 · 8 · 1024 · 4 · indexed | 1 | 253.6 / 260.5 / 262.8 | 252.1 / 256.9 / 258.9 | 7.6 / 14.0 / 15.1 | 7.5 / 8.3 / 8.6 |
| PRO 4500 · 14 · 512 · 2 · loose | 0 | 339.6 / 345.3 / 373.5 | 336.9 / 340.0 / 341.6 | 7.6 / 10.6 / 12.8 | 3.8 / 4.9 / 5.2 |
| PRO 4500 · 14 · 512 · 2 · loose | 1 | 339.8 / 345.5 / 371.8 | 336.9 / 339.8 / 342.3 | 11.4 / 14.1 / 17.0 | 7.1 / 8.5 / 8.8 |
| PRO 4500 · 14 · 512 · 2 · indexed | 0 | 338.8 / 343.3 / 345.9 | 337.3 / 340.6 / 342.3 | 5.8 / 10.3 / 10.9 | 4.0 / 4.9 / 5.2 |
| PRO 4500 · 14 · 512 · 2 · indexed | 1 | 338.5 / 343.2 / 346.0 | 337.4 / 340.4 / 343.3 | 10.8 / 13.3 / 13.8 | 7.1 / 8.4 / 8.6 |
| PRO 4500 · 24 · 192 · 2 · loose | 0 | 1733.3 / 1752.5 / 1756.4 | 1741.7 / 1748.2 / 1749.7 | 9.0 / 15.8 / 17.7 | 1.1 / 1.2 / 1.2 |
| PRO 4500 · 24 · 192 · 2 · loose | 1 | 1732.8 / 1752.8 / 1756.6 | 1741.3 / 1747.7 / 1750.0 | 10.0 / 18.0 / 19.0 | 1.1 / 1.2 / 1.3 |
| PRO 4500 · 24 · 192 · 2 · indexed | 0 | 1733.8 / 1753.9 / 1758.5 | 1745.7 / 1750.6 / 1752.6 | 1.5 / 16.9 / 18.0 | 1.1 / 1.2 / 1.4 |
| PRO 4500 · 24 · 192 · 2 · indexed | 1 | 1734.1 / 1754.3 / 1758.8 | 1745.7 / 1751.1 / 1753.1 | 1.4 / 18.8 / 24.2 | 1.1 / 1.2 / 1.3 |
| RTX 4000 · 8 · 1024 · 4 · loose | 0 | 786.2 / 806.7 / 812.7 | 781.5 / 784.2 / 788.0 | 6.9 / 31.9 / 32.5 | 6.4 / 7.4 / 7.7 |
| RTX 4000 · 8 · 1024 · 4 · loose | 1 | 785.2 / 809.0 / 815.0 | 781.5 / 784.3 / 788.4 | 43.0 / 67.0 / 68.1 | 40.0 / 41.3 / 44.4 |
| RTX 4000 · 8 · 1024 · 4 · indexed | 0 | 782.4 / 800.4 / 803.0 | 781.2 / 783.5 / 786.2 | 6.7 / 30.3 / 31.3 | 6.4 / 7.4 / 7.7 |
| RTX 4000 · 8 · 1024 · 4 · indexed | 1 | 782.3 / 802.6 / 805.0 | 781.2 / 784.4 / 786.7 | 41.4 / 65.2 / 66.9 | 40.3 / 41.7 / 43.9 |
| RTX 4000 · 14 · 512 · 2 · loose | 0 | 2083.8 / 2101.8 / 2111.1 | 2061.7 / 2072.6 / 2078.8 | 3.3 / 16.2 / 17.5 | 1.2 / 2.0 / 2.1 |
| RTX 4000 · 14 · 512 · 2 · loose | 1 | 2083.3 / 2106.8 / 2115.8 | 2061.7 / 2074.6 / 2084.7 | 18.9 / 33.1 / 38.9 | 9.8 / 12.3 / 14.4 |
| RTX 4000 · 14 · 512 · 2 · indexed | 0 | 2097.5 / 2115.6 / 2120.0 | 2079.0 / 2091.6 / 2095.1 | 2.1 / 16.4 / 18.8 | 1.2 / 2.0 / 2.1 |
| RTX 4000 · 14 · 512 · 2 · indexed | 1 | 2097.4 / 2119.8 / 2124.5 | 2079.0 / 2093.4 / 2101.1 | 14.3 / 28.7 / 32.7 | 9.9 / 12.3 / 14.3 |
| RTX 4000 · 24 · 192 · 2 · loose | 0 | 15734.5 / 15944.6 / 16037.6 | 15696.4 / 15915.0 / 15926.4 | 2.1 / 34.0 / 36.0 | 1.6 / 2.1 / 2.1 |
| RTX 4000 · 24 · 192 · 2 · loose | 1 | 15730.6 / 15943.7 / 16039.9 | 15697.8 / 15919.1 / 15936.6 | 2.1 / 34.4 / 36.0 | 1.5 / 2.0 / 2.1 |
| RTX 4000 · 24 · 192 · 2 · indexed | 0 | 15794.4 / 15947.8 / 16009.7 | 15781.9 / 15937.3 / 15947.3 | 2.1 / 36.9 / 37.6 | 1.7 / 2.1 / 2.1 |
| RTX 4000 · 24 · 192 · 2 · indexed | 1 | 15794.2 / 15951.9 / 16006.8 | 15786.0 / 15943.6 / 15959.3 | 2.1 / 36.9 / 38.1 | 1.6 / 2.0 / 2.1 |

On the PRO 4500s, the loose 14 × 14 run had p99 gaps of 12.8 and
17.0 µs against resident gaps of 5.2 and 8.8 µs. The indexed run
had p99 gaps of 10.9 and 13.8 µs. Those intervals include scheduling,
input dependencies and the probes themselves.

## Precompiled packages

Each worker precompiled io_uring, Flywheel and MicroMojo locally and
then compiled the benchmark in a separate directory containing the
packages and consumer files. These are cold 14 × 14 runs, 512 steps
per pass. Cells give streamed / resident images/s and paired share.
The two and eight in the headers refer to steps per read.
The eight-step loose run on the PRO 4500s reached 93.19% of
resident. The two-step default reached 98.52% in the same build.

| Pair | Layout | Source, two | Packages, two | Packages, eight |
| --- | --- | ---: | ---: | ---: |
| PRO 4500 | loose | 23,817 / 24,223 (98.30%) | 23,863 / 24,212 (98.52%) | 22,601 / 24,200 (93.19%) |
| PRO 4500 | indexed | 24,005 / 24,235 (99.04%) | 23,971 / 24,165 (99.00%) | 23,716 / 24,172 (98.07%) |
| RTX 4000 | loose | 3,939 / 3,983 (98.90%) | 3,928 / 3,981 (98.65%) | 3,892 / 3,939 (98.77%) |
| RTX 4000 | indexed | 3,920 / 3,948 (99.36%) | 3,926 / 3,962 (99.07%) | 3,870 / 3,896 (99.33%) |
| A100 | loose | 11,031 / 11,458 (96.22%) | 10,983 / 11,345 (96.81%) | 10,638 / 11,464 (92.79%) |
| A100 | indexed | 10,952 / 11,513 (95.20%) | 10,903 / 11,342 (96.10%) | 10,863 / 11,473 (94.69%) |
| A40 | loose | 12,579 / 12,958 (96.81%) | 12,957 / 13,251 (97.58%) | 10,713 / 12,946 (82.26%) |
| A40 | indexed | 13,141 / 13,350 (98.04%) | 13,116 / 13,398 (97.90%) | 12,598 / 13,088 (96.14%) |

The earlier A100 80 GB PCIe pair used Flywheel `34ed115` and
MicroMojo `5084cf1`. The A40 pair used `fa9962f` and `5084cf1`.
Both had eight CPU threads, 32 GiB of RAM, overlay storage, queue
setup denied and host-staged exchange. The A100s reported NODE and
the A40s SYS. Neither ran the later following-group change in the
table above. Their rates should not be used to estimate the benefit
of that change across hardware.

### One-device fallback control

To check the separate single-device scheduling path on the same
workers, we used one GPU with the 8 × 8 grid, batch four, width 64,
2,048 steps and one step per read. The five timed passes and warmup
give 12,288 updates per model. The same rate and share notation applies.

| One GPU | Build | Single | Loose | Indexed |
| --- | --- | ---: | ---: | ---: |
| PRO 4500 | source | 21,321 / 21,246 (100.34%) | 21,210 / 21,451 (98.87%) | 21,207 / 21,452 (98.86%) |
| PRO 4500 | packages | 21,460 / 21,460 (99.99%) | 21,225 / 21,459 (98.91%) | 21,222 / 21,463 (98.88%) |
| RTX 4000 | source | 5,535 / 5,541 (99.86%) | 5,492 / 5,495 (99.93%) | 5,453 / 5,435 (100.34%) |
| RTX 4000 | packages | 5,623 / 5,597 (100.36%) | 5,556 / 5,535 (100.18%) | 5,505 / 5,489 (99.94%) |

```sh
build/jepa-batches build 8 4 64 2048 1 5 cold auto
```

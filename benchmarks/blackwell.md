# RTX PRO 4500 Blackwell kernels

[Original windows](results/blackwell-products-before.csv.gz) · [Updated windows](results/blackwell-products.csv.gz) ·
[Instruction counts](results/blackwell-mma.csv) · [Harness](products.mojo) · [cuBLAS](blas_reference.mojo)

GPULab cluster 104, Xeon w5-3535X, GPU 1, logical CPUs 17 and 37,
driver 615.71.09, PyTorch 2.8.0+cu128 runtime image, Mojo 1.3.0 and
MAX 26.8.0. The GPU exposed 82 multiprocessors. A second GPU on the
same host ran independent comparisons with its own CPU affinity.

## Comparing the same arithmetic

Each entry gives **µs for NN / NT / TN**. The first three columns use
medians. The last gives nearest-rank p95 for the updated kernels.
Each trial rotates the modes across seven synchronized windows of
eight products. Three trials alternate the binaries. The harness checks
every output against cuBLAS on dyadic inputs before timing.

Both BF16 measurements start with FP32 data, round each operand once
and accumulate into FP32. The reference uses a conversion kernel and
`cublasGemmEx` with its default algorithm. Reference times come from
the updated binary. The archives also include prepacked multiplication,
conversion and packing in isolation.

| Type and side | Before, `3648193` | Updated, `968dab6` | cuBLAS | Updated p95 |
|---|---:|---:|---:|---:|
| FP32 1,024 | 76.07 / 79.00 / 73.59 | 76.06 / 79.04 / 73.63 | 80.90 / 93.19 / 71.96 | 76.57 / 79.59 / 74.00 |
| FP32 2,048 | 502.48 / 522.34 / 459.82 | 484.90 / 513.12 / 458.98 | 491.15 / 580.00 / 475.94 | 489.60 / 516.14 / 460.80 |
| FP32 4,096 | 4130.41 / 4553.99 / 4344.72 | 4083.81 / 4272.30 / 3979.21 | 4095.00 / 4833.84 / 4025.02 | 4114.21 / 4289.48 / 4000.74 |
| BF16 1,024 | 23.65 / 23.37 / 24.13 | 19.62 / 19.39 / 20.05 | 21.90 / 22.13 / 22.06 | 19.79 / 19.48 / 20.39 |
| BF16 2,048 | 143.31 / 149.08 / 137.66 | 129.82 / 129.63 / 130.06 | 138.90 / 141.75 / 138.80 | 131.35 / 130.82 / 131.22 |
| BF16 4,096 | 1137.35 / 1138.08 / 1148.37 | 1044.96 / 1028.92 / 1056.40 | 1074.64 / 1085.08 / 1069.95 | 1050.75 / 1032.74 / 1062.89 |

All 12 medians at 2,048 and 4,096 met the 95% cuBLAS throughput
target. The smallest margin over cuBLAS was 0.27% at 4,096 FP32 NN,
within the spread of the windows. The 1,024 FP32 path stayed unchanged.
Its TN median trailed cuBLAS by 2.3%. These results cover one GPU and
one cuBLAS algorithm. We did not measure a hardware peak.

### Where the gains came from

[BF16](../micromojo/_mma.mojo) uses a three-stage ring for 128×128
outputs. Two 48 KiB blocks fit the shared memory budget on one SM.
The dispatcher requires a padded reduction of at least 512, both
output dimensions divisible by 128 and enough blocks to cover at
least half the real SM count. It avoids adding padding for a 96-row
panel when a 128-row kernel can consume the operands directly.
At 2,048 NT, packing fell from 25.93 to 14.75 µs even though the
prepacked multiply rose from 109.15 to 112.86 µs. At 4,096 NN
the prepacked multiply fell from 919.30 to 824.16 µs. The component
times use separate windows and need not sum to the combined median.

All seven packed kernels in the binary contained HMMA and LDGSTS.
These are static counts. The [BF16 replay test](../tests/test_bf16.mojo)
changes the operands and residuals under capture and checks both
gradients. It also checks two distinct batches with a 1,031-wide
reduction padded in the packed inputs.

[FP32](../micromojo/_gemm.mojo) reorients aligned, reused panels from
2,048 rows and columns up, subject to the configured scratch budget.
It keeps the regular register tile when the left input is transposed.
Packing a 4,096-square product requires 64 MiB for NN and 128 MiB
for NT. The benchmark gives each process a 256 MiB cache. With too
small a budget the dispatcher uses the direct layout. Captures keep
their own buffers, so this budget does not cap total GPU memory.

## Effect on image prediction

[Full-step windows](results/blackwell-jepa-panels.csv.gz) · [Checks](results/blackwell-jepa-panels.checks.csv)

At batch four, width 768 and 576 patches the updated mixed encoder went
from **590.22 to 564.14 µs**, prediction from **487.90 to 463.98 µs**
and the complete training step from **2,350.47 to 2,273.32 µs**.
The training p95 moved from 2,372.03 to 2,286.77 µs. Across all nine
[width and length combinations](jepa-precision.md#rtx-pro-4500-blackwell)
the geometric mean gains were just 1.006× for inference and 1.005×
for training. Most small projections follow the same path as before.

All 251,982,866 values in the two-update and inference snapshots
matched the earlier BF16 build bit for bit. Both precisions also
matched their own eager runs exactly on replay. The 14,049,402
cross-precision differences outside the FP32 band remain.

## Rectangular products and short optimizer lists

[Whole-step windows](results/blackwell-short-adamw.csv.gz) · [Initial reference sweep](gpulab-steps.md#rtx-pro-4500-blackwell)

The initial reference sweep found two regressions over `8952468`.
We isolated them on GPU 0 with logical CPUs 16 and 36, using 128
replay iterations per window. Each column gives a median in µs over
21 windows. All five programs ran once per trial. Trial two reversed
the order and trial three moved the first program to the end.

| Training, batch | Original | New tiles | Short AdamW | ReLU fold only | Both folds + short AdamW |
|---|---:|---:|---:|---:|---:|
| Residual 1,024 | 195.62 | 191.82 | 191.93 | 192.38 | 192.26 |
| MLP 1,024 | 112.71 | 104.53 | 104.57 | 104.52 | 104.63 |
| Ragged MLP 127 | 47.13 | 43.05 | 43.06 | 43.05 | 43.05 |
| CNN 16 | 30.77 | 32.79 | 30.76 | 32.80 | 30.76 |
| Decoder 4 | 90.67 | 86.34 | 86.36 | 86.33 | 86.38 |

Two changes in `5be915d` affect the MLPs. At 1,024 × 256 outputs
and K = 512 the 32 × 64 panel took 16.43 µs versus 20.53 µs for
32 × 32. At 768 × 256 outputs and the same K, the smaller panel
still led at 15.15 versus 16.12 µs. That puts the switch between
96 and 128 full panels on 82 SMs. With ragged inputs, 127 × 513
outputs and K = 255, the 32-row tile took 6.19 µs versus 8.26 µs
for 16 rows. At 127 × 257 with K = 513 the 16-row tile won. These
isolated product timings used seven windows of 60 calls. In the full
run the two throughput-batch inference medians went from 41.00 to
34.87 µs and 16.41 to 16.40 µs relative to the original package.

For CNN training, a CUDA activity trace found 20 kernels in the
forward and backward graph and one separate optimizer kernel. One
experiment combined ReLU backward with the bias gradient reduction.
It saved a launch and added work to each reduction thread. A second
variant also did this for GELU. Neither improved on reducing the
optimizer's argument list alone, so both folds were discarded.
`9655763` retains one optimizer launch and passes at most four sets
of pointers when only two to four parameters remain. Its replay
matched the short-list prototype across all 18,053,586 saved values.

To repeat the retained versions build the current replay harness
with each package as in the [step instructions](gpulab-steps.md#reproduce-the-gpu-run).
Use `8952468`, `5be915d` and `9655763`, running each as
`CUDA_VISIBLE_DEVICES=0 taskset -c 16,36 build/replay 128 all`.
The archive prefixes each harness row with trial and build.

## Partial rows and short grids

[Raw windows](results/blackwell-rectangles.csv.gz) · [Products](rectangles.mojo) · [Scorer](run_rectangles.py)

In the 196-patch encoder a batch of four produces 784 rows. Only the
last 16 rows fall outside complete 128-row tiles. The previous FP32
schedule switched the entire product to scalar loads. At `be73201`
the final panel zeros absent rows of A and skips their stores. The
other matrix can still use vector copies. The wide 8×16 register
tile retains its original requirement for full rows of untransposed A.

At `35b53aa` a 64×128 panel also covers products where halving the rows
per block fills one or two waves without splitting the reduction.
For example, 784 × 768 outputs require 42 square tiles, or 78 of these
panels on 82 SMs. A 784 × 1,536 output has 84 square tiles, just over
one wave, or 156 panels. This schedule applies to NN products only.

We tested these changes on GPU 1 of GPULab 104C with logical CPUs 17
and 37. The groups contain 360 products with partial rows, 297 with
aligned rows and 203 from narrower matrices, including their applicable
transposes. Each binary checked all 682,257,744 FP32 outputs against
cuBLAS on dyadic inputs in every trial. All matched exactly. The GEMM
suite also passed memory and synchronization checks at `35b53aa`.

The table gives geometric means of **baseline time divided by measured
time** at the median and p95. Each product has three trials of seven
synchronized windows with 28 calls per window. The order of the groups
and binaries changes between trials. The last column gives the lowest
median ratio in each group.

| Group | Partial rows only vs `939a527` | With 64×128 vs `939a527` | With 64×128 at p95 | Wins | Minimum |
|---|---:|---:|---:|---:|---:|
| Partial | 1.1770× | 1.1818× | 1.1825× | 290/360 | 0.9936× |
| Aligned | 0.9948× | 0.9979× | 0.9966× | 161/297 | 0.9544× |
| Narrow | 1.1633× | 1.1639× | 1.1626× | 178/203 | 0.9789× |
| All | 1.1075× | 1.1108× | 1.1102× | 629/860 | 0.9544× |

The slowest relative case was the aligned NT product with 256 rows,
1,024 columns and reduction length 1,024. It took 33.61 µs after both
changes, up from 32.07 µs.

In a [second rotation](results/blackwell-rectangles-aligned.csv.gz)
we kept the baseline and both changes, then added `94ee0ef` as
`rfinal`. Complete 32×64 panels now issue unconditional copies.
The same NT case took 32.30, 33.86 and 32.24 µs respectively. Across
the 297 aligned products the median ratio reached 1.0006×, with a
minimum of 0.9845×. Across all 860 products the final build won 625
medians and reached 1.1115× at the median and 1.1111× at p95. The
lowest ratio was 0.9822×. Every trial passed the same exhaustive
output checks. The GEMM suite again passed memory and synchronization
checks with zero errors and zero leaked bytes.

To rescore, run `python3 benchmarks/run_rectangles.py benchmarks/results/blackwell-rectangles.csv.gz`.
To repeat the experiment, expose the image's cuBLAS libraries and use
the current benchmark source with each package. For the second rotation
use `rctrl1:939a527 rhalf1:35b53aa rfinal:94ee0ef` and change the
binary list and output path accordingly.

```bash
export CUDA_VISIBLE_DEVICES=1
for pair in rctrl1:939a527 rmask1:be73201 rhalf1:35b53aa; do
    name=${pair%:*}
    mkdir -p build/"$name"-src
    git archive "${pair#*:}" micromojo | tar xf - -C build/"$name"-src
    pixi run --locked mojo build -O3 -I build/"$name"-src benchmarks/rectangles.mojo -o build/"$name"
done
taskset -c 17,37 python3 benchmarks/run_rectangles.py build/rows.csv.gz \
    --binaries build/rctrl1 build/rmask1 build/rhalf1
```

## Rectangular BF16 projections

[Raw windows](results/blackwell-rectangles-bf16.csv.gz) · [Initial resources](results/blackwell-rectangles-before.csv) ·
[Updated resources](results/blackwell-rectangles-after.csv) · [Instructions](results/blackwell-rectangles-mma.csv)

The BF16 sweep uses the same three trials, seven windows and 28 calls
per window as the FP32 sweep. It includes operand conversion, optional
transposition, padding and FP32 output stores. The three groups vary
the row count. The first two also exercise transposed left operands,
which move the varying dimension into the reduction. Each binary
checked all 363,184,128 outputs per trial exactly against cuBLAS.
The dyadic inputs are exact in BF16 and every partial sum fits in FP32.

At `ecb93c8`, a partial packing tile can move four elements per lane
when both dimensions are multiples of four. Invalid vectors write
zeros into the padded destination. For odd output widths, indexing
each lane at compile time also removes the stack allocation in the
store code. The original 32, 64 and 96 square kernels with bounds
checks used 32, 128 and 288 bytes of stack per thread respectively.
At `a4144ef` complete columns have a separate path that checks only
the rows. All ten tiled kernels now emit HMMA instructions and report
zero stack bytes. This is a static compiler resource count.

The table gives geometric means of the baseline median divided by
each new median. The final three columns use the latter build.

| Group | Packing and odd widths | With complete columns | p95 ratio | Wins | Minimum |
|---|---:|---:|---:|---:|---:|
| Partial | 1.0461× | 1.0546× | 1.0515× | 215/240 | 0.9554× |
| Aligned | 1.0087× | 1.0077× | 1.0080× | 134/240 | 0.9626× |
| Odd | 1.0121× | 1.0272× | 1.0230× | 109/120 | 0.9805× |
| All | 1.0242× | 1.0302× | 1.0282× | 458/600 | 0.9554× |

The largest relative slowdown was NT at 196 × 384 with reduction
length 48, from 3.94 to 4.12 µs. The [BF16 suite](../tests/test_bf16.mojo)
passed on CPU and GPU, including the four additional batched cases.
Compute Sanitizer reported no leaks, memory errors or synchronization
errors with the same configuration as the other device checks below.

```bash
export CUDA_VISIBLE_DEVICES=1
for pair in mxbase:8d3eac6 mxvec:ecb93c8 mxfinal:a4144ef; do
    name=${pair%:*}
    mkdir -p build/"$name"-src
    git archive "${pair#*:}" micromojo | tar xf - -C build/"$name"-src
    pixi run --locked mojo build -O3 -I build/"$name"-src benchmarks/rectangles.mojo -o build/"$name"
done
taskset -c 17,37 python3 benchmarks/run_rectangles.py build/mixed-rows.csv.gz \
    --bf16 --binaries build/mxbase build/mxvec build/mxfinal
python3 benchmarks/instructions.py build/mxfinal --match _mma__mma --resources
python3 benchmarks/instructions.py build/mxfinal --match _mma__mma
python3 benchmarks/run_rectangles.py benchmarks/results/blackwell-rectangles-bf16.csv.gz
```

### Odd row counts with a contiguous inner axis

The [next rotation](results/blackwell-rectangles-outer.csv.gz)
uses `mxbase:8d3eac6`, `mxfinal:a4144ef` and `mxflex:61bab32` in
that order with the same commands and a new output file. Only the
contiguous axis of each source needs to be a multiple of four. That
condition aligns the start of every physical row and the batch stride.
Transposing the source changes which dimension needs the check.

On the 120 odd-row shapes this improved 113 medians over `a4144ef`
and raised throughput by 1.048× on geometric mean. Across all 600
products the new build reached 1.041× the initial throughput, with
467 wins and a p95 ratio of 1.038×. Every trial again matched cuBLAS
exactly. Small launches varied across runs. The largest relative
regression was NN at 515 × 384 with reduction length 48, at 4.44 µs
versus 4.08 µs initially and 4.00 µs with the preceding build.

## Short image attention

[Raw windows and checksums](results/blackwell-attention-short.csv.gz) · [Harness](attention.mojo) ·
[Dense reference](../tests/test_attention.mojo)

The original schedule used row kernels whenever either sequence had
fewer than 128 tokens. In the 196-patch model, a batch of four with
12 heads still has 4,704 independent queries in the visible encoder.
Sharing the key and value panels within a block can pay for the extra
synchronization even at these lengths.

At `7de4aa6` the SM120 dispatcher allows short attention tiles for
unmasked, unshared heads when there are at least 24 queries and 32
keys, and at least as many keys as queries. The initial minimum number
of query rows per SM was 16 for 32-channel heads and 8 for 64-channel
heads. These rules changed 228 of the 448 shapes below.

On GPU 1 we varied the batch (1 or 4), number of heads (2, 4, 6, 8,
12, 16 or 24), width (32 or 64) and 16 pairs of query and key lengths.
Each graph replay runs either forward or forward and its complete
reverse pass. Three trials each timed seven windows of 32 calls.
Ratios are geometric means of earlier time divided by measured time.

| Shapes | Forward median | Forward p95 | Wins | With reverse median | With reverse p95 | Wins |
|---|---:|---:|---:|---:|---:|---:|
| All | 1.766× | 1.768× | 332/448 | 1.706× | 1.706× | 330/448 |
| Changed | 3.061× | 3.067× | 228/228 | 2.858× | 2.856× | 228/228 |

With four images and 12 heads of width 64, self-attention over 98
visible patches fell from 57.22 to 18.49 µs forward and from 182.97
to 65.22 µs with reverse. The largest relative regression was in an
unchanged row kernel at 72 queries and keys with four images and four
heads of width 32, from 6.36 to 8.25 µs. Five forward and three reverse
measurements on the unchanged path fell below 95% of baseline throughput.

Build `benchmarks/attention.mojo` at `72603c3` with `-O3` and
`-I` pointing to the package at `94ee0ef` for `shortbase` and
`7de4aa6` for `shortsafe`. Use the same GPU and CPU affinity as the
matrix products.

```bash
export CUDA_VISIBLE_DEVICES=1
for order in 'shortbase shortsafe' 'shortsafe shortbase' 'shortbase shortsafe'; do
    for binary in $order; do
        for batch in 1 4; do
            taskset -c 17,37 build/"$binary" short 32 "$batch"
        done
    done
done
```

The archive prepends the trial and binary to each emitted row. Check
the mean squares of the output and all three gradients separately
from the timing windows. The unit test also compares individual values
and gradients to a dense implementation.

### Fewer rows per multiprocessor

[Three-build windows and checksums](results/blackwell-attention-cutoff.csv.gz) · [Runner](short_attention.py)

At `6e0508f` the minimum for these short unmasked cases fell to four
query rows per SM at width 64 and eight at width 32. The 82-SM device
can now tile a batch of four 64-patch images with two wide heads
(512 query rows). The long-sequence, causal and shared-head rules
are unchanged. We retimed the same control and first schedule alongside
the new one. The table compares the control with the new schedule.

| Shapes | Forward median | Forward p95 | Wins | With reverse median | With reverse p95 | Wins |
|---|---:|---:|---:|---:|---:|---:|
| All | 1.878× | 1.877× | 383/448 | 1.846× | 1.843× | 370/448 |
| Initial tiled set | 3.049× | 3.047× | 228/228 | 2.863× | 2.854× | 228/228 |
| Additional tiles | 1.393× | 1.402× | 82/83 | 1.525× | 1.527× | 83/83 |
| Unchanged | 1.005× | 1.001× | 73/137 | 0.999× | 0.998× | 59/137 |

The one slower tiled forward had 121 queries, 363 keys and six
32-channel heads at batch one. It went from 11.02 to 12.44 µs.
Three reverse cases on the unchanged path fell below 95% of baseline.
All 2,240 output and gradient mean squares agreed within the FP32
bound across builds and trials.

Build the two binaries above and `shortlow` at `6e0508f`. The runner
checks the three trials of each binary and reports both median and
p95 ratios. For the grouped rows, two 32-channel query rows count
as one 64-channel row.

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python3 -S benchmarks/short_attention.py \
    build/short.csv.gz --sms 82 --binaries build/shortbase build/shortsafe build/shortlow
python3 -S benchmarks/short_attention.py benchmarks/results/blackwell-attention-cutoff.csv.gz --sms 82
```

### Narrow heads with longer keys

[Cutoff sweep](results/blackwell-attention-boundary.csv.gz) · [Original grid](results/blackwell-attention-single.csv.gz)

The 121-query regression motivated a second grid. It fixes batch one
and samples 330 shapes between the old and new cutoffs with up to 1,024
keys. Each build ran three trials of seven windows with 48 calls per
window. The width-32 forward at `f2dd84f` assigns one query to each of
16 teams if every block can run in a single wave of 82 blocks. When
that split adds a wave, the kernel still uses two queries per team.
The reverse kernels did not change.

On GPU 0 the table compares the new build to `6e0508f`. Ratios are
geometric means of the old latency divided by the new latency.

| Shapes | Forward median | Forward p95 | Wins | With reverse median | With reverse p95 | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Width 32, one wave | 1.166× | 1.165× | 168/168 | 1.061× | 1.060× | 168/168 |
| Width 32, extra wave | 1.000× | 1.000× | 5/18 | 0.996× | 0.997× | 8/18 |
| Width 64, unchanged | 0.997× | 0.997× | 62/144 | 0.996× | 0.999× | 67/144 |

Across all 330 cases the gains over the earlier row kernel at
`7de4aa6` were 1.661× forward and 1.832× with reverse. There was one
loss. At 112 queries, 1,024 keys and six narrow heads the forward took
23.86 µs in the row kernel, 30.75 µs with two queries per team and
24.65 µs with one. All 1,650 mean squares passed. The larger differences
on the unchanged width-64 path included one forward and four reverse
medians below 95% of the throughput at `6e0508f`.

GPU 1 repeated the original 448 shapes against `94ee0ef`, with 32 calls
per window. Forward improved by 1.898× and forward with reverse by
1.852×. All 2,240 mean squares passed. The tiled path won 310/311
forwards and 311/311 with reverse. The 121-query, 363-key case still
lost on this device (10.97 to 12.34 µs). GPU 0 measured 12.25 to
10.35 µs against its row control in the cutoff sweep. The other two
forward and five reverse medians below 95% on GPU 1 used unchanged
kernels.

A [repeat of the 448 shapes on GPU 0](results/blackwell-attention-single-repeat.csv.gz)
also lost that forward, 10.59 to 12.32 µs. Its forward with reverse
improved from 41.71 to 32.80 µs. The reversal between the two grids
on the same GPU makes the point result sensitive to the benchmark
conditions. The full-grid geometric means were close on both cards.
GPU 0 measured 1.895× forward and 1.851× with reverse, with 309/311
and 311/311 wins on tiled shapes. All 2,240 mean squares passed.

Build `benchmarks/attention.mojo` at `4ff7dfd` with the packages at
`7de4aa6` (`boundaryhi`), `6e0508f` (`boundarylo`), `f2dd84f` (`boundary`)
and `94ee0ef` (`shortbase`). The two boundary controls used the same
loop as standalone entry points. Use the runner at `9433d24`.

```bash
CUDA_VISIBLE_DEVICES=0 taskset -c 16,36 python3 -S benchmarks/short_attention.py \
    build/boundary.csv.gz --boundary --binaries build/boundaryhi build/boundarylo build/boundary
python3 -S benchmarks/short_attention.py benchmarks/results/blackwell-attention-boundary.csv.gz \
    --boundary --control boundarylo
CUDA_VISIBLE_DEVICES=1 taskset -c 17,37 python3 -S benchmarks/short_attention.py \
    build/single.csv.gz --sms 82 --binaries build/shortbase build/boundary
```

## Local crops and long weight gradients

The multi-crop encoder runs at two resolutions. Six local crops of
four patches and two global views of 16 patches at batch 512 create
3,072 and 1,024 independent sequences. Their weight gradients reduce
12,288 and 16,384 activation rows respectively.

These FP32 measurements used GPU 0 on GPULab 104B, an RTX PRO 4500
Blackwell with 82 SMs, driver 615.71.09 and a Xeon w5-3535X. The runner
used CPUs 10 and 30. Each build ran three times in alternating order,
with seven synchronized windows per process after warmup. Ratios divide
the control latency by the candidate latency for each shape and take
the geometric mean. The timings here isolate operators.

### Attention within one crop

At `563cb51` one warp handles all four rows of an unmasked head of
width 32 or 64. Width 32 also fits eight rows. Group r holds the
query, key and value at position r. In round i it visits key r XOR i.
The same exchange sends the softmax derivative back to the owner of the
key. That owner accumulates dK and dV while the query owner accumulates
dQ. The reverse pass recomputes probabilities in registers and saves
neither scores nor row statistics. Longer short sequences can share a
16-key panel across queries once there are enough independent rows.
Grouped heads, causal masks and partial cache prefixes keep their
existing schedules.

[Raw replay windows and checksums](results/blackwell-attention-crops.csv.gz)
compare `sstock` at `fbede19` with `sws2` at `563cb51`. Each window
averages 16 calls. The full grid includes unequal lengths and partial
tiles from 3 to 32 tokens at nine batch sizes. The last column times
the forward pass and all three input gradients together.

| Head width | Tokens | Cases | Forward | Forward + VJP |
|---:|---:|---:|---:|---:|
| 32 | 4 | 9 | 3.03× | 3.82× |
| 32 | 8 | 9 | 2.46× | 2.50× |
| 32 | 16 | 9 | 2.50× | 2.37× |
| 64 | 4 | 9 | 2.15× | 2.40× |
| 64 | 8 | 9 | 1.25× | 1.22× |
| 64 | 16 | 9 | 1.62× | 1.70× |
| Both | All | 234 | 1.476× | 1.527× |

Forward won 205 of 234 medians and the paired pass won 208. The p95
ratios were 1.469× and 1.523×. The lowest median ratios were 0.985×
and 0.957×. The sweep checks mean squares for each output and each
input gradient. [Dense tests](../tests/test_attention.mojo) compare
elements, including partial gradients and repeated backward calls.

Two control runs on the 448 longer shapes and 330 shapes near the SM
cutoffs gave geometric means between 0.9976× and 1.0017×. Some individual
latencies varied much more. At 72 queries, 72 keys, 16 heads of width
32 and batch one, the forward medians were 4.25 and 6.20 µs in the
first run. Reversing the initial order gave 4.25 µs for both. One
forward case in the longer grid and one VJP case in each grid fell
below 0.95× in both runs. These lengths use the same dispatch as before.
To repeat the controls, replace `--crops` below with `--sms 82` or
`--boundary --sms 82` and choose a new archive each time.

### Weight gradients across crops

At `7c5a3f7` the transposed-left FP32 product can reuse both inputs
across a 64² or 128² output tile and split the sample axis to fill the
device. One block per SM sets the split budget. The last K slice and
partial output panels keep four-wide transfers with bounds checks.
The dispatch counts K elements per SM across the original 32² tiles.
It requires at least 640 for a 64² tile or 4,608 for a 128² tile, and
at least 75% or 87.5% useful output area respectively.

Each window covers 28 products, including any scratch allocation,
partial writes and merge. `vrbctrl` uses the product implementation
before `7c5a3f7`. `vrtna` includes the new split policy. The inputs
are dyadic fractions whose partial sums fit exactly in FP32. Every
trial checked all 274,384,128 outputs per build against cuBLAS.

| Grid and raw data | Shapes | Median | p95 | Wins | Shapes switching kernels | Median on those shapes |
|---|---:|---:|---:|---:|---:|---:|
| [Up to 131,072 samples](results/blackwell-reduction-long.csv.gz) | 336 | 1.369× | 1.368× | 294 | 253 | 1.518× |
| [Shorter reductions](results/blackwell-reduction.csv.gz) | 288 | 1.030× | 1.030× | 131 | 38 | 1.257× |
| [Output edges](results/blackwell-reduction-edges.csv.gz) | 288 | 1.039× | 1.038× | 166 | 42 | 1.298× |

All 333 products switching kernels were faster. The other 579 include
the slowest relative median, 0.975× at 128 × 256 × 1,536. The
[GEMM tests](../tests/test_gemm.mojo) also check batched partial
panels, scaling and bias. Both the attention and GEMM tests passed
Compute Sanitizer memcheck with full leak checking, initcheck and
synccheck with the MAX pool disabled as in [sanitize.sh](sanitize.sh).

Use the harnesses at `7c5a3f7` with the locked toolchain. The control
package at `fbede19` has the same GEMM as `563cb51`.

```bash
export CUDA_VISIBLE_DEVICES=0
for rev in fbede19 563cb51 7c5a3f7; do
    mkdir -p build/"$rev"
    git archive "$rev" micromojo | tar -xf - -C build/"$rev"
done
for pair in fbede19/sstock 563cb51/sws2; do
    pixi run --locked mojo build -O3 -I build/"${pair%/*}" -I examples -I benchmarks \
        benchmarks/attention.mojo -o build/"${pair#*/}"
done
taskset -c 10,30 python3 -S benchmarks/short_attention.py build/crops.csv.gz \
    --crops --binaries build/sstock build/sws2
for pair in fbede19/vrbctrl 7c5a3f7/vrtna; do
    pixi run --locked mojo build -O3 -I build/"${pair%/*}" -I examples -I benchmarks \
        benchmarks/rectangles.mojo -o build/"${pair#*/}"
done
for grid in reduction-long reductions reduction-edges; do
    taskset -c 10,30 python3 -S benchmarks/run_rectangles.py build/"$grid".csv.gz \
        --"$grid" --binaries build/vrbctrl build/vrtna
done
```

## Repeat checks after the image optimizations

[Five workloads](results/blackwell-classic-repeat.csv.gz) · [Square products](results/blackwell-products-repeat.csv.gz)

GPU 0 and CPUs 16 and 36 repeated [the original five workloads](gpulab-steps.md#after-tuning-the-rectangular-products-and-adamw)
and the [same-precision cuBLAS comparison](#comparing-the-same-arithmetic)
at `6e0508f`. The two archives prepend trial and binary name to each
raw row. We rotated the binaries across three trials, with seven
synchronized windows of 64 replays or eight square products each.

In [replay](replay.mojo), `rclassic` and `rf` are FP32 at `939a527` and
`6e0508f`. The mixed pair `rbb` and `rbf` use `94ee0ef` and `6e0508f`
with `-D BF16=1`. All 18,053,586 snapshot values in each pair matched
bit for bit. FP32 throughput ratios against the earlier build were
1.0014× for training and 1.0028× for inference. Mixed ratios were
0.9966× and 1.0001×. The largest slowdown was mixed ragged MLP
training, 33.97 to 34.86 µs.

For square products `prdclassic` is `939a527` and `pf` is `6e0508f`.
All products passed the dyadic input check. These are cuBLAS median
time divided by Mojo median time from `pf`, including operand
conversion in both BF16 times.

| Side | FP32 NN | FP32 NT | FP32 TN | BF16 NN | BF16 NT | BF16 TN |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1.075 | 1.174 | 0.977 | 1.116 | 1.143 | 1.100 |
| 2,048 | 1.029 | 1.129 | 1.038 | 0.980 | 0.999 | 0.982 |
| 4,096 | 1.003 | 1.133 | 1.013 | 1.027 | 1.050 | 1.012 |

All 12 larger cases again met the 95% target. Unlike the first test
on GPU 1, cuBLAS led all three BF16 layouts at 2,048 on this device.
The largest gap was 139.03 versus 141.91 µs for NN.

## Device checks

The aggregate suite at `9655763` passed on the host CPU and GPU.
Each ran 57 probes, 114 AdamW updates and 514 directional gradient
checks. The maximum absolute directional errors were 0.001103 on CPU
and 0.000727 on GPU, rounded up. Both the isolated package tests and
the compiled two-device gradient consumer passed. The two GPUs agreed
on all replica checks for the image and LeJEPA models with uneven
batches, using automatic selection and explicit staging.

Compute Sanitizer 2025.3.1.0 reported zero errors and zero leaked bytes
for these runs with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0`,
as in [the sanitizer script](sanitize.sh).

| Program | Revision | Arguments |
|---|---|---|
| [Attention](../tests/test_attention.mojo) | `757a7a9` | All cases |
| [GEMM](../tests/test_gemm.mojo) | `5be915d` | All cases |
| [Replay](replay.mojo), FP32 and mixed | `9655763` | `2 all` |
| [Mixed image prediction](jepa_steps.mojo) | `757a7a9` | `replay 1 14 2 selected --width 384` |

Both attention and GEMM also passed `synccheck`. The full attention
`racecheck` exceeded a 125-second limit. On a second reservation of the
same host, an unfiltered `racecheck` ran all three new partial-tile
cases to completion. It reported zero hazards, errors and warnings.
To repeat that narrower run, import `compare` from
[`test_attention`](../tests/test_attention.mojo) with `-I tests` and
call it on a GPU with the three configurations below. Each call checks
both forwards and two reverse passes against the dense oracle.

| Queries | Keys | Head width | Query heads | KV heads | Causal |
|---:|---:|---:|---:|---:|---|
| 509 | 239 | 64 | 4 | 2 | No |
| 1,021 | 287 | 64 | 4 | 2 | No |
| 223 | 753 | 64 | 8 | 4 | No |

With the library at `6e0508f`, the complete CPU and Blackwell runs each
passed 59 probes, 118 AdamW steps and 546 directional derivative checks.
The maximum accepted errors remained below 0.001103 on CPU and
0.000727 on GPU. The CPU-only build also passed. The isolated package
and compiled two-device gradient consumer passed again.

The full BF16 and attention tests passed Compute Sanitizer `memcheck`,
`initcheck` and `synccheck` with the same allocator setting. The image
test including three changing-mask replays passed `memcheck` and
`initcheck`. All three memory checks reported zero leaked bytes.
An unfiltered `racecheck` on the following short attention cases
reported zero hazards, errors and warnings. Use the same `compare`
helper as above with noncausal attention and one KV head per query head.

| Queries | Keys | Head width | Heads |
|---:|---:|---:|---:|
| 24 | 32 | 64 | 16 |
| 49 | 147 | 64 | 4 |
| 49 | 147 | 32 | 16 |
| 64 | 192 | 32 | 6 |
| 98 | 98 | 64 | 4 |
| 98 | 196 | 64 | 4 |

After the one-query change at `f2dd84f` the full CPU, GPU and
CPU-only builds passed again with the same counts and maximum
derivative errors. The complete attention tests passed `memcheck`
(zero leaked bytes), `initcheck` and `synccheck`. A separate
`racecheck` on all three new dense comparisons reported zero
hazards, errors and warnings. These use batch two, width 32,
one KV head per query head and no mask. The
[driverless build](h200.md#checking-other-cuda-targets) assembled
all 376 kernels for `sm_120a`.

| Queries | Keys | Heads |
|---:|---:|---:|
| 121 | 363 | 3 |
| 112 | 1,024 | 3 |
| 98 | 1,024 | 4 |

## Reproduce

Use the [locked GPU environment](reproduce.md#gpulab-storage), the
harness at `968dab6`, and the image's cuBLAS and disassembly tools.

```bash
export CUDA_VISIBLE_DEVICES=1
for rev in 3648193 968dab6; do
    mkdir -p build/"$rev"
    git archive "$rev" micromojo | tar -xf - -C build/"$rev"
    pixi run --locked mojo build -O3 -I build/"$rev" benchmarks/products.mojo -o build/products-"$rev"
    pixi run --locked mojo build -O3 -I build/"$rev" -I examples -D BF16=1 \
        benchmarks/jepa_steps.mojo -o build/mixed-"$rev"
done
for rev in 3648193 968dab6 968dab6 3648193 3648193 968dab6; do
    taskset -c 17,37 build/products-"$rev" 8 >> build/products-"$rev".csv
done
python benchmarks/instructions.py build/products-968dab6 --match _mma
pixi run --locked mojo build -O3 -I build/3648193 -I examples benchmarks/jepa_steps.mojo -o build/jepa-steps
taskset -c 17,37 python benchmarks/jepa_precision.py build/panels.csv.gz \
    --before-bf16 build/mixed-3648193 --bf16 build/mixed-968dab6 --scratch /dev/shm
```

The raw product archives prepend the trial number to each emitted row.

# Kernel measurements

[Whole steps](steps.md) decide the framework comparison. The following
experiments isolate causes, including the cost of transposes, materializing
attention scores and launching a kernel per derivative. [Raw timings](results/kernels.csv.gz)
contain all seven measured windows in microseconds per call and their
median. [Live bytes](results/live.csv) and [commands](reproduce.md#isolate-kernels)
are separate. The same source runs on all five devices. The BF16 Tensor Core
comparison and hardware counters use the RTX 5090.

The portable measurements below come from an earlier five-device run.
The RTX product and counter tables incorporate the later Tensor Core
schedules. They measure isolated operations. The [full-step report](steps.md)
lists the changes that came after the five-device comparison.

## Backward fusion and bandwidth

[This chain](fusion.mojo) computes `tanh(0.75*x + 0.125)` six times, then
propagates a supplied gradient. Each measurement synchronizes on both sides
of the forward and on both sides of the backward. The RTX processes 2²⁵
elements, the other devices 2²⁴. Times below are medians in milliseconds.
The speedup column compares reverse passes only.

| Device | Eager fwd | Fused fwd | Eager reverse | Fused reverse | Reverse gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ryzen | 65.987 | 5.024 | 64.963 | 7.735 | 8.40× |
| Intel | 67.074 | 8.587 | 70.977 | 10.058 | 7.06× |
| M2 CPU | 11.339 | 8.138 | 13.730 | 9.755 | 1.41× |
| M2 GPU | 8.565 | 2.140 | 10.480 | 2.142 | 4.89× |
| RTX | 2.132 | 0.182 | 2.611 | 0.266 | 9.82× |

Effective GB/s counts useful FP32 payload per element. Assignment and
forward each read and write one value (8 bytes). Reverse reads the input
and the seed and writes a gradient (12). AdamW reads a gradient and reads
and writes weight and both moments (28). The denominator for the 90%
target is `x.assign(seed)` in this benchmark. Caches, writes and synchronization
make these rates different from physical DRAM throughput.

| Device | Copy | Forward | Reverse | AdamW | At least 90% of copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ryzen | 34.3 | 26.7 | 26.0 | 34.4 | 1/3 |
| Intel | 25.0 | 15.6 | 20.0 | 36.0 | 1/3 |
| M2 CPU | 146.2 | 16.5 | 20.6 | 158.7 | 1/3 |
| M2 GPU | 149.0 | 62.7 | 94.0 | 147.5 | 1/3 |
| RTX | 1481.4 | 1477.3 | 1514.0 | 1513.7 | 3/3 |

Nsight Systems counted 26 RTX launches for the eager chain and 4 for
the fused version, including two fills in each. Nsight Compute counted
the following traffic during backward only with cache flushing off.

| Reverse | Launches | DRAM read, bytes | DRAM write, bytes |
| --- | ---: | ---: | ---: |
| Eager | 12 | 2,428,213,760 | 1,375,877,120 |
| Fused | 1 | 268,463,104 | 111,345,920 |

The chain clears both targets on RTX with 12× fewer reverse launches and
10.02× less off-chip traffic. The fused reverse reached 89.9% of
sustained DRAM throughput and 10.6% of SM throughput. This kernel remains
bandwidth limited. The optimizer issues one update per trainable tensor.
Hardware traffic counters on the other devices are unmeasured.

## Fused losses

The [loss benchmark](fusion.mojo) alternates eager and fused equations
on the same FP32 inputs. Each entry is the speedup for **8,192 / 1,048,576**
elements including gradient reset, loss and backward. Both paths use
the same scaled reductions. The target stays frozen. Binary cross-entropy
uses two softplus terms to preserve the gradient at large positive logits.

| Device | L1 | Binary cross-entropy | Poisson NLL |
| --- | ---: | ---: | ---: |
| Ryzen | 6.90× / 5.94× | 5.99× / 7.20× | 4.35× / 4.19× |
| Intel | 5.18× / 4.63× | 6.62× / 7.72× | 3.13× / 3.64× |
| M2 CPU | — / — | — / — | — / — |
| M2 GPU | — / — | — / — | — / — |
| RTX | 3.11× / 3.43× | 3.56× / 3.80× | 2.59× / 3.14× |

## FP32 matrix products

Each cell gives **NN / NT / TN** for square FP32 matrices. T transposes
that operand. `2n³` counts a multiply and add as two operations. Each
[Mojo](matrices.mojo) and [Python](matrices.py) product checks every output
against an exact periodic oracle. References use the fastest measured
PyTorch or tinygrad median per layout. The PyTorch CPU sweep uses 4 and 8
threads on M2, 8 and 16 on x86. Tinygrad CPU uses its default settings.
We capped tinygrad CPU at 2048³ after single products took seconds. The
4096³ CPU comparison therefore uses PyTorch only. Times include dispatch
and synchronization.
The last column counts layouts reaching 95% of the reference.

| Device | Size | micromojo TFLOP/s | Reference TFLOP/s | ≥95% |
| --- | ---: | ---: | ---: | ---: |
| Ryzen | 2048 | 1.07 / 1.12 / 0.92 | 1.32 / 1.41 / 1.21 | 0/3 |
| Ryzen | 4096 | 1.05 / 1.09 / 0.90 | 1.23 / 1.25 / 1.13 | 0/3 |
| Intel | 2048 | 0.71 / 0.71 / 0.36 | 0.51 / 0.54 / 0.56 | 2/3 |
| Intel | 4096 | 0.39 / 0.39 / 0.37 | 0.59 / 0.59 / 0.79 | 0/3 |
| M2 CPU | 2048 | 2.36 / 2.58 / 2.15 | 2.35 / 2.59 / 1.96 | 3/3 |
| M2 CPU | 4096 | 2.22 / 2.34 / 2.15 | 2.22 / 2.35 / 1.88 | 3/3 |
| M2 GPU | 2048 | 3.26 / 4.00 / 3.82 | 5.12 / 4.87 / 5.40 | 0/3 |
| M2 GPU | 4096 | 4.18 / 4.22 / 4.09 | 5.74 / 5.95 / 5.58 | 0/3 |
| RTX | 2048 | 68.21 / 65.01 / 74.81 | 70.41 / 54.06 / 71.16 | 3/3 |
| RTX | 4096 | 77.64 / 70.45 / 84.67 | 78.32 / 65.95 / 83.23 | 3/3 |

## RTX Tensor Cores

[Products](products.mojo) rotates eight modes. Each window averages
four calls. The table compares micromojo with cuBLAS GemmEx in matched
pairs. Packed BF16 uses ready operands on both sides. Full BF16 includes
both FP32 conversions, layout preparation and the product. cuBLAS gets a
paired vector conversion into preallocated buffers. All outputs and
accumulators use FP32. Every mode that returns a product checks every
entry on exact dyadic inputs. As above, each triple is NN / NT / TN.

| Mode | Size | micromojo TFLOP/s | cuBLAS TFLOP/s | ≥95% | ≥85% rated |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2048 | 73.6 / 62.9 / 78.6 | 73.7 / 62.9 / 79.0 | 3/3 | 0/3 |
| FP32 | 4096 | 77.2 / 60.6 / 82.3 | 79.1 / 62.6 / 80.6 | 3/3 | 0/3 |
| Packed BF16 | 2048 | 204.2 / 209.1 / 209.0 | 201.4 / 210.4 / 210.5 | 3/3 | 3/3 |
| Packed BF16 | 4096 | 238.2 / 238.4 / 235.9 | 233.5 / 231.8 / 229.0 | 3/3 | 3/3 |
| Full BF16 | 2048 | 183.4 / 184.3 / 189.3 | 182.9 / 190.5 / 190.0 | 3/3 | 3/3 |
| Full BF16 | 4096 | 199.7 / 197.8 / 198.1 | 196.0 / 196.0 / 195.0 | 3/3 | 3/3 |

The [NVIDIA Blackwell whitepaper, table 3](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47)
rates this GPU at 104.8 FP32 and 209.5 dense BF16 TFLOP/s with FP32
accumulation at nominal boost. Clocks varied. Results above the nominal rating
are possible. A separate counter sample below uses the observed clock.
Peak fractions for the other processors are unmeasured.

The next table isolates preparation and its effect on achieved throughput.
The last column deliberately compares a **full** product with cuBLAS
given **ready** inputs, showing the penalty of starting in FP32.

| Size | Pack µs | Paired cast µs | Full vs ready cuBLAS |
| --- | ---: | ---: | ---: |
| 1024 | 4.6 / 5.0 / 4.4 | 4.1 / 3.9 / 4.1 | 88.9% / 81.9% / 91.2% |
| 2048 | 12.6 / 12.1 / 9.9 | 12.4 / 11.5 / 11.5 | 91.0% / 87.6% / 90.0% |
| 4096 | 123.2 / 127.7 / 122.5 | 116.4 / 146.5 / 116.7 | 85.6% / 85.3% / 86.5% |

For short products, each window averages 48 calls. The first column
of times uses micromojo's direct kernel including conversion. The last
two give cuBLAS converted inputs or charge it for conversion.

| Width | Direct µs | Ready cuBLAS µs | Cast + cuBLAS µs |
| --- | ---: | ---: | ---: |
| 128 | 2.15 / 2.13 / 2.12 | 3.97 / 3.90 / 3.88 | 6.08 / 6.11 / 6.00 |
| 256 | 3.59 / 3.05 / 3.52 | 3.83 / 4.22 / 4.27 | 5.98 / 6.18 / 6.60 |

### A linear layer in training

The `trace` mode runs `Linear[.bfloat16]` twice with FP32 weights, bias,
input and incoming gradient. Distinct constant dyadic inputs
give exact analytical checks of every output and all three gradients.
Nsight Compute measured the second call's three matrix kernels in
execution order. Values in the last three columns are **forward / dX / dW**.
The clocks and warp occupancy are in [the counter data](results/linear.csv).
These single observations are diagnostic. The timing comparisons above
use separate, unprofiled runs.

| Width | Tensor instructions per product | Duration µs | Tensor pipe active | DRAM throughput |
| --- | ---: | ---: | ---: | ---: |
| 128 | 1,024 | 2.8 / 2.3 / 3.0 | 0.6% / 0.8% / 0.6% | 4.1% / 5.0% / 3.2% |
| 256 | 8,192 | 3.9 / 4.5 / 4.8 | 3.5% / 3.0% / 2.8% | 7.9% / 6.8% / 9.5% |
| 1024 | 524,288 | 16.4 / 15.0 / 14.9 | 52.0% / 57.1% / 57.4% | 26.4% / 30.4% / 27.8% |
| 2048 | 4,460,544 | 85.2 / 82.6 / 82.5 | 85.5% / 88.1% / 88.2% | 21.8% / 25.1% / 21.8% |
| 4096 | 34,080,768 | 565.0 / 565.3 / 564.9 | 96.9% / 97.2% / 97.2% | 11.4% / 13.3% / 13.4% |

At 128³ and 256³ the Tensor Core kernel converts from FP32 in registers,
without a packing launch or any temporary operand buffers. It still runs
few enough instructions for launch latency and parallelism to matter.
The 96×96 tile pads 2048 to 2112 and 4096 to 4128 in the two output
dimensions. The counted dense `m16n8k16` instructions include those
edges. Useful TFLOP/s excludes them. The table below divides useful
throughput by 170 SMs × 512 BF16 FLOP/cycle at the clock sampled by
Nsight Compute for each product. The forward kernel adds the bias.

| Width | Useful TFLOP/s | Fraction of clock-adjusted peak | ≥85% |
| --- | ---: | ---: | ---: |
| 128 | 1.5 / 1.8 / 1.4 | 0.6% / 0.7% / 0.5% | 0/3 |
| 256 | 8.6 / 7.5 / 6.9 | 3.4% / 3.0% / 2.7% | 0/3 |
| 1024 | 130.8 / 143.4 / 143.7 | 51.5% / 56.6% / 56.9% | 0/3 |
| 2048 | 201.6 / 207.9 / 208.2 | 79.9% / 82.4% / 82.5% | 0/3 |
| 4096 | 243.2 / 243.1 / 243.3 | 95.1% / 95.3% / 95.4% | 3/3 |

A separate Nsight Systems trace of the second 4096-wide call measured
about 110 / 111 / 112 µs to prepare operands and 566 / 563 / 563 µs
for the products. Bias gradient reduction took another 57 µs.
Packing still consumes about one sixth of the time even when the
matrix kernels use over 90% of the tensor pipe.

## Attention work and storage

One FP32 head has width 64. Each time includes the forward and seeded
reverse pass in milliseconds. Dense and online have the same unrestricted
attention semantics. Causal and the 64-token causal window restrict which
keys each query can see. The final column is the larger of the two ratios
when doubling the windowed sequence from 512 to 1,024 to 2,048 tokens.

| Device | Dense 2048 | Online 2048 | Causal 2048 | Window 512 | 1024 | 2048 | Worst doubling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ryzen | 9.916 | 16.282 | 7.810 | 0.167 | 0.262 | 0.481 | 1.83× |
| Intel | 13.404 | 32.423 | 19.300 | 0.364 | 0.312 | 1.179 | 3.78× |
| M2 CPU | 6.699 | 28.765 | 14.494 | 0.304 | 0.525 | 0.978 | 1.86× |
| M2 GPU | 2.531 | 5.204 | 3.741 | 0.422 | 0.343 | 0.442 | 1.29× |
| RTX | 0.161 | 0.302 | 0.290 | 0.024 | 0.024 | 0.029 | 1.23× |

Peak live tensor storage in MiB includes input and output tensors,
upstream and parameter gradients where applicable, and workspace owned
by micromojo. It excludes allocator reservations, internal library
workspaces and on-chip memory. Values are from a separate uncached run.
The two memory diagnostics agreed on all 48 attention cases where both
ran. Only the weak-reference observer ran on Metal.

| Device | Online 512 | 1024 | 2048 | Dense 2048 | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ryzen | 1.006 | 2.012 | 4.023 | 83.000 | 20.63× |
| Intel | 1.006 | 2.012 | 4.023 | 83.000 | 20.63× |
| M2 CPU | 1.006 | 2.012 | 4.023 | 83.000 | 20.63× |
| M2 GPU | 1.006 | 2.012 | 4.023 | 84.000 | 20.88× |
| RTX | 1.006 | 2.012 | 4.023 | 83.000 | 20.63× |

All five meet the 2.1× storage growth and 8× reduction targets. The
online path stores three FP32 scalars per query row in addition to
the eight width-64 tensors Q, K, V, Y and their gradients. It regenerates
scores twice in backward. This trade can cost more time than dense GEMMs.
A fixed window also reduces arithmetic work.

## Two trainable examples

Each entry is the speedup of **forward / forward plus backward** over
the example's own expanded implementation at that length. Timing excludes
creating dense masks. [The benchmark](latent.mojo) compares outputs and
gradients of the inputs and every parameter before measuring. A value
below 1 means the expanded implementation was faster. These are different
models and neither is a drop-in approximation to the unrestricted case above.

[Latent attention](../examples/ramp_latent.mojo) shares a rank-28
representation across four heads at width 128, moves the key projection to
the query and applies the value projection to the attention result. This
changes the cache and avoids expanding K and V. Full-sequence work still
grows quadratically.

| Device | 64 | 256 | 1024 |
| --- | ---: | ---: | ---: |
| Ryzen | 1.64× / 1.61× | 1.68× / 1.60× | 1.69× / 2.02× |
| Intel | 1.69× / 1.64× | 1.45× / 1.25× | 1.59× / 1.67× |
| M2 CPU | 1.04× / 1.03× | 1.67× / 1.35× | 1.47× / 1.26× |
| M2 GPU | 1.52× / 1.73× | 1.49× / 1.78× | 1.64× / 1.57× |
| RTX | 1.53× / 1.48× | 1.61× / 1.55× | 1.64× / 1.54× |

[Compressed attention](../examples/ramp_compressed.mojo) combines
a causal window with learned per-channel summaries of completed blocks.
A sigmoid gate mixes two separately normalized results. At width `D=64`
and block size `R=ceil(sqrt(T))`, attention work per sequence in both
directions is `O(D T (R + T/R))`, or `O(D T^1.5)`. The projections add
`O(T D²)`. Storage is linear in T in the online version. Short contexts
can be dominated by projections, dispatch and reductions.

| Device | 128 | 512 | 2048 |
| --- | ---: | ---: | ---: |
| Ryzen | 1.20× / 1.15× | 1.43× / 1.31× | 4.39× / 4.01× |
| Intel | 1.14× / 1.18× | 1.65× / 1.56× | 5.03× / 4.88× |
| M2 CPU | 1.15× / 0.99× | 1.31× / 1.09× | 2.17× / 1.96× |
| M2 GPU | 1.10× / 1.13× | 1.18× / 1.24× | 1.71× / 2.12× |
| RTX | 1.18× / 1.15× | 1.13× / 1.13× | 1.51× / 1.12× |

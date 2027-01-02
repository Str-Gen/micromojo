# micromojo

Train a network and run inference with the same Mojo source on CPU and GPU.
micromojo has dense tensors, first-order reverse-mode autodiff, layers and
optimizers. Its API borrows from [tinygrad](https://docs.tinygrad.org/tensor/).
Mojo specializes the kernels at compile time. There is no separate JIT.

```sh
pixi run --locked test              # CPU and any GPU the compiler detects
pixi run --locked test-cpu          # explicit accelerator-free build
pixi run --locked test-package      # isolated compiled consumers
pixi run --locked ramp -- cpu
pixi run --locked ramp -- gpu       # requires a GPU
pixi run --locked ramp -- gpu 38 42 49
pixi run --locked ramp -- gpu jepa  # just the 15 visual prediction probes
pixi run --locked ramp -- gpu jepa 49 58 59
pixi run --locked ramp -- gpu jepa 54 60
pixi run --locked bench-jepa -- replay 24 14 4 selected
pixi run --locked bench-jepa -- replay 16 24 4 selected --width 768 --blocks 8
pixi run --locked bench-lejepa -- 8
```

The lockfile pins Mojo 1.3.0 and MAX 26.8.0. The suite includes 60 small
[training probes](#architecture-ramp). See the [JEPA measurements](benchmarks/jepa.md#fp32-at-a-glance),
[two-GPU results](benchmarks/data_parallel.md#image-prediction-on-two-h200-nvls),
[complete GPULab steps](benchmarks/gpulab-steps.md),
[A100 kernels](benchmarks/a100.md), [H200 kernels](benchmarks/h200.md),
[Ada results](benchmarks/ada.md), [Blackwell kernels](benchmarks/blackwell.md)
and [five-device scorecard](benchmarks/steps.md)
for full-step times, correctness checks and bottlenecks. The
[persistent engineering prompt](docs/astra.md) sets the performance targets.

## Use the Linux x86-64 package

See the [0.1.0 public API and release notes](docs/release-0.1.0.md) for
the supported interfaces and experimental features. Build and test the
Conda package from the checkout with these commands.

```sh
pixi run --locked -e packaging conda-build
bash scripts/check_conda.sh      # fresh CPU project
bash scripts/check_conda.sh gpu  # require GPU and compare with CPU
```

The script creates a temporary Pixi project using the local `build/conda`
channel. In that project the classifier runs with `pixi run mojo run demo.mojo`
without any source include path.

## Train a classifier

Save this program as `demo.mojo` and run
`pixi run --locked mojo run -I . demo.mojo` from the repository root.

```mojo
from micromojo import AdamW, Device, Dual, Linear, RNG, Tensor, cross_entropy, fused


def smooth[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x * (x * 1.5).sigmoid()


def main() raises:
    var device = Device()  # Use Device.gpu() to require a GPU.
    var rng = RNG(42)
    var x = rng.uniform([4, 8], -1, 1, device, requires_grad=False)
    var labels = Tensor[.int32]([0, 1, 2, 1], [4], device)
    var hidden = Linear(8, 16, device, rng)
    var head = Linear(16, 3, device, rng)
    var params = hidden.parameters()
    params.extend(head.parameters())
    var opt = AdamW(params, lr=3e-3)

    def predict() raises {imm} -> Tensor[.float32]:
        return head(fused[smooth](hidden(x)))

    for _ in range(2):
        opt.zero_grad()
        var loss = cross_entropy(predict(), labels)
        loss.backward()
        opt.step()
        print(loss.item())

    with device.no_grad():
        print(predict().values())
```

The two dense layers share one stream. Each `Tensor[dtype]` is a handle
to contiguous storage of rank at most six. Copies share the graph node.
`detach()` shares the storage and drops the graph. Use `loss.backward()`
for a scalar or `y.backward(dy)` for a vector–Jacobian product with an
incoming gradient of the same shape, dtype and device. Contributions from
shared weights and repeated calls accumulate at leaves until `zero_grad()`.
`x.is_leaf()` checks whether a tensor has no backward operation. Pair it
with `x.requires_grad()` to identify a tracked leaf.
Each leaf has its own mutable gradient, even if a reverse rule passes
the same value to two parents or returns a view of the incoming gradient.
For two GPU replicas, see the optional [gradient averaging example](benchmarks/data_parallel.md).

Both `x.maximum(y)` and the `max` reduction split gradients equally among tied
maxima. Comparisons `eq` and `gt` produce untracked masks.
Finish backward before overwriting a value needed by a live graph.

`fused[smooth]` takes a Mojo function on `Dual` values. It evaluates the
whole expression in one forward kernel and recomputes its local derivatives
in one reverse kernel. It also accepts two equal-shaped inputs. Use
`gelu(x, bias=b.copy())` or `fused[smooth](x, bias=b.copy())` to add a
last-axis bias. The addition runs inside the activation even for uneven
row widths. Backward reduces the same input gradient for the bias.
`fused[expr, mean=True]` folds the expression into a mean reduction and
broadcasts the scalar seed directly in backward. This is how `mse_loss`,
`l1_loss`, `smooth_l1_loss`, `bce_with_logits` and `poisson_nll` avoid storing their
pointwise intermediates. See [fusion](micromojo/fusion.mojo)
and [examples with finite differences](tests/test_fusion.mojo).
Combining a bias and `mean=True` materializes the sum before the reduction.

Both `Linear` and `Conv2d` accept a compile-time function of the product
and broadcastable bias. With `comptime F = Tensor[.float32]`, use
`layer[combine=F.add_relu](x)` to combine the bias and ReLU in one pass
and share the masked gradient in backward. This also works with
`layer[.bfloat16, combine=F.add_relu](x)`. A convolution passes the product
to the function before converting it back to NCHW, so use pointwise functions.
When pooling follows a convolution, skip the intermediate transpose with
`max_pool2d[nhwc_input=True](layer[combine=F.add_relu, nhwc_output=True](x))`.
The convolution still takes NCHW and the pool returns NCHW. The disjoint
2×2 pool reads the NHWC patches directly in both directions.

Ordinary tensor expressions are eager. `Tensor.map[f]` and `Tensor.cast`
produce untracked values.

For an operation with its own reverse rule, use
`y.with_vjp([x.copy()], backward)`. The returned tensor shares the values
of `y` and uses the supplied inputs as its parents. Define a module-level
function taking the result, incoming gradient and detached input list. Return
one optional untracked gradient per input, in order, matching its shape and
device. Use `None` for an input that receives no contribution.
[The selective scan](examples/ramp_scan.mojo) shows how to combine this
hook with a Mojo kernel. Its use of `unsafe_empty` and `unsafe_ptr` requires
writing every element before reading it and keeping the owning tensors alive
through submission on the same stream.

## Devices and execution

[CI](.github/workflows/ci.yml) runs `pixi run --locked test-cpu` and
`pixi run --locked test-package` on Linux x86-64. The second check runs a
consumer outside the source tree. The `micromojo-linux-64` artifact includes
the precompiled module, its SHA256 checksum and the source commit.

`Device()` uses MAX's CPU context. `Device.gpu()` requires an accelerator.
Use `comptime if gpu_target_available():` before compiling accelerator-only
work. This tests MAX's target table, including an explicit
`--target-accelerator=none` build. `device.gpu_context()` returns a handle
to the same accelerator stream and raises on a CPU device. Complete work
on that stream before reusing borrowed storage.
Copies of a device share stream, inference mode and optional storage cache.
For inference with trainable weights, `with device.no_grad():` suppresses
new graph edges and saved tensors. `device.grad_enabled()` stays false
until the outermost scope ends. Set `training=False` separately on
stateful or stochastic layers. `item()` and `values()` synchronize and
copy to the host. Keep them out of the training loop when measuring speed.

For short CPU steps, measure the runtime's worker settings on your machine.
On the Ryzen 9 5950X the fastest configuration tested here used
`MODULAR_ENABLE_AFFINITY=true MODULAR_THREAD_BUSY_WAIT_US=2000`. Busy
waiting keeps workers active between launches and uses CPU time. The
[benchmark runner](benchmarks/run_steps.py) measures the defaults too.

`Device.gpu(cache_bytes=64 << 20)` or `Device(cache_bytes=64 << 20)`
retains up to 64 MiB in at most 32 exact-size FP32 buffers. The default is
zero. A buffer becomes reusable when the last tensor, view and saved graph
reference releases it. Stream ordering lets the next kernel write it without
a host synchronization. The budget limits retained buffers. Live tensors
and the MAX allocator's reserves can exceed it.

| Source | Responsibility |
|---|---|
| [device](micromojo/device.mojo) | Storage, stream scopes, SIMD chunks, cooperative row kernels and optional device graphs |
| [tensor](micromojo/tensor.mojo) | Graph traversal, elementwise ops, reductions, movement, matrix products and image patches |
| [fusion](micromojo/fusion.mojo) | Compile-time pointwise expressions and their derivatives |
| [GEMM](micromojo/_gemm.mojo) and [MMA](micromojo/_mma.mojo) | FP32, mixed-precision, batched and grouped products |
| [rows](micromojo/_rows.mojo) and [attention](micromojo/_attention.mojo) | Normalization, log probabilities, indexed loss and tiled attention |
| [nn](micromojo/nn.mojo) | Layers, pooling, routing, activations and losses |
| [optim](micromojo/optim.mojo) | SGD, Muon, LARS, Adam, AdamW, LAMB, clipping and OneCycle |
| [random](micromojo/random.mojo) | SplitMix64 for initialization, shuffling and reproducible device draws |

## Tensor movement

`x.narrow(axis, start, length)` takes a contiguous range along an axis.
`x.select(axis, index)` removes that axis. Starts and positions are zero-based.
`x.split(size, axis=0)` returns consecutive blocks, including a shorter final
block if needed. `Tensor.cat(parts, axis=0)` joins along an existing axis and
`Tensor.stack(parts, axis=0)` inserts a new one. Negative axes count from the end.

For `x` shaped `[B, N, D]` and same-device Int32 `ids` shaped `[P, Q]`,
`x.gather(ids, axis=1)` has shape `[B, P, Q, D]`. The entire ID shape replaces
the axis, with the same selection for every batch. The adjoint
`updates.scatter_add(ids, N, axis=1)` sums into a zeroed `[B, N, D]` tensor.
Both axes refer to the rank of the tensor containing the length-`N` axis.
The default axis is 0, so `table.gather(token_ids)` is an embedding lookup.

IDs outside `[0, N)` gather zeros and contribute nothing to scatter-add.
IDs receive no gradients. Keep their contents unchanged until backward finishes.
Repeated destinations use atomic addition, so floating-point summation order
can vary. Run `pixi run --locked test-movement` for CPU and available GPU checks.

## Neural network compositions

Import functions from `micromojo.nn`. The layers also live at the package root.

- `sigmoid`, `tanh`, `softplus`, `silu`, `gelu` (tanh approximation), `mish`,
  `softsign`, `elu` and `selu` track gradients. Use `leaky_relu(x, slope)` for
  a scalar slope or `prelu(x, slope)` for a broadcastable trainable tensor.
  Both follow the ramp's zero subgradient at the origin.
- `layer_norm`, `rms_norm` and `l2_norm` default to the last axis. All add
  epsilon inside the square root. `LayerNorm(width, device)` learns scale
  and bias. `RMSNorm(width, device)` learns scale alone.
- `batch_norm(x)` uses current statistics across every axis except channel 1.
  `BatchNorm(channels, device)` also learns scale and bias. Calling the layer
  updates running means and population variances with a default batch weight
  of 0.1. Use `layer(x, training=False)` to read those averages without updates.
- `Embedding(vocab_size, width, device, rng)` initializes an FP32 table
  uniformly within ±1/√width. Int32 IDs of shape `[B, T]` yield `[B, T, width]`.
- `softmax` and `log_softmax` subtract the row maximum. On the last
  axis of an FP32 tensor they use one kernel in each direction.
- `mse_loss`, `l1_loss`, `smooth_l1_loss`, `bce_with_logits` and `poisson_nll`
  average over all elements. Smooth L1 uses `0.5 * error²` up to an absolute
  error of one and `abs(error) - 0.5` beyond it. Poisson takes log rates
  and omits the target-only log factorial.
  For integer class labels, use `cross_entropy(logits, labels)`.
  With one Int32 target per row, it saves the maximum and reciprocal
  denominator. Backward reads each logit once and subtracts one only at
  the target. No one-hot tensor is needed. The GPU shares wide reductions
  across a block and splits gradient writes into independent groups.

Run `pixi run --locked test-nn` for CPU and available GPU checks.

For a momentum encoder, initialize each target weight with
`p.cast[.float32]()` to make an independent, frozen copy. After `opt.step()`,
call `update_ema(target, source, decay=0.99)` from `micromojo` on the two
parameter lists. This keeps 99% of each target and mixes in 1% of the
updated source in one pass per tensor. On a shared GPU stream, EMA and
AdamW each group up to eight adjacent tensors into one launch, without
packing their storage. `detach()` alone shares storage
and is rejected. Complete backward before mutating any saved weights.

## 1-cycle training

`OneCycle`, beside the optimizers, implements the original three-phase linear
[1-cycle policy](https://sgugger.github.io/the-1cycle-policy.html). The learning rate
rises from `max_lr/div` to `max_lr`, returns to its starting value, then falls
to `max_lr/div/final_div`. Momentum moves high → low → high and stays high in
the final phase. With Adam/AdamW it schedules `beta1`. `beta2` and weight decay
stay unchanged. AdamW already implements decoupled weight decay.

```mojo
from micromojo import AdamW, OneCycle

var opt = AdamW(model.parameters(), weight_decay=0.01)
var cycle = OneCycle(total_steps=100, max_lr=3e-3)
for step in range(100):
    opt.zero_grad()
    var loss = cross_entropy(model(x), labels)
    loss.backward()
    cycle.apply(opt, step)  # immediately before the optimizer update
    opt.step()
```

Defaults are `div=10`, `final_div=100`, `anneal_pct=0.1`, momentum `0.95 → 0.85 → 0.95`.
The final phase gets `max(1, floor((total_steps-1)*anneal_pct))` update intervals.
The remaining intervals are split as evenly as possible between rise and fall.
At least four updates and a nonempty rise/fall/tail are required. Steps are
zero-based and out-of-range steps raise rather than silently extending the cycle.
`cycle(step)` returns `(lr, momentum)` without mutation. `apply` also supports
SGD, Muon, LARS, and LAMB. Pass `cycle_momentum=False` to change only the LR.
To resume, start with the original configuration and global
update index, together with the restored optimizer/model state. When accumulating gradients, count a step for each optimizer update.

See the [AdamW training policy](https://www.fast.ai/posts/2018-07-02-adam-weight-decay.html). Tune `max_lr` and regularization for the
model and data. `pixi run --locked test-one-cycle` checks the schedule and actual
GPU SGD/AdamW updates, including changing-beta bias correction and decoupled decay.

## Matrix precision

`x @ w` and `Linear` project the last axis. For instance, multiplying
`[B, T, D]` by `[D, N]` gives `[B, T, N]`. The same weight spans all
tokens, so backward sums its contributions in one matrix product.
Two matrices may also carry batch axes. Matched axes use one batched
product, so `[B, H, T, D] @ [B, H, D, S]` produces `[B, H, T, S]`
without a reshape or copy. Missing and singleton batch axes broadcast.
The general broadcast path expands only the operands that need it and
sums their gradients back to the original shape. With a vector, `x @ v`
contracts the last axis. Two vectors give a scalar dot product.
Pass `bias=b.copy()` to `matmul` to add one value per output column.
For a residual connection, pass a tensor matching the **entire** output
shape. For example, `x.matmul(w, bias=x.copy())` computes `x @ w + x`
when the projection preserves the width. The residual receives the full
incoming gradient, even if it is also one of the two operands.
The portable FP32 GPU kernels add the bias or residual as they write each output.
When several blocks share a long dot product, only the final reduction
adds it. Most CPU and MAX matrix routines use a separate addition. Native
NVIDIA BF16 products add a column bias or a full residual in FP32 when
writing the result. The column bias gradient sums the FP32
incoming gradient over all rows and batches.

`x @ w` keeps FP32 throughout. CPU schedules include MAX matmul, SIMD
tiles with packed panels, vector products and direct weight gradients for
tall matrices. MAX may select a platform library. GPU schedules share
indexing and edge masking, with cooperative dot products, tiled shared memory
and, where supported, a pipelined asynchronous copy path. Aligned single-row
products can use MAX's vector–matrix kernel. MAX also provides the
full-precision matrix instructions on Apple GPUs.
When the reduction length misses an instruction boundary, the same tiled
copy used to prepare BF16 inputs can transpose and pad FP32 operands with
zeros. Aligned products use the original storage wherever possible.

On SM 8.x with at least 128 KiB of shared memory per multiprocessor,
large aligned FP32 products can first transpose inputs with contiguous
K values. The shared memory loaders then read four neighboring floats
per lane. That path needs `4*M*K` bytes for the left operand, plus
`4*N*K` bytes if the right is transposed. It runs only if this amount
fits the configured `cache_bytes` budget. A recording keeps its own
scratch for each captured product. Set `cache_bytes=0` to skip this step.

Use `layer[.bfloat16](x)` on `Linear` or `Conv2d`, or
`x.matmul[.bfloat16](w, transpose_b=True)`. This rounds **both** operands
of each forward and backward product to BF16. Accumulation, outputs, bias,
loss, gradients, master weights and optimizer moments stay FP32. Keep
the original weights in the graph.

For one row times a transposed matrix, both inputs are contiguous
along the reduction. On GPUs and wide SIMD CPUs the row reduction can
round its inputs and add the FP32 bias or matching residual directly.

On NVIDIA SM 8.x or newer, products with a single input row and a
non-transposed right operand can round both inputs as they load them.
Lanes split the reduction and read adjacent output columns, skipping
the packing launch. On aligned matrices a lane can load four columns
at once. Short products of up to eight rows can use the same path
when the right operand is small enough to reread.
Other small aligned products convert inputs in registers and split
the work of each 16×16 tile across eight warps.
Each warp uses MAX's `mma` primitive with the
[m16n8k16 fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float).
Larger or ragged products pack both operands in one launch and use
MAX's multistage matrix multiply with Tensor Core instructions.
The scheduler uses 32×32 tiles for small grids. For larger grids it
compares 64×64 and 96×96 tiles by rounding each block count up to a
whole number of waves across the device's streaming multiprocessors.
On SM 8.x with at least 128 KiB of shared memory per multiprocessor,
large products can use 128×128 tiles. Each block stages four pairs
of 32-deep panels in 64 KiB. This schedule requires complete row and
column tiles and keeps the original packed batch strides.
Packing zero-fills even the last partial tile of each matrix in a batch.
For unpadded contiguous operands, each lane converts four FP32 values.
On Hopper, [a separate schedule](micromojo/_hopper.mojo) handles large
unbatched products with complete 128×256 output tiles. One warp group
loads packed inputs through the Tensor Memory Accelerator. Two warp
groups accumulate with WGMMA, iterating over four 64-element K slices
at a time. Out-of-bounds TMA loads supply zero for the final partial
group, so K can vary at runtime. The other shapes use the schedules above.
For `Linear` and biased `matmul`, the kernel adds the bias before writing
the output, including the final unpaired column of an odd-width matrix.
For excessive padding, unsupported launch dimensions or other devices,
micromojo rounds to BF16 and widens before using the FP32 product.
`pixi run --locked test-bf16` checks the rounding contract, transposes,
tails, batches, gradients and optimizer state.

## Attention

```mojo
from micromojo.nn import scaled_dot_product_attention

var y = scaled_dot_product_attention(q, k, v, heads=8, causal=True, window=64)
```

Pass queries shaped `[B,T,H*D]` and keys and values shaped `[B,S,G*D]`,
with `H = heads` and `G` dividing `H`. A single shared KV head, grouped
KV heads and one KV head per query all use the same code. Causal queries
align to the last `T` positions of the prefix. A positive window counts
the current token. The default window of zero includes the entire prefix.

For several tokens per time step, set `causal=True, causal_block_size=K`.
Query `i` sees key `j` exactly when `j // K <= (S - T + i) // K`. This lets
all patches, actions and state tokens in one frame interact while hiding
future frames. Suffixes can start midway through a frame, and the final
frame can be partial. Blocks larger than one exclude sliding windows.
Both passes compute row bounds directly, with no dense mask.

For inference with a growing prefix, allocate `KVCache` from
`micromojo.nn`. This example holds up to 512 tokens in each of two
sequences, with two KV heads of width 32 and four query heads of width 32.

```mojo
from micromojo.nn import KVCache

var cache = KVCache(2, 512, 64, device)
with device.no_grad():
    cache.append(k, v)             # each [2, S, 64]
    var y = cache.attend(q, heads=4, causal=True)  # q [2, T, 128]
```

Each append writes only the new rows on the cache's device and stream.
The attention bounds use the current `len(cache)`, including for causal
windows and whole-frame attention. Appending beyond the capacity raises
an error. `cache.reset()` makes the prefix empty and retains its storage.
Inside a device graph, each append offset and attention length is fixed
at capture. Record the entire sequence of appends when replaying a rollout.
For gradients through earlier steps, concatenate the tensors with
`Tensor.cat` so the earlier keys and values remain in the graph.

For equal head widths up to 128 and no explicit mask, the kernel maintains
a running maximum, normalizer and weighted output in small tiles. It saves
three FP32 scalars per query head for backward, including a slot for
`dot(dY,Y)`. The two reverse sweeps recompute each score in the same
order as the forward pass. Subtracting the raw row maximum before
scaling keeps equal scores equal even for large dot products.
One sweep writes dQ, the other writes dK and dV, summing over the query
heads sharing a key. On NVIDIA Ampere and newer, sufficiently large
problems with heads of width 32 or 64 use [shared tiles](micromojo/_tiled_attention.mojo).
In both directions a block prefetches the next pair of tiles while
computing the current one. Causal and windowed attention use 16 or
32 output rows per block. For full attention on SM 8.x with at least
128 KiB of shared memory per multiprocessor, the scheduler can use up
to 96 query rows and stream 32 keys at a time. On Hopper it also
considers 24 and 40 rows and can use 48 or 64 rows in large forward
passes. The scheduler estimates the number of waves
needed for the query rows in forward and the query gradient, and for
the key rows in the key and value gradients. At
width 32 lanes exchange probabilities with warp shuffles. The width-64
schedule uses shared memory and requires a per-block limit of at least
93 KiB (102 KiB on Hopper).
Causal tiles visit only the union of their rows' intervals and mask
excluded scores before taking the maximum. Backward reverses those
intervals for each key. Smaller problems and windows narrower than the
head use independent rows. Neither direction materializes the score matrix.
Work is quadratic for full self-attention and linear in length for a
fixed causal window.
An additive `mask=`, wider heads or a different value width use the dense
single-head, noncausal composition. Unsupported combinations raise.

On CPUs with native 16-wide FP32 vectors, full attention with 32- or
64-wide heads reuses a 16-key slice across eight queries. The forward
pass normalizes up to 512 keys at a time. Each reverse sweep recomputes
up to 256 scores per output row before accumulating the gradients.
This path requires both sequence lengths to be multiples of 16 and at
least 128.

[Latent attention](examples/ramp_latent.mojo) keeps one low-rank vector and
one rotary key per token for all heads. The example moves the key projection
onto the query and applies the value projection after attention, following
[DeepSeek-V2 section 2.1](https://arxiv.org/abs/2405.04434). It checks prefix append,
single-token decode, outputs and all gradients against explicit projections.
This saves cache storage. Projection cost and extra launches still matter.

[Learned summaries](examples/ramp_compressed.mojo) mix two causal branches.
Each query attends to its last `R` tokens and separately to a learned
per-channel summary of every completed block of `R` tokens, plus a null
entry. A sigmoid gate blends the results. Positions within one block act
as query heads sharing a single summary table. Forward and backward each
take O(B T D (R + T/R)) attention work and O(B T D) space for `1 ≤ R ≤ T`.
Choosing `R = ceil(sqrt(T))` makes attention work subquadratic. Projection
cost is separate. This changes the model. The dense oracle implements the
same two branches and checks the outputs and every gradient.

The example adapts ideas from [Native Sparse Attention, §3.3](https://arxiv.org/html/2502.11089v1)
and [DeepSeek-V4, §2.3.2](https://arxiv.org/html/2606.19348v1).
It omits token selection and uses independent normalizers.

## Training state and replay

On supported GPU runtimes, `device.capture(body)` records work at fixed
shapes and addresses. `recording.replay()` resubmits that work. The
recording retains the closure and its allocations. Use an exclusive stream
and overwrite inputs in place. Host reads and synchronization during capture
raise. Host control flow, scalar arguments and random seeds are fixed.
For a custom MAX kernel, call `device.gpu_context()` **inside** the recorded
body. A context saved before capture still launches on the original stream.
To check replay, change an input or clear the output between calls.
[The replay benchmark](benchmarks/replay.mojo) records forward and backward
with empty gradient slots, so each replay overwrites gradients. It calls
`opt.step()` outside capture to advance bias correction on every update.
Keep the captured gradient buffers in place. CPU and Metal use eager execution.

To clip the global L2 norm, call `clip_grad_norm(opt.params, 1.0)` between
`loss.backward()` and `opt.step()`. The returned scalar is the original norm
on the same device. Clipping computes scaled partial norms in chunks of
up to 1,024 values, then rescales each unique gradient in place. LARS and
LAMB use the same reduction for their trust ratios. MNIST accepts an
optional fourth argument for the clipping limit. Without it training is unchanged.

SGD updates weights and optional momentum in a single pass per parameter.
LARS and LAMB reuse this update with the trust ratio. Muon splits the
update around its Newton–Schulz iterations. Each optimizer validates
the gradients and state buffers before the first write.

`examples/mnist_resume.mojo` saves one FP32 linear classifier between updates.
Use `run.save(path)` and `run.load(path)` on a `LinearTraining` instance with
the same cycle configuration. The versioned text file holds weight and bias,
both AdamW moments, beta products, next update index and SplitMix64 state.
Loading validates the configuration, shapes and dtypes before assigning
existing buffers. The caller supplies batches. The test generates the next
batch from the restored RNG and compares the fifth update exactly.
Run `pixi run --locked test-resume`.

`rng.uniform(shape, low, high, device)` fills an FP32 tensor using the
same SplitMix64 sequence as successive scalar draws. `rng.normal(shape,
device)` uses Box–Muller pairs and discards the extra draw when the
element count is odd. Both initialize trainable leaves by default.
Pass `requires_grad=False` for data or fixed random projections. A device
without FP64 support receives host-generated values to preserve the
53-bit uniform stream. Replay repeats the seed used during capture.
For fresh samples, draw outside the recording and assign into its input.
Run `pixi run --locked test-random` to check the sequence and state.

For inverted dropout, draw `var seed = rng.next()` once per training call and use
`dropout(x, 0.25, training=True, seed=seed)` from `micromojo.nn`. On GPU and
on larger CPU tensors, forward and backward each compute the mask from
the seed and element index in one pass. This saves four bytes per element.
Up to 262,144 elements, CPU training keeps the mask to avoid a second
round of random draws. Reuse the seed for replay. Evaluation returns
the input unchanged. BatchNorm evaluation
uses `training=False`. Replay uses `training=True, update_stats=False` so batch
statistics are recomputed without another running-average update.

`pixi run --locked test-recompute` compares eager execution and local replay
of the ramp residual block, with and without dropout. On a 2×3×32×32 input
without dropout, recomputing with `h.backward(dh)` reduced the retained
activation storage counted by the test from 884,880 to 24,576 bytes.
The test counts distinct retained tensor buffers by address. The original
input and the incoming gradient are both live while rebuilding the block,
so this measurement alone cannot establish a lower peak.

## Run a short MNIST check

[examples/mnist.mojo](examples/mnist.mojo) trains a linear classifier or a
CNN. It reads four extracted IDX files. From the repository root in Bash,
download only the missing files, then run either model.

```sh
export MNIST_DIR="${MNIST_DIR:-$HOME/.cache/micromojo/mnist}"
mkdir -p "$MNIST_DIR"
for name in {train,t10k}-{images-idx3,labels-idx1}-ubyte; do
    if [ ! -s "$MNIST_DIR/$name" ]; then
        curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" \
          -o "$MNIST_DIR/$name.gz" && gzip -df "$MNIST_DIR/$name.gz"
    fi
done
pixi run --locked mnist -- linear cpu 2
pixi run --locked mnist -- cnn gpu 2
```

Pass a larger update count to train longer. For mixed precision, build with
`pixi run --locked mojo build -O3 -D BF16=1 -I . examples/mnist.mojo -o build/mnist-bf16`
and run `build/mnist-bf16 cnn gpu 2`.

## YOLOv8n object detection

[examples/yolov8.mojo](examples/yolov8.mojo) runs the nano model from
[tinygrad's YOLOv8 example](https://github.com/tinygrad/tinygrad/blob/master/examples/yolov8.py)
on one local image. OpenCV and Safetensors handle image and checkpoint I/O
through Python. The model runs in FP32 with micromojo. Install the optional
packages into the ignored build directory with uv, then run from the repo root.

```sh
pixi run --locked uv pip install --python .pixi/envs/default/bin/python \
  --target build/yolopy numpy opencv-python-headless safetensors
curl -fL https://gitlab.com/r3sist/yolov8_weights/-/raw/master/yolov8n.safetensors \
  -o build/yolov8n.safetensors
pixi run --locked yolov8 -- photo.jpg build/yolov8n.safetensors build/boxes.jpg cpu
```

Use `gpu` for the GPU. The terminal prints each class, confidence and
left, top, right, bottom coordinates in original image pixels. Use the original
FP16 nano checkpoint above. The Python Safetensors reader rejects the
offsets in tinygrad's converted `yolov8n_f32.safetensors` file.

Follow `features` to see how channel splits, residual paths and nearest-neighbor
upsampling combine features at strides 8, 16 and 32. For a 640×640 input
these give 80² + 40² + 20² = 8,400 candidate locations. In `detect`, each
box side is the mean of a learned distribution over 16 distances. The host
keeps scores ≥ 0.25 and compares the top 300 candidates for same-class
overlap, matching tinygrad's pairwise suppression rule.
Run `pixi run --locked test-yolov8` to check pooling, upsampling and
suppression without a checkpoint or Python packages.
See the [YOLOv8n latency comparison](benchmarks/yolov8.md) for CPU and GPU measurements against tinygrad.

## Architecture ramp

[examples/architecture_ramp.mojo](examples/architecture_ramp.mojo) orders
synthetic probes by the capabilities they add. Each runs forward, backward
and two AdamW updates. `pixi run --locked ramp` requires a GPU.
`pixi run --locked ramp -- cpu` runs the same probes on the host. Neither
needs a dataset or Python framework.

Append distinct probe numbers from 1 to 60 after the device to run a
subset. For example, `pixi run --locked ramp -- cpu 41 42 43 49` runs
the online attention reference, causal and windowed attention, then
two-block I-JEPA. Probes run in table order. The ramp still initializes
earlier models that share a random stream so each selected probe sees
the same inputs and initial weights. Only selected probes run their
checks and updates. `pixi run --locked test-ramp-selection -- gpu`
compares both updates and gradient checks with a complete GPU run.
It allows an absolute difference of `1e-7` in the GPU gradient norm
for probe 25, where repeated IDs can accumulate in different orders.
All other fields must match exactly.

| Probes | Models / layers tested separately | Objective / new capability |
|---|---|---|
| 1–4 | OLS, ridge, lasso, elastic net | One linear neuron. MSE plus explicit L2, L1, or both |
| 5 | Additive quadratic regression | Linear and squared input features without interaction terms |
| 6–8 | Binary logistic, multinomial logistic, Poisson regression | Binary logit NLL, categorical cross-entropy, log-rate NLL |
| 9–21 | Identity, ReLU, leaky ReLU, PReLU, sigmoid, tanh, ELU, SELU, softplus, SiLU, GELU (tanh approximation), Mish, softsign | Identically initialized 8 → 11 → 9 → 3 DNNs. PReLU has a learned slope |
| 22–24 | Bottleneck, tied-weight, denoising autoencoders | 8 → 3 → 8 reconstruction, shared encoder/decoder weight gradients, clean targets from corrupted inputs |
| 25 | Embedding network | Repeated token ids, indexed embedding lookup, mean pooling, classifier |
| 26 | Siamese embedding network | Shared encoder, L2-normalized embeddings, cosine InfoNCE with in-batch negatives |
| 27–28 | CNN and residual CNN + training BatchNorm | Padded convolution, max pooling, skip connection, normalization, global average pooling |
| 29–30 | Diffusion MLP and diffusion residual CNN | Time-conditioned epsilon prediction with Gaussian noise and MSE |
| 31 | Unrolled LSTM | Four gates, cell state, shared recurrent weights |
| 32 | Scaled dot-product attention | Separate Q/K/V projections and softmax |
| 33 | RoPE attention | Rotary positions, isolated from the full decoder |
| 34–35 | Noncausal and causal linear attention | Positive ELU+1 features, associative matmul and recurrent KV/normalizer state |
| 36 | Input-selective SSM | Input-dependent delta/B/C and learned negative diagonal A |
| 37 | Mamba-1-style residual block | Causal depthwise convolution, selective scan, SiLU gating, output projection |
| 38–40 | Causal Transformer, modern dense decoder and top-2 MoE decoder | LayerNorm/MHA, RMSNorm/shared KV/RoPE/SwiGLU, learned routing, packed top-2 execution |
| 41 | Online-softmax reference | One-key tiles composed from eager tensor operations |
| 42 | Tiled causal attention | Running softmax, recomputing backward and dense gradient comparison |
| 43 | Causal sliding window | Bounded key range in both passes |
| 44 | Multi-head latent attention | Shared KV cache, decoupled RoPE, prefix append and suffix decoding |
| 45 | Compressed attention | Local context, learned block summaries, all prefixes and dense gradient comparison |
| 46 | Patch classifier | Pre-norm vision Transformer with fixed positions and mean pooling |
| 47 | Masked autoencoder | Encode visible patches only, reconstruct missing pixels with a narrower predictor |
| 48 | I-JEPA, one rectangle | Hold the mask and student initialization fixed, change to a momentum encoder and Smooth L1 |
| 49 | I-JEPA, two rectangles | Reuse the same context to predict each target block independently |
| 50 | V-JEPA | Embed two-frame tubelets and predict features of spatial blocks spanning the clip with L1 |
| 51 | Future prediction | Hide the entire final time step and predict it from the prefix |
| 52 | Action-conditioned next frame | Frozen features per frame, state and action tokens, attention causal across time steps |
| 53 | Action-conditioned rollout | Start from one frame and backpropagate through three predictions |
| 54 | LeJEPA | Align two views with shared weights and regularize their projected distribution |
| 55 | V-JEPA 2.1, dense prediction | Predict every tubelet and downweight visible rows far from a hidden patch |
| 56 | Deeper video encoder | Stack four blocks, supervise the final features |
| 57 | Multi-level prediction | Keep that encoder and supervise three intermediate levels as well |
| 58 | I-JEPA, four strips | Split each target from probe 49 into two independent rows and share the context projections |
| 59 | I-JEPA, changing masks | Repeat probe 58 with the same initial weights and first step, then redraw the four strips |
| 60 | Multi-crop LeJEPA | Add six local crops to probe 54 and train all eight views to predict the mean of the two global views |

All 60 probes passed on the GPULab Xeon Silver 4108, RTX 4090,
Xeon w5-3535X and RTX PRO 4500 Blackwell. Each ran 120 optimizer
steps and 557 directional derivative checks.
The first 59 passed on A100 PCIe with 118 steps and 546 checks.
The first 57 probes also passed on H200 NVL with 114 steps
and 514 checks. The earlier 45 probes ran on each of five
targets with 90 optimizer steps and 307 checks per target. The worst
accepted absolute directional error was `1.11e-3` rounded up.
See the [scorecard](benchmarks/steps.md)
for test conditions and independent framework comparisons.

The ramp splits its checks and models across
[common checks](examples/ramp_common.mojo),
[regression through diffusion](examples/ramp_learning.mojo),
[attention and state-space models](examples/ramp_sequence.mojo),
[CNNs, LSTM and decoders](examples/ramp_models.mojo),
[latent attention](examples/ramp_latent.mojo),
[compressed attention](examples/ramp_compressed.mojo) and
[visual prediction](examples/ramp_jepa.mojo).

### Joint-embedding prediction

Run `pixi run --locked ramp -- cpu jepa` or replace `cpu` with `gpu`.
Append any distinct probe numbers from 46 to 60 to run a subset in
ramp order. For example, `jepa 49 58 59` compares two rectangles, four
strips and a change of mask between updates. The inputs and initial
weights are the same as in the full ramp. Use `jepa 52 53` for the
two action predictors, `jepa 55 56 57` for dense video or `jepa 54 60`
to add local crops to LeJEPA.

The [image and video example](examples/jepa.mojo) uses channels-last
images or clips. `patchify(x, patch, tube)` groups pixels in time, row,
column order. `BlockMask` accepts a list of hidden positions per sample.
The positions must be disjoint, with equal counts across samples and equal
block sizes. The remaining patches form the context in raster order.

The [masked autoencoder](https://arxiv.org/abs/2111.06377) probe regresses
pixels. [I-JEPA](https://arxiv.org/abs/2301.08243) predicts representations
of those patches instead. Following the [training loop](https://github.com/facebookresearch/ijepa/blob/main/src/train.py),
the target encoder sees the entire input, normalizes its features, and
stays frozen through backward and AdamW. Only then does `update_ema` move
its weights toward the updated context encoder. Each target block can
attend to the encoded context and its own positional mask tokens.

With three or more blocks the FP32 predictor projects the shared
context into keys and values once per sample. Each attention sequence
then gets the same context prefix and a private target suffix. Backward
sums the context gradients in block order. The mixed-precision path
keeps the original order of BF16 rounding and summation.
The [block-count sweep](benchmarks/jepa.md#sharing-the-predictor-context)
measures two, four and eight blocks at fixed patch counts.

For a fresh mask each step, call `mask.resample_tubes(grid, height, rng)`
before the forward pass or graph replay. This writes new indices into
the four buffers shared by the student and teacher. The sampler divides
the grid into equal horizontal bands, one per block, and draws one
rectangle in each band. Each rectangle spans every frame. Its width
follows from the existing number of targets per block, the frame count
and the requested height. The visible complement stays in raster order.
Keep the mask fixed through backward, which uses the same indices.
Copies share storage, so construct a separate mask for an independent
sequence of draws.

Only the target rows of the **last** attention layer need queries, residuals
and feed-forward outputs. All keys and values still participate. Pass
`full=True` to `predict` and `targets` to compute all rows before selection.
For unmasked inference use `model.encoder(patches)` inside `with device.no_grad():`.
`pixi run --locked test-jepa` checks both paths through two updates, hidden
pixel isolation and gradients. The [two-GPU check](benchmarks/data_parallel.md)
also compares unequal shards with a joint batch.

For changing inputs, the [Flywheel example](benchmarks/jepa-stream.md)
streams raw RGB batches to a GPU. It normalizes the bytes and forms
non-overlapping patches in one kernel before replaying the encoder or
the complete training step. The [batch benchmarks](benchmarks/jepa-batches.md)
compare resident images with one file, loose files and four indexed shards,
including disjoint inputs to two replicas. These optional examples need
Flywheel and io_uring on the import path.

For a two-step training example, save this as `train_image.mojo` in the
repository root and run `pixi run --locked mojo run -I . -I examples train_image.mojo`.
Use `Device()` for CPU execution.

```mojo
from micromojo import AdamW, Device, RNG, update_ema
from micromojo.nn import smooth_l1_loss
from jepa import BlockMask, MaskedPrediction, PatchGrid, patchify


def main() raises:
    var d = Device.gpu()
    var rng = RNG(42)
    var images = rng.uniform([2, 32, 32, 3], -1, 1, d, requires_grad=False)
    var patches = patchify(images, 4)
    var grid = PatchGrid(1, 8, 8)
    var hidden = [grid.quadrant(i) + grid.quadrant(3 - i) for i in range(2)]
    var mask = BlockMask(d, grid.size(), hidden, 2)
    var model = MaskedPrediction(grid, mask, 48, 128, 64, d, rng)
    var teacher = model.encoder.frozen()
    var opt = AdamW(model.parameters(), lr=1e-4)
    for _ in range(2):
        mask.resample_tubes(grid, 4, rng)
        opt.zero_grad()
        var target = teacher.targets(patches, mask)
        var loss = smooth_l1_loss(model(patches), target)
        loss.backward()
        opt.step()
        update_ema(teacher.parameters(), model.encoder.parameters(), 0.99)
        print(loss.item())
    with d.no_grad():
        print(model.encoder(patches).shape())
```

The two 32×32 images each give 64 patches of 48 values. Each step hides
a 4×4 rectangle in each half of each image. The final unmasked features have shape
`[2, 64, 128]`.

The example defaults to FP32. To round both matrix operands to BF16,
use `teacher.targets[.bfloat16](patches, mask)` and
`model.predict[.bfloat16](patches)` together. For unmasked inference
use `model.encoder[.bfloat16](patches)`. The projections accumulate in
FP32. Attention, normalization, residuals, AdamW and the teacher update
also use FP32. `pixi run --locked test-jepa-mixed` checks two updates
against a full-row model that rounds each forward and backward product's
operands explicitly. See the [timings and prediction differences](benchmarks/jepa-precision.md)
at encoder widths 128, 384 and 768.

The [V-JEPA](https://arxiv.org/abs/2404.08471) probes use space-time patches.
The [action predictor](examples/jepa_actions.mojo) takes a different input
from the video encoder. It encodes each frame separately to prevent future
observations from entering earlier features. As in the
[V-JEPA 2](https://arxiv.org/abs/2506.09985)
[action-conditioned predictor](https://github.com/facebookresearch/vjepa2/blob/main/src/models/ac_predictor.py),
all tokens at one time step can interact. Later actions and frames have
zero gradient into earlier predictions. The rollout consumes a supplied
action and state at every step and feeds back its own visual predictions.
It reuses the keys and values of earlier steps and computes only the
current visual queries. Training keeps gradients through both previous
predictions and their attention inputs. Inside `no_grad()`, the model
preallocates keys and values for all action steps. The
[rollout benchmark](benchmarks/jepa.md#action-conditioned-rollout) compares that path with
recomputing each prefix.

[LeJEPA](https://arxiv.org/abs/2511.08544) trains a single encoder and
projector. Probe 54 starts with two augmented views. The [example](examples/lejepa.mojo)
combines their mean squared deviation from the view average with
sketched isotropic Gaussian regularization (SIGReg). Following the
[reference implementation](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md),
it estimates the characteristic function across each view's batch and
integrates the squared error against a Gaussian window. The probe draws
16 unit directions per update on the training device when it supports
FP64 draws, keeping them fixed through finite differences. For a captured
step, call `model.regularizer.resample(rng)` before each replay. This
changes the projection values at the same address.

Probe 60 keeps those two views, weights and draws. It adds six
deterministic half-size crops, following the [authors' view counts](https://github.com/galilai-group/lejepa/blob/main/README.md).
`model.project_crops(views, crops, positions)` encodes each resolution
in a separate batch with shared weights and its own fixed positions.
Pooling before concatenation lets the projector process all eight views
at once. The smaller crops keep four tokens each instead of padding to 16.
`model.loss(z, global_views=2)` uses the mean of the first two views as
the target for all eight, with gradients through the target, as in the
[paper's pseudocode and equation 7](https://arxiv.org/html/2511.08544v1).
SIGReg still sees every view. The test compares features, both loss terms,
input gradients and all parameter gradients to eight separate passes.

`pixi run --locked test-lejepa` checks the value and
gradients against scalar FP64 quadrature on the full interval. The
[LeJEPA benchmark](benchmarks/lejepa.md) times fresh directions and
complete AdamW updates separately for 64, 256 and 1,024 directions.
The [PyTorch comparison](benchmarks/lejepa.md#matching-pytorch-on-blackwell)
checks both loss terms and the full AdamW state with identical draws.
The [larger sweep](benchmarks/lejepa.md#two-and-eight-views-on-blackwell)
includes probe 60, the scaling crossover and a first-step rounding
disagreement at batch 4,096.
The [two-GPU example](benchmarks/lejepa.md#two-gpu-training) exchanges
either features or characteristic function means before computing
the global penalty. It needs Flywheel only for the two-device run.

The [dense video example](examples/dense_jepa.mojo) follows the
[V-JEPA 2.1 dense loss](https://arxiv.org/html/2603.14482v1#S2.SS3).
It adds the mean masked L1 error to 0.2 times the mean visible L1
error. Each visible patch contributes its error divided by the square
root of its Euclidean distance to the nearest masked patch in time, row
and column coordinates. The [reference code](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_2_1/models/utils/masks_dist.py)
computes pairwise distances. Here a [separable distance transform](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf)
computes the same weights in linear time and space when building the mask.
With `multi=True`, the predictor receives and predicts the concatenated
normalized features of all four blocks. `pixi run --locked test-dense-jepa`
checks distances against all pairs, both loss terms and their gradients,
feature order, hidden-pixel isolation and the teacher update.

These are synthetic models with one to four encoder blocks, fixed masks
and small feature widths. They test training mechanics. They do not
measure representation quality or planning.

### What a pass establishes

Each probe checks output shapes, requested device placement, finite outputs/loss/gradients,
gradient presence for every registered parameter tensor, a nonzero total
gradient, and changed weights. Every updated element is compared with the Adam
update equations, including the second step's moment history (`atol=2e-6`).
AdamW uses `lr=1e-3` and zero weight decay. Regression penalties are explicitly
part of the loss and apply to weight matrices only. Poisson NLL omits the
parameter-independent log-factorial term.

Before the first update, each parameter tensor gets a central directional
finite-difference check (`atol=2e-3`, `rtol=0.03`). It starts at `epsilon=1e-3`
and, on mismatch, tries `2.5e-4` and `6.25e-5` to resolve nearby nonsmooth
boundaries. It reports refinements and fails if none satisfies the same
tolerance. Diffusion noise, corruption, and timesteps remain fixed throughout
these comparisons. Model evaluations, losses, backward passes, and optimizer
updates run on the chosen device. Host work includes initialization, constants,
orchestration, and scalar assertions/update references.

Additional checks compare linear and online attention against dense
formulations for outputs and Q/K/V gradients. The selective scan is compared
with an independent expansion of the recurrence for outputs, input gradients,
and all parameter gradients. RoPE checks cover norm preservation, the identity at
position zero, and dot-product preservation under a common rotation. Causal
linear attention, selective SSM, Mamba, and the decoders check that changing the
last token cannot change earlier outputs. MoE routing checks include ties.
The ramp uses algebraic references and finite differences.

### Scope and execution boundaries

The language probes use FP32, batch 2, sequence length 5, vocabulary 11, and tiny hidden
widths. The autoencoders are deterministic. Diffusion uses a ten-step
linear beta schedule, two distinct timesteps, Gaussian forward noising, and a
learned timestep-conditioned noise predictor. It does not run reverse sampling
or claim a complete U-Net. The Mamba-style probe uses state size 3, convolution
width 3, delta rank 1, and expansion factor 1. Its recurrence follows the
[Mamba reference](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py):
`A_bar = exp(delta*A)` and `injection = delta*B*x`. The depthwise convolution
multiplies the current sequence and two left-padded shifts by per-channel
weights.

The selective SSM and Mamba examples use an [affine recurrence](examples/ramp_scan.mojo)
with one forward and one reverse pass. Batch and state coordinates run in
parallel. Each carries its state serially through time. Backward starts from
the end, adds the incoming gradient to the carry, and uses the preceding
forward state to differentiate the decay. The [tree version](examples/ramp_sequence.mojo)
combines adjacent updates as `(c*a, c*b+d)`, scans the endpoints recursively,
then fills in the intervening states. Both do linear work in sequence length.
The tree has logarithmic depth and stores more intermediates. Run
`pixi run --locked test-sequence` on CPU and available GPU targets to compare
the convolution and scan with the token loops, including a 1,025-token scan
and input and parameter gradients for a 257-token Mamba block.

Linear attention uses `ELU(x)+1` kernel features. It is a different attention
rule from softmax. The standalone RoPE probe
uses head dimension 4. The modern decoder uses two query heads and one KV head
(the MQA endpoint of GQA). The residual CNN uses BatchNorm in training mode.
The focused layer tests cover inference. The latent probe exercises cached
decoding. Separate tests cover dropout and mixed precision. The optional
[two-GPU example](benchmarks/data_parallel.md) averages replica gradients
with Flywheel on a single host.
Unrolled sequences use selection and stacking. Each selection backward still
materializes a full input gradient, so training can scale quadratically in sequence length.

The MoE probe packs two assignments per token by expert on device. It gathers
the assigned rows, applies grouped up, gate and down projections, then combines
the weighted outputs with scatter-add. The GPU uses the portable tiled GEMM
with device-resident ranges. The CPU runs MAX matmul on nonempty ranges.
Each projection stacks the expert weights, so parameter copies still scale
with the number of experts. Run `pixi run --locked test-moe` to check row
counts, outputs, gradients and AdamW updates against dense execution on CPU
and any available GPU. An unused expert receives zero gradients, so previous
Adam moments decay and can still move its weights.

The ramp covers a small instance of each mechanism. Shared MoE experts,
sparse attention with learned indices, hyper-connections and multimodal
components remain open.

The ramp follows the algorithms in
[DDPM](https://arxiv.org/abs/2006.11239),
[linear attention](https://arxiv.org/abs/2006.16236),
[Mamba](https://arxiv.org/abs/2312.00752), and
[FlashAttention](https://arxiv.org/abs/2205.14135).
It also uses
[ResNet](https://arxiv.org/abs/1512.03385),
[Transformer](https://arxiv.org/abs/1706.03762),
[GQA](https://arxiv.org/abs/2305.13245),
[RoPE](https://arxiv.org/abs/2104.09864),
[SwiGLU](https://arxiv.org/abs/2002.05202), and
[Mixtral](https://arxiv.org/abs/2401.04088).
The [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) and
[reference implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
describe how the latent cache relates to larger models.

`pixi run --locked test-gemm` checks batched GEMM against scalar products for all four transpose combinations, including partial tiles and nonzero beta. On Linux with NVIDIA, `pixi run --locked -e bench bench-sgemm` compares SGEMM with cuBLAS in seven alternating windows. For a quick check on one rectangular product, run `pixi run --locked -e bench bench-sgemm -- 1 odd-NN`.

micromojo was extracted from mojograd. The fuller tinygrad-parity implementation (ONNX, GGUF, LLM decode, sharding, TinyJit, checkpoints, the parity gate) is in this repository's history at `1a7ba4c`.

## License

micromojo is licensed under the [MIT License](LICENSE).

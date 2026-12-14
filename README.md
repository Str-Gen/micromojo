# micromojo

A small Mojo tensor library: tensors, reverse-mode autograd, layers, optimizers and an FP32 SGEMM. The same code runs on CPU and GPU. Semantics follow [tinygrad](https://docs.tinygrad.org/tensor/).

## One code path for every device

`Device()` is the host, through MAX's `DeviceContext(api="cpu")`. `Device.gpu()` is a GPU. Tensors live in `DeviceBuffer`s on both. Each op is a single closure that `Device.launch` hands to MAX's `elementwise`, so no kernel is written twice. `launch` takes a per-index cost hint: MAX's CPU `elementwise` sizes its thread split for cheap elements, so costly kernels (reductions, `col2im`) are split with `sync_parallelize`. GEMM has its own scheduling behind one `gemm` call. The CPU uses MAX's `linalg` matmul and a split-K path for weight gradients with a deep reduction. NVIDIA GPUs use a pipelined SGEMM. Apple silicon and other GPU targets use 32×32 tiles with static shared memory. Both GPU schedules share operand indexing and edge masking.

For contiguous `[batch, channels, spatial...]` tensors, sums that keep only
channels walk each spatial plane directly. BatchNorm statistics and broadcast
bias gradients use this path on CPU and GPU. Chunk boundaries and addition
order match the general reduction. Run `pixi run --locked test-nn` to check it.

For repeated steps, `Device.gpu(cache_bytes=64 << 20)` or
`Device(cache_bytes=64 << 20)` lets tensor operations reuse up to 64 MiB
of FP32 output storage. The default is zero. Copies of a device share
its cache of up to 32 exact-size buffers. A buffer becomes available after
the last tensor, view and saved graph reference releases it. Stream ordering
lets the next kernel write it without a host synchronization. The budget
limits retained buffers only. Live tensors can exceed it.

| File | Contents |
|---|---|
| `micromojo/device.mojo` | `Device`, upload and download, `launch`, strided offsets |
| `micromojo/tensor.mojo` | `Tensor[dtype]`: pointwise, reductions, movement, matmul, im2col, autograd |
| `micromojo/_gemm.mojo` | FP32 GEMM, `C = op(A) @ op(B)`, batched |
| `micromojo/nn.mojo` | Dense, convolution, embedding and normalization layers, pooling, activations and losses |
| `micromojo/optim.mojo` | `LARS` (`SGD`, `Muon`), `LAMB` (`Adam`, `AdamW`), and `OneCycle` |
| `micromojo/random.mojo` | Seeded host RNG for initialization and shuffling |

`Tensor` takes its element type as a parameter. Float-only ops such as `exp` and FP32-only ops such as `matmul` check the type at compile time. `Tensor.map[f]` runs any `def(S, S) -> S` elementwise on either device without tracking gradients.

```mojo
from micromojo import AdamW, Device, Linear, RNG, Tensor, cross_entropy

var device = Device.gpu()  # or Device()
var rng = RNG(0)
var model = Linear(784, 10, device, rng)
var opt = AdamW(model.parameters(), lr=3e-3)
var loss = cross_entropy(model(x), labels)  # labels: Tensor[DType.int32]
opt.zero_grad()
loss.backward()
opt.step()
```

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
- `mse_loss`, `l1_loss`, `bce_with_logits` and `poisson_nll` average over
  all elements. Poisson takes log rates and omits the target-only log factorial.
  For integer class labels, use `cross_entropy(logits, labels)`.

Run `pixi run --locked test-nn` for CPU and available GPU checks.

## 1-cycle training

`OneCycle`, beside the optimizers, implements the original three-phase linear
[1-cycle policy](https://sgugger.github.io/the-1cycle-policy.html): learning rate
rises from `max_lr/div` to `max_lr`, returns to its starting value, then falls
to `max_lr/div/final_div`. Momentum moves high → low → high and stays high in
the final phase. With Adam/AdamW it schedules `beta1`; `beta2` and weight decay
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

Defaults: `div=10`, `final_div=100`, `anneal_pct=0.1`, momentum `0.95 → 0.85 → 0.95`.
The final phase gets `max(1, floor((total_steps-1)*anneal_pct))` update intervals;
the remaining intervals are split as evenly as possible between rise and fall.
At least four updates and a nonempty rise/fall/tail are required. Steps are
zero-based and out-of-range steps raise rather than silently extending the cycle.
`cycle(step)` returns `(lr, momentum)` without mutation. `apply` also supports
SGD, Muon, LARS, and LAMB; pass `cycle_momentum=False` to change only the LR.
There is no scheduler cursor: resume with the original configuration and global
update index, together with the restored optimizer/model state. Count optimizer
updates, not microbatches when accumulating gradients.

This supplies the training policy used to investigate
[super-convergence with AdamW](https://www.fast.ai/posts/2018-07-02-adam-weight-decay.html),
not a convergence or scaling guarantee. Tune `max_lr` and regularization for the
model and data. `pixi run --locked test-one-cycle` checks the schedule and actual
GPU SGD/AdamW updates, including changing-beta bias correction and decoupled decay.

### BF16 matrix operands

For a `Linear` layer, use `layer[.bfloat16](x)` to round both inputs of
each forward and backward matrix product to BF16. The default `layer(x)`
keeps FP32 throughout. The portable CPU/GPU kernel loads BF16 buffers and
widens before multiplying and accumulating in FP32. It uses no tensor-core
instructions and makes no speedup claim.

`Tensor.cast` produces an untracked value. Instead of casting trainable
weights yourself, use `x.matmul[.bfloat16](weight, transpose_b=True)` to
keep the FP32 parents in the graph. Bias, loss reductions, gradients, master
weights and AdamW moments stay FP32. Run `pixi run --locked test-bf16`
to compare one update with FP32 on CPU and any detected GPU.

### Training state and replay

To clip the global L2 norm, call `clip_grad_norm(opt.params, 1.0)` between
`loss.backward()` and `opt.step()`. The returned scalar is the original norm
on the same device. MNIST accepts an optional fourth argument for this limit.
Without it training is unchanged.

`examples/mnist_resume.mojo` saves one FP32 linear classifier between updates.
Use `run.save(path)` and `run.load(path)` on a `LinearTraining` instance with
the same cycle configuration. The versioned text file holds weight and bias,
both AdamW moments, beta products, next update index and SplitMix64 state.
Loading validates the configuration, shapes and dtypes before assigning
existing buffers. The caller supplies batches. The test generates the next
batch from the restored RNG and compares the fifth update exactly.
Run `pixi run --locked test-resume`.

For inverted dropout, draw `var seed = rng.next()` once per training call and use
`dropout(x, 0.25, training=True, seed=seed)` from `micromojo.nn`. Reuse the
seed for replay. Evaluation returns the input unchanged. BatchNorm evaluation
uses `training=False`. Replay uses `training=True, update_stats=False` so batch
statistics are recomputed without another running-average update.

`pixi run --locked test-recompute` compares eager execution and local replay
of the ramp residual block, with and without dropout. On a 2×3×32×32 input
without dropout, replay reduced retained activation bytes from 909,456 to
24,576. Peak live tensor storage on the RTX 5090 rose from 1,233,868 to
1,307,600 bytes. This counts distinct live tensor buffers by address, excluding
allocator reserves and runtime workspaces. Rebuilding the block while holding
the incoming gradient increased the peak, so replay stays in the test.

## Check it end to end

`examples/mnist.mojo` trains a linear classifier or a small CNN on MNIST on either device. It reads the four extracted IDX files from `MNIST_DIR` (default `~/.cache/micromojo/mnist`):

```sh
export MNIST_DIR="${MNIST_DIR:-$HOME/.cache/micromojo/mnist}"
mkdir -p "$MNIST_DIR" && cd "$MNIST_DIR"
for name in {train,t10k}-{images-idx3,labels-idx1}-ubyte; do
    [ -s "$name" ] || curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" | gzip -dc > "$name"
done
```

```sh
pixi run mnist -- linear cpu 300
pixi run mnist -- cnn gpu 300
```

On a Ryzen 9 5950X and an RTX 5090, 300 AdamW steps at batch 128 give:

| Model | Device | Train time | Test accuracy (first 2,000) |
|---|---|---|---|
| linear | CPU | 0.39 s | 88.4% |
| linear | GPU | 0.13 s | 88.4% |
| CNN | CPU | 9.4 s | 96.5% |
| CNN | GPU | 0.76 s | 96.4% |

CPU and GPU loss curves agree to about 1e-3.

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

## GPU architecture ramp

```sh
pixi run --locked ramp
```

[examples/architecture_ramp.mojo](examples/architecture_ramp.mojo) orders small
synthetic probes by the capabilities they add. Every probe performs forward,
backward, and two AdamW updates. `Device.gpu()` is unconditional: an unavailable
GPU is an error, never a CPU fallback. No dataset or Python framework is needed.

| Probes | Models / layers tested separately | Objective / new capability |
|---|---|---|
| 1–4 | OLS, ridge, lasso, elastic net | One linear neuron; MSE plus explicit L2, L1, or both |
| 5 | Additive quadratic regression | Linear and squared input features; no interaction terms |
| 6–8 | Binary logistic, multinomial logistic, Poisson regression | Binary logit NLL, categorical cross-entropy, log-rate NLL |
| 9–21 | Identity, ReLU, leaky ReLU, PReLU, sigmoid, tanh, ELU, SELU, softplus, SiLU, GELU (tanh approximation), Mish, softsign | Identically initialized 8 → 11 → 9 → 3 DNNs; PReLU has a learned slope |
| 22–24 | Bottleneck, tied-weight, denoising autoencoders | 8 → 3 → 8 reconstruction; shared encoder/decoder weight gradients; clean targets from corrupted inputs |
| 25 | Embedding network | Repeated token ids, indexed embedding lookup, mean pooling, classifier |
| 26 | Siamese embedding network | Shared encoder, L2-normalized embeddings, cosine InfoNCE with in-batch negatives |
| 27–28 | CNN; residual CNN + training BatchNorm | Padded convolution, max pooling, skip connection, normalization, global average pooling |
| 29–30 | Diffusion MLP; diffusion residual CNN | Time-conditioned epsilon prediction with Gaussian noise and MSE |
| 31 | Unrolled LSTM | Four gates, cell state, shared recurrent weights |
| 32 | Scaled dot-product attention | Separate Q/K/V projections and softmax |
| 33 | RoPE attention | Rotary positions, isolated from the full decoder |
| 34–35 | Noncausal and causal linear attention | Positive ELU+1 features; associative matmul and recurrent KV/normalizer state |
| 36 | Input-selective SSM | Input-dependent delta/B/C and learned negative diagonal A |
| 37 | Mamba-1-style residual block | Causal depthwise convolution, selective scan, SiLU gating, output projection |
| 38–40 | Causal Transformer; modern dense decoder; top-2 MoE decoder | LayerNorm/MHA, RMSNorm/shared KV/RoPE/SwiGLU, learned routing; MoE uses packed top-2 execution |
| 41 | Online-softmax attention reference | Streaming max/normalizer equations, **not FlashAttention** |
| 42 | Native FlashAttention | **Stop:** tiled fused GPU forward and recomputing backward are not integrated |

Verified on 2026-12-14 with Mojo 1.2.0 / MAX 26.7.0 on an RTX 5090:
**41/41 implemented probes passed, 82 optimizer steps, 277 directional gradient
checks**. Maximum accepted absolute directional-gradient discrepancy: `8.05e-4`.
Two residual-CNN parameter checks needed smaller finite-difference perturbations;
the tolerance was unchanged. These are execution/correctness results, not
convergence or performance claims.

The implementation is split into small example modules:

- [ramp_common.mojo](examples/ramp_common.mojo): objectives, regularization,
  gradient and optimizer checks.
- [ramp_learning.mojo](examples/ramp_learning.mojo): regression, DNN activations,
  autoencoders, embedding networks, diffusion denoisers.
- [ramp_sequence.mojo](examples/ramp_sequence.mojo): attention, selective SSM,
  Mamba-style block, and GPU reference comparisons.
- [ramp_models.mojo](examples/ramp_models.mojo): CNN, LSTM, and decoder probes
  retained from the initial ramp.

### What a pass establishes

Each probe checks output shapes, GPU placement, finite outputs/loss/gradients,
gradient presence for every registered parameter tensor, a nonzero total
gradient, and changed weights. Every updated element is compared with the Adam
update equations, including the second step's moment history (`atol=2e-6`).
AdamW uses `lr=1e-3` and zero weight decay; regression penalties are explicitly
part of the loss and apply to weight matrices, not biases. Poisson NLL omits the
parameter-independent log-factorial term.

Before the first update, each parameter tensor gets a central directional
finite-difference check (`atol=2e-3`, `rtol=0.03`). It starts at `epsilon=1e-3`
and, on mismatch, tries `2.5e-4` and `6.25e-5` to resolve nearby nonsmooth
boundaries. It reports refinements and fails if none satisfies the same
tolerance. Diffusion noise, corruption, and timesteps remain fixed throughout
these comparisons. Model evaluations, losses, backward passes, and optimizer
updates all run on GPU; host work is initialization, constant construction,
orchestration, and scalar assertions/update references.

Additional checks compare linear and online attention against dense GPU
formulations for outputs and Q/K/V gradients. The selective scan is compared
with an independent expansion of the recurrence for outputs, input gradients,
and all parameter gradients. RoPE checks cover norm preservation, the identity at
position zero, and dot-product preservation under a common rotation. Causal
linear attention, selective SSM, Mamba, and the decoders check that changing the
last token cannot change earlier outputs. MoE routing checks include ties.
These are algebraic/reference checks and finite differences, not independent
framework parity tests.

### Scope and execution boundaries

These probes use FP32, batch 2, sequence length 5, vocabulary 11, and tiny hidden
widths. The autoencoders are deterministic, not VAEs. Diffusion uses a ten-step
linear beta schedule, two distinct timesteps, Gaussian forward noising, and a
learned timestep-conditioned noise predictor. It does not run reverse sampling
or claim a complete U-Net. The Mamba-style probe uses state size 3, convolution
width 3, delta rank 1, and expansion factor 1. Its recurrence follows the
[Mamba reference](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py):
`A_bar = exp(delta*A)` and `injection = delta*B*x`. The depthwise convolution
multiplies the current sequence and two left-padded shifts by per-channel
weights.

The five-token ramp uses the unrolled affine recurrence. Above 16 tokens,
the scan combines adjacent updates in time order as `(c*a, c*b+d)`, scans
their endpoints recursively, then fills in the intervening states. Autograd
propagates gradients back through the same tree. This reduces sequential
work at the cost of more live intermediate tensors. Run
`pixi run --locked test-sequence` on CPU and available GPU targets to compare
the convolution and scan with the token loops, including a 1,025-token scan
and input and parameter gradients for a 257-token Mamba block.

Linear attention uses `ELU(x)+1` kernel features; it is a different attention
rule from softmax, not an exact softmax acceleration. The standalone RoPE probe
uses head dimension 4. The modern decoder uses two query heads and one KV head
(the MQA endpoint of GQA). The residual CNN uses BatchNorm in training mode.
The focused layer tests cover inference. Dropout, caches, mixed precision, distributed training,
large shapes, full convergence, and speed measurements are outside this ramp.
Unrolled sequences use selection and stacking. Each selection backward still
materializes a full input gradient, so training can scale quadratically in sequence length.

The online-softmax probe evaluates exact softmax attention with one-key tiles.
It launches ordinary tensor operations, and eager autograd retains their graph;
it does **not** provide FlashAttention's SRAM tiling, reduced HBM traffic, or
recomputation-based backward memory behavior. A real FlashAttention forward /
backward integration is the next execution capability to add. Passing this
reference is not reported as passing native FlashAttention.

The MoE probe packs two assignments per token by expert on device. It gathers
the assigned rows, applies grouped up, gate and down projections, then combines
the weighted outputs with scatter-add. The GPU uses the portable tiled GEMM
with device-resident ranges. The CPU runs MAX matmul on nonempty ranges.
Each projection stacks the expert weights, so parameter copies still scale
with the number of experts. Run `pixi run --locked test-moe` to check row
counts, outputs, gradients and AdamW updates against dense execution on CPU
and any available GPU. An unused expert receives zero gradients, so previous
Adam moments decay and can still move its weights.

Beyond these boundaries, the roadmap remains DeepSeek-V3-style latent attention/shared experts and
frontier compressed sparse attention, hyper-connections, hybrid attention, and
multimodal components. Those later architectures are not implemented or tested.

References for the added families:
[DDPM](https://arxiv.org/abs/2006.11239),
[linear attention](https://arxiv.org/abs/2006.16236),
[Mamba](https://arxiv.org/abs/2312.00752), and
[FlashAttention](https://arxiv.org/abs/2205.14135).
Earlier architecture references:
[ResNet](https://arxiv.org/abs/1512.03385),
[Transformer](https://arxiv.org/abs/1706.03762),
[GQA](https://arxiv.org/abs/2305.13245),
[RoPE](https://arxiv.org/abs/2104.09864),
[SwiGLU](https://arxiv.org/abs/2002.05202), and
[Mixtral](https://arxiv.org/abs/2401.04088).
The frontier roadmap uses publicly described architectures, not a single
universal ranking:
[DeepSeek-V3](https://arxiv.org/abs/2412.19437),
[DeepSeek-V4](https://arxiv.org/abs/2606.19348), and
[Qwen3.5-Omni](https://arxiv.org/abs/2604.15804).

`pixi run --locked test-gemm` checks batched GPU SGEMM against scalar products for all four transpose combinations, including partial tiles and nonzero beta. On Linux with NVIDIA, `pixi run --locked -e bench bench-sgemm` compares SGEMM with cuBLAS.

micromojo was extracted from mojograd. The fuller tinygrad-parity implementation (ONNX, GGUF, LLM decode, sharding, TinyJit, checkpoints, the parity gate) is in this repository's history at `1a7ba4c`.

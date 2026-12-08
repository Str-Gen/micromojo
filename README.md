# mojograd

A Mojo tensor library for FP32 training and opt-in deferred forward expressions on CPU and GPU. Its tensor expressions and optimizer semantics follow [tinygrad](https://docs.tinygrad.org/tensor/).

## MNIST notebook

[Train a digit classifier in Mojo](examples/mnist.ipynb) walks through the data, a forward pass, one bias gradient, minibatch training and held-out evaluation. It also runs SGD, Adam, AdamW, LARS, LAMB and a Muon/AdamW group on the same starting model and minibatch.

Run these commands from the project root on Linux. Download the four MNIST IDX files once, or point `MNIST_DIR` at an existing extracted copy. [MNIST mirror](https://github.com/cvdfoundation/mnist)

```bash
export MNIST_DIR="${MNIST_DIR:-$HOME/.cache/mojograd/mnist}"
(
    set -e
    mkdir -p "$MNIST_DIR"
    cd "$MNIST_DIR"
    for name in {train,t10k}-{images-idx3,labels-idx1}-ubyte; do
        [ -s "$name" ] && continue
        curl -fL --retry 3 "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" -o "$name.gz"
        gzip -dc "$name.gz" > "$name.tmp"
        mv "$name.tmp" "$name"
    done
)
```

Start Jupyter in the same shell and select **Mojo (xmojo)**. The import path points the kernel at this checkout. On NVIDIA hosts xmojo also uses the assembler library from the locked Pixi environment when compiling the package's device code, even for this CPU example. [xmojo kernel](https://github.com/AnswerDotAI/xmojo)

```bash
pixi install --locked
export MODULAR_MOJO_MAX_IMPORT_PATH="$PWD"
export MODULAR_NVPTX_LIBRARY_PATH="$PWD/.pixi/envs/default/lib/libNVPTX.so"
uv run --no-project --python 3.13 --with 'xmojo==0.0.2026111705.post1' --with jupyterlab \
    jupyter lab examples/mnist.ipynb
```

## Train a model with tracking

`Trainer` runs a supervised classification loop on any `Model` (a `Stateful` struct with `forward`). It covers warmup plus cosine or linear learning-rate decay, global-norm gradient clipping, periodic evaluation, checkpoints and exact resume. `examples/train_mnist.mojo` trains an MLP or a small CNN on MNIST with it.

```sh
pixi run train-mnist -- --device gpu --epochs 5 --hidden 2048 --batch-size 512
pixi run train-mnist -- --device cpu --model cnn --wandb offline
pixi run train-mnist -- --resume runs/<name>/checkpoints/step_1170.safetensors
```

Each run writes `runs/<name>/config.json`, `metrics.jsonl` and `checkpoints/step_N.safetensors`. With `--wandb online` (the default) the same run also goes to Weights & Biases. It uses project `mojograd`, group `mnist-<model>` and tags for model, optimizer, device and dataset. Its config records every hyperparameter plus the git commit, branch, dirty flag, device and toolchain. Metrics share the `trainer/step` axis. `val/loss` and `val/accuracy` summarize as min and max, and each evaluation uploads its checkpoint as a new version of the run's `model` artifact, aliased `latest` and, when it improves, `best`. W&B's system panel shows GPU and CPU utilization next to `perf/samples_per_second`, `perf/step_ms` and `perf/tflops`.

The W&B key is read from `WANDB_API_KEY` or from a `wandb.key` file in the working directory (`MOJOGRAD_WANDB_KEY_FILE` overrides the path). The file is gitignored. The key is only placed in the Python process environment and is never written to the run directory or `~/.netrc`. `--wandb offline` records locally for a later `wandb sync`; `--wandb disabled` skips W&B entirely.

The loop keeps a GPU step asynchronous. `ArrayDataset` uploads the dataset once and `DataLoader` gathers each shuffled minibatch on the device, so a step only transfers the batch's row indices. The loss and gradient norm accumulate on the device and are read back only at logging and evaluation boundaries, and `clip_grad_norm` computes its coefficient on the device. Epoch *e* shuffles with `RNG(seed + e)`, so a resumed run replays the same batches. A checkpoint restores model, optimizer and RNG state, and the resumed loss matches the uninterrupted run bit for bit.

## Performance

FP32 GEMMs dominate training, and neither backend uses a vendor BLAS.

- **GPU**: `mojograd/_gemm.mojo` is a pipelined SGEMM on the CUDA cores. Warps own 64×64 output tiles and each lane an 8×16 sub-tile. A four-stage `cp.async` pipeline streams 8-deep slices of A and B into shared memory while the FMAs run, and transposes k-contiguous operands element by element on the way in, so `Aᵀ·B`, `A·Bᵀ` and batches never materialize a transpose. Shapes with many output tiles use 256×128 block tiles, one block per SM, which move a quarter less data from L2 per FMA. That matters because FP32 GEMM is power-capped on an RTX 5090, so saved energy becomes clock speed. Other shapes use 128×128 tiles, two blocks per SM. Whole waves of tiles run one block per tile. The tiles left over for a final, mostly idle wave split the reduction across the free slots, and a second pass sums the partials in a fixed order, so results stay deterministic. On an RTX 5090 it runs at 0.83–1.12× the speed of cuBLAS FP32 across training shapes (0.98× at 4096³), up from 0.51–0.82×; `pixi run -e bench bench-sgemm` measures it against cuBLAS. [SGEMM benchmark](benchmarks/README.md#fp32-gemm-against-cublas)
- **CPU**: products of at least 2¹⁸ multiply-adds use MAX's multithreaded `linalg` matmul (about 0.7 TFLOPS at 4096³ on a 16-core Ryzen 9 5950X). Smaller ones keep the sequential-K loop, which is faster at that size and preserves the reference rounding the tinygrad oracle checks. A weight gradient with a small output and a deep reduction gives MAX few tiles to parallelize, so it instead splits the reduction across threads as outer-product partials.
- `linear` multiplies by the stored `[out, in]` weight with an `x·Wᵀ` GEMM. Its weight gradient comes straight from `Gᵀ·X`, so no transposed copy is made in either direction.
- `conv2d` builds its im2col operand with a tiled take: the host plans one group of one sample and the device repeats it, so per-step host work and uploads don't grow with batch or channels. The batch folds into the GEMM rows, so the filters are never broadcast per sample. `max_pool2d` reduces windows in place, and its adjoint routes gradients through a per-plane inverse map. Neither direction materializes the windows.
- Integer-label `cross_entropy` runs as one row kernel forward and one backward. `clip_grad_norm` uses one partial-sum launch per gradient and scales in place on the device.
- GPU sums with many terms per output use block-parallel tree reductions, split across several blocks when there are few outputs (bias gradients). Reductions over trailing, leading or a middle run of kept axes use closed-form offsets on both backends.
- Adding a bias-shaped operand broadcasts inside the kernel instead of expanding it first. On the CPU, simple strided views (permutes, broadcasts) are copied row by row.
- AdamW and Adam update each dense parameter, first moment and second moment in one fused in-place pass on either backend.
- Elementwise, broadcast, gather and reduction fallbacks on the CPU run on the MAX worker pool, and the common elementwise ops are SIMD-vectorized.

`pixi run bench-step -- {cpu|gpu} [batch] [hidden] [steps] [mlp|cnn]` times the forward, backward and optimizer phases of a training step. On the RTX 5090, a 784→4096→4096→10 MLP at batch 2048 trains at about 440,000 samples/s (≈53 TFLOPS sustained). The MNIST CNN in `examples/train_mnist.mojo` (two 3×3 convolutions with max pooling) runs at about 220,000 samples/s on the GPU at batch 1024. Small models at small batch sizes are bound by per-op host overhead rather than GPU time.

## Train a layer

The example trains a two-output ReLU layer with Muon on the weight matrix and AdamW on the bias. Both backends use the same training loop. On GPU, tensor values, intermediate gradients, and optimizer state live in MAX device buffers. The host schedules operations and reads the loss at each reporting interval.

```sh
pixi run train       # CPU
pixi run train-gpu   # GPU
```

Create one GPU context and use it for every input and parameter in a graph. The following is a complete update for a single input row.

```mojo
from mojograd import AdamW, GPU, Muon, Tensor


def main() raises:
    var gpu = GPU()
    var x = Tensor.on_gpu(gpu, [1, 2], [1, 2])
    var target = Tensor.on_gpu(gpu, [3], [1, 1])
    var weights = Muon(Tensor.on_gpu(gpu, [0.5, 1], [2, 1], requires_grad=True))
    var bias = AdamW(Tensor.on_gpu(gpu, [0.25], [1], requires_grad=True))

    var error = (x @ weights.parameter() + bias.parameter()).relu() - target
    var loss = (error * error).mean()
    loss.backward()
    weights.step()
    bias.step()
    print(loss.item())
```

A layer can keep its original parameter handles across updates. Retrieve the same handle from an optimizer with `parameter()`.

- **Muon** flattens each weight to `[shape[0], -1]` for Newton–Schulz iteration, so vectors and higher-rank weights work. It supports custom polynomial coefficients, iteration count, momentum, Nesterov updates and decoupled weight decay. An empty coefficient list bypasses orthogonalization. Zero iterations with nonempty coefficients still normalize the update.
- **AdamW** accepts scalar and tensor parameters. Its defaults are learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8 and decoupled weight decay 0.01. `Adam` uses the same update with zero weight decay.
- **SGD** supports momentum, Nesterov updates, weight decay and classic momentum, which applies the learning rate before accumulating velocity. **LARS** and **LAMB** scale updates by layer-wise trust ratios.

Pass a list of tracked leaves to an optimizer. `AdamW` and `Muon` also take a single tensor. Optimizer registration preserves order, deduplicates repeated handles within each optimizer and retains untracked tensors as buffers. Use an `OptimizerGroup` to step several optimizers with their own settings. The group takes common `Optimizer` handles, exposed as `optimizer` on `AdamW` and `Muon`. Group indexing returns a handle to the same optimizer state.

`step()` updates the original leaves in place and retains their gradients. `zero_grad()` clears them. A missing gradient raises before any group is stepped, while a computed zero gradient still allows momentum and weight decay to apply. Passing `training=False` to `step()` raises before updating state. The common optimizer handle exposes `momentum_buffers()`, `first_moments()`, `second_moments()` and `beta_powers()` for state inspection. For SGD, LARS, Adam, AdamW and LAMB, `fused=True` packs parameters into one update and one buffer per state kind. Packed concatenation uses the host when the inputs are on GPU.

The original stateless SGD example remains available with `pixi run train-sgd`.

## Tensor operations

Construct CPU tensors with `Tensor(value)` or `Tensor(flat_values, shape)`. Construct GPU tensors with `Tensor.on_gpu(gpu, flat_values, shape)`. The scalar shape is `[]`. A zero dimension gives an empty tensor.

Both backends support broadcasting for `+`, `-`, `*`, and `/`, vector and batched matrix multiplication with `@`, `matmul()`, or `dot()`, `relu()`, and axis reductions. FP32 expressions can use `reciprocal()`, `sqrt()`, `rsqrt()`, `sin()`, `cos()`, `tan()`, `exp()`, `exp2()`, `log()`, and `log2()`. Mark leaves with `requires_grad=True` and call `backward()` on a scalar loss.

Tensor copies share their graph node. Use `is_same(other)` to check node identity. The accessors `shape()`, `values()`, and `grad()` return independent lists. On GPU, `values()`, `grad()`, and `item()` synchronize and copy results to the host.

For a nonscalar result, pass a same-shape, same-device seed to `backward(seed)`. Each call adds its contribution to the gradients of tracked leaves and intermediates. `grad_tensor()` returns a tensor handle that sees subsequent accumulation until `zero_grad()`. Use `output.gradient([x.copy()], seed)` for a differentiable result that leaves accumulated gradients untouched. Omit the seed for a scalar output.

`detach()` returns an untracked alias of the same storage. `clone()` copies the values and preserves the gradient edge. `assign(source)` copies broadcast values into a leaf or an untracked view. Gradients through earlier expressions use the saved forward values.

`Tensor.einsum(formula, operands)` accepts a list of FP32 tensors. It supports repeated labels for diagonals, ellipses for batch axes, and explicit or inferred output order. Matrix products and einsum support seeded backward through logical views. `qr()` returns full `(Q, R)`. `svd(full_matrices=False)` returns reduced `(U, S, Vt)`, and full factors are the default. QR and SVD require untracked finite FP32 input and compute on the host. GPU factors are copied back to the input device.

## Deferred FP32 expressions

Wrap an eager `Tensor` in `DeferredTensor` to take a device-local snapshot of its logical values. Arithmetic, ReLU, matmul and sum record expressions. Slice, permute, expand and reshape update the logical view. Shape and placement are available before execution.

```mojo
from mojograd import DeferredTensor, Tensor

def main() raises:
    var x = DeferredTensor(Tensor([1, 2, 3], [3]))
    var one = DeferredTensor(Tensor(1.0))
    var shared = x + one
    var total = (shared * shared).sum()
    x.assign(x + one)
    print(x.values())                # [2.0, 3.0, 4.0]
    print(total.realize().item())    # 29.0
    print(shared.values())           # [2.0, 3.0, 4.0]
```

`realize()` caches the requested value on its originating device. Use `realize_all` to schedule several outputs together, share their dependencies, and count materialized expressions and fused regions. Linear pointwise chains can run in a single CPU loop or GPU kernel. An intermediate evaluated inside a fused region can be realized separately later. Pass `fuse=False` to run the scheduled expressions individually.

`values()` and `item()` realize before reading, while `to_tensor()` exports an independent untracked eager copy. Copies and views of a deferred handle share pending writes. Each expression reads the versions visible when it was built, even if a later write is realized first. Strided GPU assignment uses host staging.

Set `requires_grad=True` on deferred input snapshots to retain the graph for first-order differentiation. `loss.gradient([weight.copy()])` records the gradient of a scalar loss with respect to a watched tensor. Non-scalar outputs take an explicit seed. Targets must cover their full backing in order. Call `weight.sgd_step(gradient, learning_rate)` to queue a plain SGD update. An assignment starts a new version and ends gradient propagation at that version. Compute gradients before advancing the parameters. Realize the loss and updated parameters together to share scheduled work.

On a GPU, call `GPU.reset_execution_stats()` before realization and `GPU.execution_stats()` afterward to read kernel launches, copies, fills and peak live allocation bytes for that stream. Measure before calling `values()` to exclude readback. Peak live bytes count allocations owned by mojograd, including device metadata buffers. The count excludes host staging and GPU allocator or driver memory.

## Captured FP32 functions

`TinyJit` records a deferred graph from a Mojo function and reuses its schedule with fresh buffers. Declare fixed extents with `Dimension(size)` and bounded extents with `Dimension(name, minimum, maximum)`. Reuse a name to require equal extents across input axes. The bounds are inclusive.

```mojo
from mojograd import DeferredTensor, Dimension, Tensor, TinyJit

def product(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    return [inputs[0] * inputs[1]]

def main() raises:
    var length = Dimension("length", 1, 8)
    var product_jit = TinyJit[product]([[length.copy()], [length.copy()]])
    var y = DeferredTensor(Tensor([2, 3], [2]))
    var x = DeferredTensor(Tensor([4, 5], [2]))
    print(product_jit([x^, y.copy()])[0].values())  # [8.0, 15.0]
    var fresh = DeferredTensor(Tensor([6, 7], [2]))
    print(product_jit([fresh^, y^])[0].values())      # [12.0, 21.0]
    print(product_jit.compilation_count())          # 1
```

The builder records expressions from input metadata. Pass writable state as the second argument to the call. Each state slot uses a distinct deferred binding and covers its full backing shape. The builder can compute gradients and queue assignments through those slots. Replay publishes the new versions through the caller's state handles once the schedule succeeds. Each returned value is a realized snapshot of its call. Compute gradients that depend on function inputs inside the builder.

Each concrete shape signature, set of watched inputs and state slots, and device stream gets its own schedule. `compilation_count()` counts cached schedule builds over the instance's lifetime. `reset()` drops cached schedules and triggers a fresh build on the next call. Replay uses the existing CPU or MAX execution path.

## Custom FP32 kernels and inspection

Provide a named `CustomKernel` with a forward function and an optional
per-input adjoint. The same descriptor works with eager `Tensor.custom_kernel`
and `DeferredTensor.custom_kernel` inside a `TinyJit` builder. Both take the
output shape explicitly. Callbacks receive read-only tensor operands by
contract. Without an adjoint, the output is untracked.

```mojo
from mojograd import CustomKernel, DeferredTensor, Tensor, inspect_schedule, profile_realize

def forward(inputs: List[Tensor]) raises -> Tensor:
    return inputs[0] * inputs[0]

def adjoint(index: Int, seed: Tensor, inputs: List[Tensor]) raises -> Tensor:
    var scaled = seed * inputs[0]
    return scaled + scaled

def main() raises:
    var x = DeferredTensor(Tensor([2.0, 3.0], [2]), requires_grad=True)
    var kernel = CustomKernel("square", forward, adjoint)
    var y = DeferredTensor.custom_kernel(kernel, [x.copy()], x.shape())
    var dx = y.sum().gradient([x.copy()])[0].copy()
    var schedule = inspect_schedule([y.copy()])
    print(schedule.nodes[schedule.groups[0][0]].name)
    var profile = profile_realize([y.copy(), dx.copy()])
    print(profile.schedule.expressions, y.values(), dx.values())
```

`Tensor.unsafe_launch_binary_kernel` compiles a scalar callback for CPU and GPU.
It hands the callback two read-only pointers to dense logical inputs. The
callback is responsible for bounds and returns one scalar per output element.
The custom GEMM fixture shows a native launch paired with a tensor-based adjoint.

`inspect_schedule` returns graph nodes, logical views, and groups in dispatch
order before execution. `profile_realize` records elapsed host time per group,
synchronizing GPU work around timed dispatches, and returns before and after
GPU counter snapshots on GPU. A group can execute multiple device kernels.

`Variable(name, minimum, maximum, multiple_of=...)` accepts signed integer
bindings and validates their bounds and divisibility. A binding can be unbound
or converted to an explicitly typed scalar with `binding.tensor[dtype]()`.
Pass that scalar as an input to replay different values in one FP32 capture.

## Device placement and sharding

`GPU(ordinal)` opens a stream on a process-visible GPU. Reuse the handle for
operations on that stream. `gpu.api()` and `gpu.name()` report the MAX backend
and device model. `Tensor.to` and `TypedTensor.to` take a GPU handle or `None`
for CPU. A transfer materializes the logical view and keeps its dtype. Eager
FP32 gradients travel back to the source stream. A transfer to the current
stream returns the existing handle.

```mojo
from mojograd import GPU, ShardedTensor, Tensor, all_reduce_sum

def main() raises:
    var first = GPU(0)
    var second = GPU(1)
    var devices: List[Optional[GPU]] = [first.copy(), second.copy()]
    var x = Tensor.on_gpu(first, [1, 2, 3], [3], requires_grad=True)
    var shards = ShardedTensor.split(x, devices, 0, [1, 2]).shards()
    var totals = all_reduce_sum([shards[0].sum(), shards[1].sum()])
    totals[0].square().backward()
    print(totals[0].item(), x.grad())  # 6.0, [12.0, 12.0, 12.0]
```

Without explicit sizes, `split` requires equal shard lengths. `gather`
concatenates the shards on a chosen device. `left_matmul` multiplies a rank-two
input by column-sharded weights. For AdamW, register the tracked local parameter
leaves in one optimizer per device and step them with `OptimizerGroup`.

`DeferredTensor.to` records transfers in the graph. `realize_all` schedules
mixed-device outputs in dependency order, and deferred gradients follow the
recorded placements. Cross-stream transfers stage through host memory and
wait for the source. Sum all-reduce reduces on the first rank and broadcasts
to the other ranks.

## Spatial operations

FP32 `conv2d` and `conv_transpose2d` operate on tensors shaped `[batch, channels, spatial...]`. The weights use `[out_channels, in_channels / groups, kernel...]` for convolution and `[in_channels, out_channels / groups, kernel...]` for transposed convolution. Spatial options take a one-element list for a uniform value or one element per axis. Explicit 2D padding uses `[left, right, top, bottom]`, and negative padding crops.

```mojo
from mojograd import Tensor

def main() raises:
    var x = Tensor([1, 2, 3, 4, 5, 6], [1, 1, 2, 3], requires_grad=True)
    var weight = Tensor([1, -1], [1, 1, 1, 2], requires_grad=True)
    var output = x.conv2d(weight, padding=[1, 0, 0, 0])
    output.sum().backward()
    print(output.values())  # [-1.0, -1.0, -1.0, -4.0, -1.0, -1.0]
    print(weight.grad())    # [12.0, 21.0]
```

Pooling operates over the trailing axes specified by the kernel. Stride defaults to the kernel size. Average pooling supports `ceil_mode` and `count_include_pad`. `max_pool2d_with_indices()` returns values and flattened INT32 spatial indices for `max_unpool2d()`. `interpolate(size)` resizes the trailing axes using linear, `nearest`, or `nearest-exact` sampling. Linear interpolation supports `align_corners`. These operations compose with seeded backward.

## Layers, losses, and offline data

Layers with random weights take an explicit `RNG`. Their FP32 parameters are tracked leaves. Pass `device=gpu` when constructing layers for GPU inputs. BatchNorm uses batch statistics and updates running state with `training=True`. The default call uses the running statistics when tracking is enabled. Read the state through `running_mean()`, `running_var()`, and `num_batches_tracked()`.

```mojo
from mojograd import BatchNorm, Conv2d, Linear, RNG, Tensor, TypedTensor, cross_entropy

def main() raises:
    var rng = RNG(349)
    var conv = Conv2d(rng, 1, 2, [2, 2])
    var norm = BatchNorm(2)
    var head = Linear(rng, 2, 3)
    var images = Tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [2, 1, 3, 3])
    var labels = TypedTensor[.int32]([0, 2], [2])
    var features = norm(conv(images), training=True).relu().avg_pool2d([2, 2])
    var loss = cross_entropy(head(features.reshape([2, 2])), labels)
    loss.backward()
    var weight = head.weight.copy()
    weight.assign(weight.sgd(0.125))
    weight.zero_grad()
    print(loss.item())
```

`cross_entropy` accepts integer labels or dense targets with the class axis at 1, or 0 for a vector. `sparse_categorical_crossentropy` takes class-last logits and supports ignored labels. The binary losses accept probabilities or logits, and `nll_loss` takes log-probabilities and optional class weights.

`Embedding` accepts typed integer indices. `LSTMCell` returns the next hidden and cell state as a tuple. `scaled_dot_product_attention` takes an explicit RNG and supports causal, boolean and additive masks, grouped-query attention, and training dropout.

`mnist(directory)` reads extracted MNIST or Fashion-MNIST IDX files. `cifar(directory)` reads the five CIFAR-10 binary training batches and the test batch. Both return `((train_images, train_labels), (test_images, test_labels))` with UINT8 NCHW images and labels. Use `decode_idx` or `decode_cifar` for bytes already in memory.

## State and checkpoints

Built-in layers implement `Stateful`. A composite model implements `add_state` to register its tensor fields and call each child's `add_state` with a dotted prefix. `get_state_dict(model)` gives live handles. `get_parameters(model)` returns tracked FP32 leaves for an optimizer. State dictionaries also carry untracked buffers, including BatchNorm's running statistics and INT64 batch count.

```mojo
from mojograd import AdamW, Linear, RNG, StateDict, get_parameters, load_checkpoint, save_checkpoint

def main() raises:
    var rng = RNG(42)
    var layer = Linear(rng, 3, 2)
    var adam = AdamW(get_parameters(layer))
    var state = StateDict()
    layer.add_state(state, "model")
    adam.add_state(state, "optimizer")
    save_checkpoint("training.safetensors", state, rng)
    load_checkpoint("training.safetensors", state, rng)
```

Save after a completed step and call `zero_grad()` before the next forward and backward. To resume into fresh objects, construct the same layers, optimizer algorithms and options, register them under the same names and in the same parameter order, and bind the RNG to the intended device. The checkpoint restores tensor buffers, learning rates, and CPU and GPU RNG stream positions. The caller supplies the architecture, static optimizer options, and data position.

Safetensors I/O is backed by the [`safetensors-mojo`](https://prefix.dev/channels/modular-community/packages/safetensors-mojo) package from the modular-community channel. `SafeWriter.add(name, typed_tensor)` stores logical tensor values. `SafeWriter.save(path, metadata=...)` validates the complete layout and atomically replaces the destination. `SafeArchive(path)` validates the header in the package's strict mode and reads no tensor bytes until `load[dtype](name, device=...)` materializes an entry. Both support the 13 concrete `TypedTensor` dtypes. `load_state_dict(model, archive)` loads model state from an archive, checks dtype and shape, and updates existing handles. Use `strict=False` for partial weights. `FileTensor[dtype](path, shape, offset=...)` opens a read-only little-endian byte region. Call `materialize()` to read it into a tensor on CPU or pass `device=gpu` for upload.

Use `DiskTensor[dtype]` for shared mappings of raw files on Linux or macOS.
`create(path, shape)` creates a zero-filled file at a new path. Open existing
files with `DiskTensor[dtype](path, shape, offset=..., writable=True)` to enable
writes. Reshape, contiguous shrink and bitcast views retain the mapping and
share updates. `assign` copies from a same-shape typed tensor, `materialize`
copies to independent CPU or GPU storage, and `synchronize` flushes writes.
Keep the file size fixed while its mapping is live.

```mojo
from mojograd import DiskTensor, TypedTensor

def main() raises:
    var raw = DiskTensor[.uint8].create("values.bin", [16])
    var region = raw.shrink([(4, 12)]).bitcast[.int32]()
    region.assign(TypedTensor[.int32]([16777217, -3], [2]))
    region.synchronize()
    print(region.materialize().values())  # [16777217, -3]
```

## ONNX inference

`OnnxRunner(path)` loads a standard-domain FP32 inference graph. Supply
named tensors to `run` and look up the returned outputs by name. Each run
binds symbolic input dimensions from the supplied tensors. Initializers
can use embedded FP32 fields or a byte range in a sibling file.

```mojo
from mojograd import OnnxRunner, Tensor

def main() raises:
    var model = OnnxRunner("model.onnx")
    var inputs = Dict[String, Tensor]()
    inputs["features"] = Tensor([0.5, -1.0, 2.0], [1, 3])
    print(model.run(inputs)["logits"].values())
```

The runner accepts opset 13 or newer for `Gemm`, `MatMul`, `Add`, `Sub`,
`Mul`, `Div`, `Exp`, `Relu`, `Sigmoid`, `Tanh`, `Softmax` and `Identity`.
Pass `device=gpu` to place the initializer tensors and supply feeds on
that context.

## GGUF inference

`GGUFArchive(path)` indexes a little-endian GGUF v2 or v3 file. For a split
archive, pass the first numbered file. Use `shape`, `dtype`, `ggml_type`,
`scalar` and `array` to inspect metadata, then call `load[dtype](name)` to
materialize a weight. The archive supports eight native GGML dtypes and
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4 and Q1_0.
Dequantization runs on the host before optional upload.

```mojo
from mojograd import GGUFArchive, GGUFTokenizer, GGUFTransformer

def main() raises:
    var archive = GGUFArchive("model.gguf")
    var tokenizer = GGUFTokenizer(archive)
    var model = GGUFTransformer(archive, max_context=256)
    var ids = tokenizer.encode("Hello")
    var logits = model.prefill(ids)
    var next_token = Int(logits.as_typed().argmax().item())
    if not tokenizer.is_end(next_token):
        print(model.decode(next_token).shape())
```

The tokenizer handles ASCII ordinary text and literal special tokens.
`decode_bytes` returns the original byte sequence, including partial UTF-8.
The caller can use `bos_id` to prepend a beginning-of-sequence token when the
model expects one. Dense Llama, Qwen2 and Qwen3 inference accepts one token
sequence at a time. `prefill` replaces the cache and `decode` appends one
token. Both return the last position's FP32 logits. Loaded weights and
cached keys and values use dense FP32 storage, with FP16 rounding at load
and cache boundaries by default. Use `half_weights=False` to preserve
weight precision during loading. See the inventory for verified formats
and model variants. [Behavior inventory](docs/tinygrad-inventory.md)

## Reductions and scans

`Tensor` provides `sum`, `prod`, `mean`, `min`, `max`, `variance`, `std`, and `logsumexp`. Pass one axis, use `axes=[...]` for multiple axes, or omit axes to reduce the whole tensor. Negative axes count from the end. With `keepdim=True`, reduced dimensions have length one. Call `backward(gradient)` to seed a tracked output with a tensor of the same shape and placement.

```mojo
from mojograd import Tensor

def main() raises:
    var x = Tensor([1, 2, 3, 4, 5, 6], [2, 3], requires_grad=True)
    var totals = x.sum(-1, keepdim=True)
    totals.backward(Tensor([2, -3], [2, 1]))
    print(totals.values())  # [6.0, 15.0]
    print(x.grad())         # [2.0, 2.0, 2.0, -3.0, -3.0, -3.0]
```

FP32 tensors also support `cumsum`, `softmax`, and `log_softmax` with backward. Softmax and log-softmax subtract a per-slice maximum before exponentiation. `TypedTensor` provides dtype-aware reductions, inclusive scans, and ordering and selection through `sort`, `argsort`, `topk`, `argmax`, and `argmin`. Ordering preserves the original indices of equal finite values. See the inventory for verified cases. [Behavior inventory](docs/tinygrad-inventory.md)

## Movement and views

`Tensor` and `TypedTensor` support basic slicing, integer selection, axis insertion, permutation, expansion, reshape, and constant padding. Use `Slice(start, stop, step)` with optional endpoints and signed steps. An omitted trailing slice keeps that axis. `expand` accepts `-1` to keep an axis, and `reshape` accepts one inferred dimension.

```mojo
from mojograd import Slice, Tensor

def main() raises:
    var x = Tensor([1, 2, 3, 4, 5, 6], [2, 3])
    var view = x.slice([Slice(), Slice(1)]).permute([1, 0])
    var expanded = view.expand([2, -1, -1]).reshape([4, 2]).realize()
    var dense = expanded.contiguous()
    expanded.set_element(0, 9)
    print(x.values())      # [1, 9, 3, 4, 5, 6]
    print(dense.values())  # [2, 5, 3, 6, 2, 5, 3, 6]
```

Movement views retain their allocation through `realize()`. `contiguous()` gathers mapped layouts into row-major storage and can share storage for an existing contiguous range. Zero padding is a masked view. A nonzero fill materializes the padded result. `set_element()` writes one flat logical index through an untracked view and rejects writes to virtual padding. FP32 movement participates in backward, including summing the gradient contributions of repeated elements.

## Indexed operations

Use `gather(axis, indices)` for per-coordinate reads and `index(axes, indices)` for broadcast integer indexing. Advanced indexing wraps negative indices once. Out-of-range reads return zero. `masked_select(mask)` reads true entries in logical row-major order. Pass a size to truncate the result or pad it with a fill value.

```mojo
from mojograd import Tensor, TypedTensor

def main() raises:
    var x = Tensor([10, 20, 30], [3], requires_grad=True)
    var indices = TypedTensor[.int32]([2, 0, 2], [3])
    var selected = x.gather(0, indices)
    selected.sum().backward()
    print(selected.values())  # [30.0, 10.0, 30.0]
    print(x.grad())           # [1.0, 0.0, 2.0]
```

`scatter` returns an updated tensor using the last source value for each repeated destination. `scatter_sum` adds repeated updates and takes an optional `include_self` flag. For in-place writes, call `assign` on an untracked view or use `set_index` with advanced indices. Both read the source before writing to shared storage. Use `cat` to join two tensors, and `split` with explicit lengths or a fixed part size to obtain storage-sharing slices.

## Concrete dtypes

`TypedTensor[dtype]` supports bool, signed and unsigned integers from 8 to 64 bits, FP16, BF16, FP32, and FP64. Construct it from a flat list and shape, or use `scalar`, `full`, `zeros`, `ones`, or integer `arange`.

```mojo
from mojograd import TypedTensor

def main() raises:
    var signed = TypedTensor[.int8]([-1, 127], [2])
    var unsigned = TypedTensor[.uint8].ones([2])
    var sum = signed + unsigned
    print(sum.dtype(), sum.values())  # int16 [0, 128]
    print(sum.cast[.uint8]().values())
    print(sum.bitcast[.uint8]().shape())  # [4]
```

Use `add_scalar`, `sub_scalar`, and `mul_scalar` for weak scalar promotion. Results use concrete dtypes at each operation. `Tensor.as_typed()` exposes an untracked FP32 tensor with its layout. `Tensor.from_typed()` shares the allocation and layout with a new graph leaf. Typed arithmetic and casts on GPU storage stage through the host. See the inventory for verified coverage and open dtype behavior. [Behavior inventory](docs/tinygrad-inventory.md)

## Seeded sampling and dropout

`RNG` owns the seed and the counters for CPU and the default GPU. Pass the same instance to each operation that should advance the same stream. `manual_seed` resets the counters and device registration order. `rand` and `randn` return concrete typed tensors and default to FP32. Use `Tensor.from_typed` to make an initialized parameter a tracked FP32 leaf.

```mojo
from mojograd import RNG, Tensor

def main() raises:
    var rng = RNG(42)
    var weight = Tensor.from_typed(
        rng.glorot_uniform([3, 2]), requires_grad=True
    )
    var x = Tensor([1, 2, 3], [1, 3])
    var activations = x @ weight
    var training = activations.dropout(rng, 0.25, training=True)
    training.sum().backward()
    var evaluation = activations.dropout(rng)
    print(evaluation.values())
```

Eval and the probability endpoints consume no random words. Training dropout saves the forward mask for backward. FP32 initializer helpers include uniform, normal, scaled uniform, Glorot uniform, and Kaiming uniform and normal. `randint`, `randperm`, and `multinomial` return INT32. Multinomial accepts rank-one or rank-two FP32 weights and uses the RNG's default device for replacement draws before returning indices on the weights' device. Random generation runs on the host and uploads results to GPU storage when requested.

## Pointwise operators on concrete dtypes

Broadcast typed tensors with `/` for true division, `//` for floor division, and `%` for floor remainder. `trunc_div()` rounds toward zero, and `fmod()` follows the dividend’s sign for integer inputs. Use the comparison methods `eq`, `ne`, `lt`, `le`, `gt`, and `ge` to produce boolean tensors. A boolean tensor can select from two broadcastable branches with `where()`.

```mojo
from mojograd import TypedTensor

def main() raises:
    var values = TypedTensor[.int8]([-7, 5, 7, -5], [2, 2])
    var divisors = TypedTensor[.int16]([3, -3], [2])
    var quotient = values // divisors
    var remainder = values % divisors
    var keep = remainder.ne(TypedTensor[.int16].scalar(0))
    print(keep.where(quotient, remainder).values())  # [-3, -2, 2, 1]
```

Integral tensors support bitwise and shift methods. Boolean tensors support `bitwise_and()`, `bitwise_or()`, `bitwise_xor()`, and `bitwise_not()`. Typed math includes the FP32 functions above, as well as rounding, powers, minimum and maximum, sigmoid, tanh, and floating-point classification.

## Verification

The lockfile targets Linux x86-64 with Mojo 1.2.0, MAX Core 26.7.0 and safetensors-mojo 0.9.1. safetensors-mojo ships a precompiled package built for exactly `mojo-compiler ==1.2.0`, so upgrade the compiler and safetensors-mojo together; prefix.dev lists the compiler each release was built against. GPU execution has been tested on an NVIDIA GeForce RTX 5090.

```sh
pixi run test
pixi run test-gpu
uv run --script tests/compare_tinygrad.py --gpu
```

The differential runner compares shared fixtures against tinygrad HEAD (the local checkout in `tinygrad/`) on CPU. It checks the layer loss and gradients and the Muon and AdamW training checkpoints and final parameters on each requested Mojo backend. The CPU replay also covers SGD, storage views, movement and aliasing, and the concrete dtype matrix. It also checks pointwise values, axis reductions, scans, ordering, indexed reads and writes, FP32 gradients through broadcasting and movement, vector and batched products, einsum, QR and SVD invariants, seeded sampling and initialization, and dropout in train and eval modes. The offline classifier fixture compares two updates and an eval pass against tinygrad. Negative controls cover axis, tie order, dtype, gradients, signed zero, infinity, NaN, RNG advancement, distribution bias, and running normalization variance. Omit `--gpu` for a CPU-only comparison. The inventory documents fixture inputs, tolerances, and open cases. [Behavior inventory](docs/tinygrad-inventory.md)

Headless Codex sessions can run these GPU tasks on an NVIDIA device. [Setup and verification](docs/headless-gpu.md)

## Roadmap

The release milestones and acceptance tests for tinygrad parity are in the [v0.25 roadmap](ROADMAP.md).

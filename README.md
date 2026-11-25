# mojograd

An eager Mojo tensor library for FP32 training on CPU and GPU. Its tensor expressions and optimizer semantics follow [tinygrad](https://docs.tinygrad.org/tensor/).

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

Each optimizer owns one parameter. Call `parameter()` in each forward pass to get the current tracked leaf. A successful `step()` installs a fresh leaf and retains the optimizer history. Earlier tensor handles still refer to their original values. Multiple backward calls on a leaf accumulate gradients until you call `zero_grad()` or use a fresh leaf.

- **Muon** accepts rank-two weights. Defaults match tinygrad 0.14.0 for learning rate (0.001), momentum (0.95), Nesterov momentum (enabled), weight decay (0.1), and Newton–Schulz iterations (5). Tall and wide weights both use the smaller Gram matrix.
- **AdamW** accepts any supported shape, including scalar and vector parameters. Defaults are learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8, and decoupled weight decay 0.01.
- Plain SGD is available through `parameter = parameter.sgd(lr)`. Run the original example with `pixi run train-sgd`.

## Tensor operations

Construct CPU tensors with `Tensor(value)` or `Tensor(flat_values, shape)`. Construct GPU tensors with `Tensor.on_gpu(gpu, flat_values, shape)`. The scalar shape is `[]`. All other dimensions must be positive.

Both backends support broadcasting for `+`, `-`, and `*`, rank-two matrix multiplication with `@` or `matmul()`, `relu()`, `reshape(shape)`, and whole-tensor `sum()` and `mean()`. Mark leaves with `requires_grad=True` and call `backward()` on a scalar loss.

Tensor copies share their graph node. The accessors `shape()`, `values()`, and `grad()` return independent lists. On GPU, `values()`, `grad()`, and `item()` synchronize and copy results to the host.

## Verification

The lockfile targets Linux x86-64 with Mojo 1.2.0 and MAX Core 26.7.0. GPU execution has been tested on an NVIDIA GeForce RTX 5090.

```sh
pixi run test
pixi run test-gpu
uv run --script tests/compare_tinygrad.py --gpu
```

The differential runner compares shared fixtures against tinygrad 0.14.0 on CPU. It checks the layer loss and gradients and the Muon and AdamW training checkpoints and final parameters on each requested Mojo backend. The CPU replay also covers SGD and runs negative controls for axis, dtype, and gradients. Omit `--gpu` for a CPU-only comparison. The inventory documents fixture inputs, tolerances, and open cases. [Behavior inventory](docs/tinygrad-inventory.md)

## Roadmap

The release milestones and acceptance tests for tinygrad 0.14.0 parity are in the [v0.25 roadmap](ROADMAP.md).

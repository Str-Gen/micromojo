# micromojo

A small Mojo tensor library: tensors, reverse-mode autograd, layers, optimizers and an FP32 SGEMM. The same code runs on CPU and GPU. Semantics follow [tinygrad](https://docs.tinygrad.org/tensor/).

## One code path for every device

`Device()` is the host, through MAX's `DeviceContext(api="cpu")`. `Device.gpu()` is a GPU. Tensors live in `DeviceBuffer`s on both. Each op is a single closure that `Device.launch` hands to MAX's `elementwise`, so no kernel is written twice. `launch` takes a per-index cost hint: MAX's CPU `elementwise` sizes its thread split for cheap elements, so costly kernels (reductions, `col2im`) are split with `sync_parallelize`. The only per-device branch outside `launch` is the GEMM: our pipelined SGEMM on GPU and MAX's `linalg` matmul on CPU, plus a split-K path for weight gradients with a deep reduction, behind one `gemm` call.

| File | Contents |
|---|---|
| `micromojo/device.mojo` | `Device`, upload and download, `launch`, strided offsets |
| `micromojo/tensor.mojo` | `Tensor[dtype]`: pointwise, reductions, movement, matmul, im2col, autograd |
| `micromojo/_gemm.mojo` | FP32 GEMM, `C = op(A) @ op(B)`, batched |
| `micromojo/nn.mojo` | `Linear`, `Conv2d`, `max_pool2d`, `log_softmax`, `cross_entropy` |
| `micromojo/optim.mojo` | `LARS` (`SGD`, `Muon`) and `LAMB` (`Adam`, `AdamW`), as in tinygrad |
| `micromojo/random.mojo` | Seeded host RNG for initialization and shuffling |

`Tensor` takes its element type as a parameter. Float-only ops such as `exp` and FP32-only ops such as `matmul` check the type at compile time. `Tensor.map[f]` runs any `def(S, S) -> S` elementwise on either device.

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

`pixi run -e bench bench-sgemm` compares the GPU SGEMM with cuBLAS.

micromojo was extracted from mojograd. The fuller tinygrad-parity implementation (ONNX, GGUF, LLM decode, sharding, TinyJit, checkpoints, the parity gate) is in this repository's history at `1a7ba4c`.

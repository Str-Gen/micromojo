# micromojo 0.1.0

This first release provides dense tensors, first-order reverse-mode autodiff,
neural network layers and optimizers for training and inference from the
same Mojo source. The Linux x86-64 Conda package installs
`lib/mojo/micromojo.mojoc` and requires Mojo 1.3.0 and MAX Core 26.8.0.
The release assets include the source commit in `SOURCE_COMMIT` and a
SHA-256 checksum for the package. The license is MIT.

## Public API for 0.1.x

Patch releases preserve the documented calls and semantics below. Import
these names from `micromojo` unless a different path is given.

- `__version__`, `Device`, `gpu_target_available`, `RNG` and `Tensor`.
  This covers CPU and GPU selection, `no_grad`, initialization, shape and
  value access, arithmetic, reductions, movement, matrix products, graph
  detachment and first-order gradients as described in the README.
- `Linear`, `Conv2d`, `Embedding`, `BatchNorm`, `LayerNorm`, `RMSNorm`,
  `max_pool2d`, `softmax`, `log_softmax` and `cross_entropy`. The classifier's
  pointwise `Dual` and `fused` interface is included.
- `SGD`, `Adam`, `AdamW`, `OneCycle`, `clip_grad_norm` and `update_ema`.
- `micromojo.nn.scaled_dot_product_attention` with the documented head,
  causal and window arguments.

Other interfaces are experimental, including `micromojo.nn.KVCache`,
custom reverse rules, additional optimizers, graph capture, buffer reuse,
layout controls and multi-GPU examples. Internal modules, unsafe pointers,
kernel choices and example models have no compatibility guarantee.
New layers may be added without changing existing calls. Recompile consumers
when changing the toolchain.

## Precision and limits

FP32 is the default. For `matmul`, `Linear` and `Conv2d`, opt-in BF16
rounds both operands of forward and backward products. Accumulation,
outputs, gradients, weights and optimizer state stay FP32. Native BF16
instructions depend on the target. Int32 labels and indices are untracked.
There is no general FP16 or quantized inference path.

Tensors are contiguous and limited to six dimensions. Finish backward
before changing saved values. Parallel reductions and repeated scatter
destinations can change rounding. The fixed-capacity KV cache has no
paging or eviction. Small synthetic training probes do not establish
pretrained model accuracy or performance.

## Verification on 2 January 2027

The release tag identifies the tested source revision. The full suite
runs `tests/run.mojo`, including all 60 architecture probes per device.
The CPU-only build explicitly disables accelerator support.

| Machine | CPU | GPU and driver | Checks |
| --- | --- | --- | --- |
| Linux workstation | Ryzen 9 5950X | GeForce RTX 5090, NVIDIA 620.85.02 | Passed CPU-only and combined CPU/GPU suites, compiled consumers, Conda test and installed README classifier on both devices |
| nuccore, Linux | Core Ultra 7 255H | not tested | Passed CPU-only suite |
| MacBook Pro | M2 Pro, not tested | M2 Pro, not tested | not tested (offline) |

Run `pixi run --locked test-cpu`, `pixi run --locked test` and
`pixi run --locked test-package` from the checkout. For the installed
classifier, follow the README. Both losses must be finite and decrease.
The two losses and twelve logits must agree across devices within
absolute or relative tolerance 1e-5 to allow FP32 reduction rounding.
Two-GPU tests and other platforms are outside this release check.

# Performance baselines

## Offline classifier and GGUF transformer on CPU

The classifier uses the named `offline_classifier` fixture. It trains a
convolution, BatchNorm and a linear head on three offline 4×4 images for
two SGD steps, then runs evaluation. Each sample checks the logits,
losses, parameter gradients, final weights and BatchNorm state against
tinygrad 0.14.0.

The inference worker loads the same generated two-layer Llama archive
in both implementations. It tokenizes a fixed ASCII prompt, runs prefill
and performs two cached decode steps. Each sample checks the exact
token IDs and all 795 FP32 logits, using the GGUF oracle tolerances of
`2e-4` relative and `2e-5` absolute. The archive includes FP16 and Q8_0
weights.

Each sample is a fresh process. Wall time includes process startup,
loading or training, and result readback and serialization. Fixture
generation, comparison and Mojo ahead-of-time compilation run outside
the timed interval.
Tinygrad's cold runs use a new compiler cache database per sample.
Warm runs reuse the first cold database and still start a fresh Python
process. Linux `wait4` reports the process high-water RSS, including
any higher peak from a waited-for compiler child. It measures host
memory. The benchmarks are small offline workloads, so process start
and compilation can dominate.

Five samples per row on an AMD Ryzen 9 5950X with Linux x86-64,
Mojo 1.2.0 (2016d0cd), MAX Core 26.7.0, CPython 3.13.15 and
Clang 23.1.3. Parentheses show the observed range.

| Workload | Process | Median wall time in ms | Median peak RSS in KiB |
| --- | --- | ---: | ---: |
| Classifier | Mojograd AOT executable | 12.06 (11.24–14.12) | 24,136 (21,052–24,416) |
| Classifier | tinygrad cold cache | 3,716.86 (3,649.86–3,902.40) | 109,924 (109,524–110,316) |
| Classifier | tinygrad warm cache | 2,971.13 (2,778.74–3,182.20) | 63,464 (63,100–63,996) |
| Llama | Mojograd AOT executable | 13.13 (12.91–14.48) | 23,408 (21,016–23,564) |
| Llama | tinygrad cold cache | 3,126.87 (2,873.19–3,461.69) | 110,084 (109,792–110,820) |
| Llama | tinygrad warm cache | 2,729.82 (2,641.81–3,261.02) | 88,196 (87,060–88,420) |

The separate Mojo builds took 6.07 s and 593,964 KiB peak RSS for the
named fixture runner, and 7.60 s and 820,716 KiB for the Llama worker.
GPU workload performance and steady-state per-step latency remain
unmeasured.

To reproduce from the repository root, provide Clang and obtain the
pinned source tree using the inventory instructions. The source tree
supplies the LLM kernels missing from the tinygrad wheel.
[Pinned source setup](../docs/tinygrad-inventory.md#reproduce)

```sh
pinned=/path/to/tinygrad-6f87158d77f66a36d5f8bbe915170b24e2acabe8
work=$(mktemp -d)
cp pixi.toml pixi.lock "$work/"
PIXI_CACHE_DIR="$work/pixi-cache" pixi install --locked --manifest-path "$work/pixi.toml"
UV_CACHE_DIR="$work/uv-cache" uv venv --python 3.13 "$work/oracle"
UV_CACHE_DIR="$work/uv-cache" uv pip install --python "$work/oracle/bin/python" tinygrad==0.14.0
"$work/oracle/bin/python" -B scripts/inventory_tinygrad.py "$pinned" --check
PYTHONPATH="$pinned" "$work/oracle/bin/python" -B benchmarks/compare_workloads.py \
  --manifest "$work/pixi.toml" --repetitions 5 > "$work/workloads.json"
```

## FP32 GEMM against cuBLAS

`benchmarks/sgemm.mojo` times `gpu_gemm` against cuBLAS FP32 (TF32 off) on random inputs, after checking that the two agree. It runs in the opt-in `bench` environment, which adds `libcublas` as a reference only, plus `ptxas` and `cuobjdump` for register counts and SASS. mojograd itself never links cuBLAS.

```sh
pixi run -e bench bench-sgemm [iterations] [case-filter]
```

An RTX 5090 is power-capped during FP32 GEMM (about 560 W, SW power cap), so wall-clock TFLOPS drift by several percent as the card heats up. The table instead gives kernel times from Nsight Compute, whose clock control makes them repeatable to about 0.1%. Our time includes the tail-reduction pass where one runs. Collecting counters needs root:

```sh
sudo env LD_LIBRARY_PATH=$PWD/.pixi/envs/bench/lib ncu --metrics gpu__time_duration.sum build/sgemm 3 square-4096
```

| Case | M | N | K | Ops | mojograd | cuBLAS | Speed vs cuBLAS |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| square-2048 | 2048 | 2048 | 2048 | A·B | 0.361 ms | 0.308 ms | 0.85 |
| square-4096 | 4096 | 4096 | 4096 | A·B | 2.071 ms | 2.026 ms | 0.98 |
| square-8192 | 8192 | 8192 | 8192 | A·B | 15.85 ms | 14.57 ms | 0.92 |
| MLP forward | 2048 | 4096 | 4096 | A·Bᵀ | 1.204 ms | 1.170 ms | 0.97 |
| MLP forward, input layer | 2048 | 4096 | 784 | A·Bᵀ | 0.287 ms | 0.320 ms | 1.12 |
| MLP backward, data | 2048 | 4096 | 4096 | A·B | 1.156 ms | 1.061 ms | 0.92 |
| MLP backward, weights | 4096 | 4096 | 2048 | Aᵀ·B | 1.034 ms | 1.093 ms | 1.06 |
| MLP backward, input weights | 4096 | 784 | 2048 | Aᵀ·B | 0.283 ms | 0.244 ms | 0.86 |
| Three exact waves | 3840 | 4352 | 4096 | A·B | 2.047 ms | 1.847 ms | 0.90 |
| Odd sizes | 3001 | 2999 | 1531 | A·B | 0.582 ms | 0.482 ms | 0.83 |

Before this kernel, the same shapes ran at 0.51–0.82× the speed of cuBLAS. End to end, `pixi run bench-step -- gpu 2048 4096 40 mlp` went from about 309,000 to 439,000 samples/s (37 to 53 TFLOPS sustained), and the MNIST CNN at batch 1024 went from about 200,000 to 221,000 samples/s.

## FP32 matmul baseline

The worker compares mojograd's eager rank-two matmul with the MAX 26.7 `linalg.matmul` GPU dispatcher. Each path reuses its input buffers, allocates the output per call, and waits for the GPU stream after each product. The mean wall-clock latency includes dispatch, synchronization and output allocation. A warmup validates the full output outside the timed interval. MAX uses its default precision policy, which allows TF32. The fixture uses ones, which are exactly representable in both formats. [Pinned MAX dispatcher](https://github.com/modular/modular/blob/527d069/max/kernels/src/linalg/matmul/__init__.mojo)

Build and run on an RTX 5090 from the repository root.

```sh
pixi run --locked mojo build -I . --target-accelerator sm_120 benchmarks/matmul.mojo -o /tmp/mojograd-matmul
for backend in gpu max-gpu; do
  for shape in odd square; do
    /tmp/mojograd-matmul "$backend" "$shape" 100
    nsys profile --trace=cuda --sample=none --cuda-memory-usage=true \
      -o "/tmp/mojograd-matmul-$backend-$shape" \
      /tmp/mojograd-matmul "$backend" "$shape" 100
  done
done
```

Read the peak allocated device memory from the Nsight Systems CUDA GPU Memory Usage timeline for each process. Use the unprofiled runs for latency. The benchmark covers rank-two forward calls. The differential fixtures cover batching, broadcasting and gradients.

For a host baseline, omit `--target-accelerator sm_120` and run the worker with `cpu`. The recorded host peak RSS is the Linux child process high-water mark from `wait4`. It includes runtime initialization and warmup.

| Host shape (M, K, N) | Iterations | Mean latency | Peak RSS |
| --- | ---: | ---: | ---: |
| (257, 193, 129) | 50 | 5.432 ms | 23,180 KiB |
| (512, 512, 512) | 10 | 236.331 ms | 22,172 KiB |

These are single-process runs on an AMD Ryzen 9 5950X using Mojo 1.2.0 and MAX 26.7. The `sm_120` executable builds both GPU paths. Both attempts stopped at NVML initialization with code 9. GPU latency and peak memory remain open.

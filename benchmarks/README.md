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

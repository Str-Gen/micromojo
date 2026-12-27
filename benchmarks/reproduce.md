# Reproduce the micromojo measurements

Run from the checkout root. [Results and limitations](steps.md) are separate
from the [engineering targets](../docs/astra.md). The tests need only the
locked Pixi environment. Python and the other frameworks are for comparisons.

The checked-in archive marks the three failed compiled Metal CNN training
trials with an `invalid-` prefix. The scorer excludes this prefix. On a
fresh run verify each engine before scoring, especially the CNN bias
gradient and moments on Metal. See [the recorded discrepancy](steps.md#scope-of-the-results).

## GPULab storage

The [H200 runs](h200.md) used the PyTorch image
`pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime` and one locked default Pixi
environment for both revisions. The container layer had a 10 GB limit on
new data. Installing PyTorch, the CUDA wheels and profiling tools into a
fresh container exceeded it. Use the image's Python for the references.
Build the older revision from a source archive using `-I` and the same
compiler as the current one. This also keeps their toolchains identical.

Use mounted project storage for datasets and large tool caches. Check
`df -h` and the mount options inside the job before building. On this
worker, `/dev/shm` was a separate, non-executable tmpfs. It held package
downloads, traces and short-lived numerical snapshots. Binaries and
compiler caches that load shared objects need an executable filesystem.
Point `--scratch` at a mounted scratch directory or at `/dev/shm` if
the allocation has enough spare RAM. The [JEPA runner](jepa.md#reproducing-the-image-runs)
retains at most four snapshot directories at once, down from 14 with
two builds and all six PyTorch variants. The [Mojo comparison](compare_jepa.py)
retains at most three, regardless of the number of builds. Both release
the entire grid before starting the next one. Comparison uses file
mappings with temporary arrays for up to 1,048,576 values at a time.

On the [Blackwell worker](blackwell.md) we used
`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. The two GPUs shared
one environment. With no project mount, the short-lived checks and
small RGB fixtures fit in the job's 28 GiB shared-memory filesystem.
Allow for those pages in the job's RAM budget. Keep the executable
caches in a single working directory. For example, on that worker
we used the following layout before building and running the sweeps.

```bash
mkdir -p /dev/shm/rattler
export RATTLER_CACHE_DIR=/dev/shm/rattler
export TORCHINDUCTOR_CACHE_DIR="$PWD/../ti"
export TRITON_CACHE_DIR="$PWD/../triton"
pixi install --locked
du -sh "$PWD" "$RATTLER_CACHE_DIR"
df -h "$PWD" /dev/shm
```

Pass `--scratch /dev/shm` to the image, precision and streaming
runners on this setup. Check both the working tree and the caches
between sweeps. Free space reported for the host volume alone cannot
tell you how close the container is to its writable-layer limit.

## Build and verify

```sh
pixi run --locked test
mkdir -p build/check/mm
pixi run --locked mojo build -O3 -I . benchmarks/steps.mojo -o build/steps
bash benchmarks/baseline.sh
device=cpu                    # or gpu
build/steps "$device" 2 all build/check/mm
```

The baseline script extracts the package at `f7270bc` into a temporary
directory. It keeps that revision's locked Mojo 1.2.0 and MAX 26.7
environment under `build/f7270bc` because `steps-before` links to its
libraries. Include that second environment in the storage budget if
you run this historical comparison. The script expands the fused
residual loss, bias, GELU, convolution layout and SwiGLU into equivalent
operations and uses the original dense
causal mask and split heads. It compiles the same timing harness and
leaves the checkout intact. Use a fresh output directory per device.

For independent checks use a separate Python environment with NumPy and
PyTorch 2.8.0 built for the target. For tinygrad set `TINYGRAD` to the
checkout at `62d89639d7b96a00c601f3c033ec268d4d589b2c`. The NVIDIA run
also uses CUDA tools from `pixi install --locked -e bench`.

```sh
export TINYGRAD=../tinygrad
export PYTORCH_ENABLE_MPS_FALLBACK=0 ALLOW_TF32=0
python benchmarks/reference.py torch "$device" --verify build/check/torch
PYTHONPATH="$TINYGRAD" python benchmarks/reference.py tinygrad "$device" --verify build/check/tinygrad
python benchmarks/verify.py build/check/mm build/check/torch
python benchmarks/verify.py build/check/mm build/check/tinygrad
```

For tinygrad on NVIDIA prepend `$PWD/.pixi/envs/bench/bin` to `PATH` and
set `LD_LIBRARY_PATH=$PWD/.pixi/envs/bench/lib` for that invocation.
Both Python options above run eager for verification. One file per inference
batch contains all predictions. Each training file contains predictions,
loss and every parameter's gradient, first moment, second moment and new
value in little-endian FP32. Files cover the first two updates. The checker
requires finite values of matching lengths. Its FP32 test is
`abs(error) <= 2e-5 + 2e-4 * abs(reference)` for every value.

NVIDIA additionally runs mixed linear products and MAX device graphs.

```sh
pixi run --locked mojo build -O3 -I . benchmarks/replay.mojo -o build/replay
for f in steps replay; do
  pixi run --locked mojo build -O3 -I . -D BF16=1 "benchmarks/$f.mojo" -o "build/$f-bf16"
done
mkdir -p build/check/{bf16,replay-bf16}
build/steps-bf16 gpu 2 all build/check/bf16
build/replay-bf16 2 all build/check/replay-bf16
python benchmarks/verify.py build/check/replay-bf16 build/check/bf16 --exact
python benchmarks/reference.py torch gpu --bf16 --verify build/check/torch-bf16
python benchmarks/rounding.py --audit build/check/bf16 build/check/torch-bf16
python benchmarks/reference.py compile-graph gpu --verify build/check/compiled
python benchmarks/verify.py build/check/compiled build/check/torch
python benchmarks/reference.py compile-graph gpu --bf16 --verify build/check/compiled-bf16
python benchmarks/rounding.py --audit build/check/compiled-bf16 build/check/torch-bf16
```

Repeat the exact replay check with the FP32 binaries. The PyTorch graph
checks restore the initial parameters and zero the moments and update
count in place after warmup. They save the results of two actual replays.
Use `verify.py` on mixed outputs to locate differences under the FP32
thresholds. `rounding.py` reconstructs both residual updates with integer
ties-to-even rounding and FP64 dot products, including a separate seed
for each saved forward. It also recomputes AdamW in FP64 with the run's
observed gradient, rounds through an FP32 master weight, and counts the
BF16 inputs that would differ at the next product. Its `--mlp` option checks flagged second-step
logits against that run's own first-step weights. Use `--audit` for a full
directory comparison. It requires the FP32 tolerances everywhere except
the second residual and MLP predictions, and runs both reconstruction
checks. A discrepancy in the loss, gradients, either moment or parameters
still fails the audit. The suite tests individual BF16 products against
a bit-level oracle.

The decoder in the [training ramp](../examples/ramp_models.mojo) passes
its residuals directly to the projections. For the same optimization in
`steps.mojo` and `replay.mojo`, add `-D FUSE_RESIDUAL=1` to both builds.
The benchmark defaults to a separate add to allow the historical
comparisons against revisions that only support column biases.

## What counts as one step

[Mojo](steps.mojo) and [Python](reference.py) draw the same SplitMix64
inputs in [−1, 1) and weights and biases in [−0.02, 0.02), starting at 42.
Class IDs are `(3*i + 1) % classes`. Inputs are frozen. Data, parameters and
optimizer state stay on device. Trainable tensors use FP32. Mixed mode
rounds both operands of linear products in forward, input gradients and
weight gradients to BF16, with FP32 accumulation and output. The convolution
in this comparison stays FP32. TF32 and PyTorch's reduced-precision BF16
accumulation are disabled.

| Case | Batch | Forward and loss |
|---|---:|---|
| block | 1,024 | 1,024-wide square projection, residual add, ReLU, mean squared error against input |
| mlp | 1,024 | 256 → 512 → 256 with biases, tanh GELU and integer cross-entropy |
| ragged | 127 | Same MLP with widths 255 → 513 → 257 |
| cnn | 16 | 3×16×16, 16 padded 3×3 filters, ReLU, 2×2 max pool, spatial mean, biased ten-way classifier, cross-entropy |
| decoder | 4 | 64 tokens × 128, RMSNorm, causal 4×32 attention, residual, RMSNorm, SwiGLU at width 256, residual, mean squared error against input |

For block training, `residual_error` composes the add, ReLU and squared
error on the projection and input. The public `fused[..., mean=True]`
reduces the loss and differentiates it in one reverse pass. Verification
also materializes the ReLU output from the saved projection and input.
Inference returns that output directly.

Training includes resetting or overwriting gradients, prediction, loss,
backward and AdamW with learning rate 1e-4, betas 0.9 and 0.999, epsilon
1e-8 and decoupled weight decay 0.01. Every timed call updates weights
and moments. [Replay](replay.mojo) writes previously empty gradient slots
at fixed addresses and runs AdamW outside capture so host beta products
advance. PyTorch CUDA graphs capture the optimizer too. Inference times
a forward with untracked inputs and weights at batch one and the listed
batch. Decoder inference is prefill. The final loss is an extra forward,
outside timing. No data loading or host reads occur inside the windows.

The PyTorch `compile` mode calls `torch.compile` on the step.
`compile-graph` compiles the model and loss with `fullgraph=True`,
compiles the optimizer separately and captures the full CUDA step.
The optimizer wrapper can have graph breaks during compilation. In both
compiled modes a custom operator supplies the missing PyTorch 2.8
fake-tensor shape rule for BF16 `mm(out_dtype=torch.float32)`. The real
operation still calls PyTorch's CUDA matrix product.

## Time and score

```sh
# Run the matching profile on each host. Each writes to its own subdirectory.
python benchmarks/run_steps.py ryzen build/raw --trials 3
python benchmarks/run_steps.py intel build/raw --trials 3
python benchmarks/run_steps.py m2cpu build/raw --trials 3
# A CPU worker with three allocated physical cores
OMP_NUM_THREADS=3 taskset -c 35-37 python benchmarks/run_steps.py cpu build/raw --trials 3 --reps 4
python benchmarks/run_steps.py metal build/raw --trials 3
python benchmarks/run_steps.py rtx build/raw --trials 3
python benchmarks/run_steps.py rtx build/raw --trials 3 --bf16

# Merge the five subdirectories under build/raw on one machine.
python3 benchmarks/score.py build/steps.csv.gz --collect build/raw --summary build/summary.csv
python3 benchmarks/score.py --detail     # score the published raw windows
```

For an existing CUDA environment use `cuda` in place of `rtx`. This profile
uses the toolkit on `PATH`, the runtime on `LD_LIBRARY_PATH`, `DEV` for
tinygrad (default `CUDA`) and `OMP_NUM_THREADS` for PyTorch (default 8).
Point `--bin` at a directory containing `steps`, `replay` and `steps-before`.
Pass `--replay-before path/to/old/replay` to score replay against a captured
baseline. Without that option the historical score uses `steps-before` for
both modes. With `--bf16`, use `steps-bf16` and `replay-bf16` and supply a
mixed-precision replay baseline. Set `--reps` to change the number of calls
per window for **every** engine in the run.

For a restricted CPU allocation, `cpu` takes the PyTorch thread count from
`OMP_NUM_THREADS` (default 1). It also measures eager PyTorch with a single
thread. Both counts use default and fused AdamW. Inductor runs at the
requested count, and tinygrad uses both optimizer settings. The tuned Mojo
pair uses affinity and a 2,000 µs busy wait. The default pair leaves both
settings unset. Pin the parent process to the assigned logical CPUs.

The [runner](run_steps.py) fixes the tested thread counts, optimizer
variants and affinity settings. It reverses then rotates program order.
By default each program runs four warm calls plus seven synchronized windows of two
calls, 18 updates total per training case. `warm_ms` includes all four calls
and graph setup or lazy compilation. It excludes process start, ahead-of-time
build, parameter creation and I/O. Framework caches can persist between runs.

Each trial retains the seven window means in milliseconds. Use the pooled
median, nearest-rank p95 and median absolute deviation divided by median.
These describe window averages. A 21-window p95 is only a rough tail
estimate. Throughput is batch size divided by median seconds. For each
case, take the fastest matching reference median across all modes, thread
counts and optimizers. Compare p95 to that same engine. The device score
is the geometric mean of per-case speedups. Keep eager, replay and default
runtime settings separate. Default CPU runs use the default baseline.
Use `build/steps gpu 2 cnn` to isolate a single case without verification.

## Isolate kernels

```sh
pixi run --locked bench-attention -- gpu
pixi run --locked bench-latent -- gpu
pixi run --locked bench-latent -- gpu compressed
pixi run --locked bench-latent -- gpu scan
pixi run --locked bench-fusion -- gpu fused 33554432
pixi run --locked bench-fusion -- gpu sgd 33554432
pixi run --locked bench-fusion -- gpu nesterov 33554432
pixi run --locked bench-fusion -- gpu adam 33554432
pixi run --locked bench-fusion -- gpu losses
pixi run --locked bench-fusion -- gpu dropout
pixi run --locked bench-fusion -- gpu clip
pixi run --locked bench-matrices -- cpu
pixi run --locked bench-matrices -- gpu fma
python benchmarks/matrices.py torch cpu
pixi run --locked -e bench bench-products -- 4
pixi run --locked -e bench bench-products -- 48 128
pixi run --locked -e bench bench-products -- 48 256
pixi run --locked -e bench bench-products -- trace 4096
pixi run --locked bash benchmarks/build-live.sh
build/live gpu
python3 benchmarks/peak.py build/attention gpu online 2048 once
```

Use `cpu` or `gpu` except for the NVIDIA-only products benchmark. Products
rotate modes, including conversion, packing, prepacked operands and
cuBLAS GemmEx. Every layout checks the full output using exact dyadic inputs.
For widths 128 and 256 on this RTX, `bf16` converts in registers. The
separate `packed` mode always measures the multistage kernel with both
input conversions and layout preparation outside the timing window.
The `fma` mode measures FP32 arithmetic throughput. For each of 262,144
indices it runs 8 or 12 independent chains of 1,024 fused multiply-adds
on runtime inputs. Every element must match the exact dyadic result.
Take the faster median as an empirical comparison point. A matrix
accelerator may exceed this rate, especially on the M2 CPU.

The `losses` mode alternates the eager and fused equations on a trainable
prediction and frozen target. It checks the scalar result and every input
gradient before measuring seven windows of zeroing, loss and backward.
It prints microseconds per evaluation, averaging four calls below 10,000
elements and one otherwise. Rows labeled `nll-<rows>` report vocabulary
size in the second column. The eager expression materializes one-hot labels
and log probabilities. The fused expression takes integer labels directly.

The `sgd`, `nesterov` and `adam` modes time one optimizer step per window
after a warm step. All use the same resident gradient, with 0.9 momentum
for Nesterov and the default AdamW settings for `adam`.

The `dropout` mode compares an explicit FP32 mask with the public operation
using identical SplitMix64 draws. The CPU keeps the small mask at 8,193
elements. All other measured cases regenerate it on the backward pass.
The check compares all outputs and gradients, then times six forward
and backward pairs per window at 8,193 elements and two at 1,048,576
and 4,194,304 elements. Seeds vary within a window.

The `clip` mode compares global gradient clipping with eager arithmetic
using a nonzero common scale. It allocates independent parameters for each
method, takes one warmup, then alternates seven synchronized calls.
Every call clips to 87.5% of the previous norm. It checks each returned
norm and every final gradient against a scalar reference. Output fields
are tensor count, base length, method, window and microseconds. The
lengths are `base + i % 3` for zero-based tensor index `i`.

The `scan` mode compares the fused recurrence with the associative tree
on 2,048 independent states. It verifies all outputs and both gradients
with a nonuniform seed, then alternates seven windows at each length.
`build-live.sh` builds an instrumented temporary copy. Its [observer](live.mojo)
holds weak references to FP32 and Int32 buffers, including FP32 scratch
used to pack BF16 operands. It sums the requested lengths of all still-owned
buffers after each allocation and checks for surviving owners between
workloads. The cache is off. Counts include inputs, outputs, parameters,
gradients, intermediates and optimizer state. Training runs two steps.
Use `bash benchmarks/build-live.sh -D BF16=1` inside the Pixi environment
to measure mixed products. Use the ordinary binaries for timing.

As a separate check, `peak.py` counts live MAX buffer allocations with both
caches disabled for attention `once`. It fails on missing or unmatched
allocator logs. Neither method measures runtime reservations, internal
library workspaces, host memory, registers or shared memory.
Use that diagnostic on CPU or CUDA. In MAX 26.7 on this Mac, enabling
allocator logging for Metal failed during teardown even for an isolated
four-byte buffer. Keep logging off for ordinary runs.

### CUDA graph timings in the GPULab image

The PyTorch 2.8 CUDA 12.6 image already has CUPTI. For a kernel trace
without installing Nsight Systems, compile the optional
[activity collector](cupti.c) on that worker. It uses CUDA 12.6's
`CUpti_ActivityKernel9` layout and reports dropped records as an error.
The [CUDA profiler entry point](https://forums.developer.nvidia.com/t/cupti-profiler-api-on-large-program/167859)
applies only to the benchmark command below. Use a fresh output path.

```sh
nv=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia
cc -O2 -shared -fPIC -I "$nv/cuda_runtime/include" -I "$nv/cuda_cupti/include" \
    -I "$nv/../triton/backends/nvidia/include" benchmarks/cupti.c \
    -L "$nv/cuda_cupti/lib" -Wl,-rpath,"$nv/cuda_cupti/lib" -l:libcupti.so.12 -o build/cupti.so
MICROMOJO_KERNEL_TRACE=build/encoder.tsv CUDA_INJECTION64_PATH="$PWD/build/cupti.so" \
    build/jepa-steps replay 2 14 4 selected --width 768
python -S benchmarks/graph_trace.py build/encoder.tsv --replays 18
python -S benchmarks/graph_trace.py build/encoder.tsv --replays 18 --nodes
```

The [report](graph_trace.py) requires a stable sequence of kernels on a
single stream per graph. For this command, the graphs in launch order
are encoder, prediction and training. Each runs four warmups and seven
windows of two replays. The span covers the first kernel start through
the last kernel end. The other duration columns sum kernel times per
replay, then take medians. GEMM includes kernels with the `_gemm` and
`_mma` module prefixes. Tiled attention excludes the fallback row
kernels, which share a generic device-launch name. The optimizer and
teacher updates are outside these graphs. Use separate, unprofiled
windows for complete step times.

### Launch traces and hardware counters

For a launch trace use `nsys profile --trace=cuda -o build/chain build/fusion gpu fused 33554432 once`.
To count DRAM bytes in backward, repeat with `eager`. Skip two fills and
12 forward launches in eager, or two fills and one forward in fused. Check
the launch sequence before applying those offsets on another toolchain.

```sh
ncu --csv --page raw --print-units base --cache-control none --clock-control none \
  --launch-skip 3 --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum \
  build/fusion gpu fused 33554432 once
ncu --kernel-name-base demangled -k 'regex:micromojo__mma__mma' \
  --launch-skip 3 --launch-count 3 --clock-control none \
  --metrics sm__inst_executed_pipe_tensor.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__cycles_elapsed.avg.per_second,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
  build/products trace 4096
ncu --clock-control none --cache-control none \
  --metrics smsp__sass_thread_inst_executed_op_ffma_pred_on.sum \
  build/matrices gpu fma
```

Run the products profiler in the `bench` environment so cuBLAS can load.
The filter selects matrix kernels and the skip removes the warmup layer.
The subsequent launches compute the output, dX and dW. Repeat with
`1024` and `2048`. For `128` and `256` change the kernel filter to
`regex:micromojo__mma__direct` on this device. These five widths form
[the size sweep](results/linear.csv). Use
`nsys profile --trace=cuda -o build/linear build/products trace 4096`
to include the packing passes and bias gradient reductions. A native
BF16 linear layer adds its bias inside the forward product. Timing tables
count only useful work, `2 M N K`. To cross-check the number of dense
`m16n8k16` instructions, divide the padded product `M′ N′ K′` by 2,048.
For example, the 96×96 schedule rounds 2,048 rows and columns to 2,112
and 4,096 to 4,128. Both inner dimensions already fit whole stages.

Some drivers restrict counters. Run the profiler with authorized counter
access and the same environment as the benchmark. For allocation diagnostics
set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0` before Compute Sanitizer.
On CUDA, `bash benchmarks/sanitize.sh` builds eleven individual tests and
checks invalid accesses and leaks. It checks shared-memory hazards and
synchronization in GEMM, BF16, attention, row reductions, optimizer,
grouped experts and layer tests. To test
just two modules, run
`bash benchmarks/sanitize.sh fusion capture`. Both tests drop a populated
cache without explicitly draining it. This exercises destruction order.
The buffers must be released while their context can still enqueue frees.

On the H200 worker, Compute Sanitizer 2025.3.1 reported a 34 MiB allocation
at shutdown with the default MAX 26.8 memory manager. An isolated program
using only MAX reproduced four allocations of exactly that size. Save this
as `build/max-alloc.mojo` to distinguish the runtime behavior from tensor
ownership in the package.

```mojo
from max.gpu.host import DeviceContext

def main() raises:
    var d = DeviceContext()
    for i in [1, 3, 5, 12, 32, 63]:
        var x = d.enqueue_create_buffer[DType.float32](i << 18)
        x.enqueue_fill(Float32(i))
        d.synchronize()
        print(len(x))
    d.synchronize()
```

```bash
pixi run --locked mojo build -O3 build/max-alloc.mojo -o build/max-alloc
compute-sanitizer --tool memcheck --leak-check full build/max-alloc
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 \
    compute-sanitizer --tool memcheck --leak-check full build/max-alloc
```

Bypassing the manager produced zero reported leaks in both the standalone
program and the focused attention checks. This isolates an allocator effect
in the diagnostic. It does not establish zero retention under the default
manager. The throughput measurements used the default manager.

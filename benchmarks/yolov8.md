# YOLOv8n inference latency

Measured on a Ryzen 9 5950X and a GeForce RTX 5090 with tinygrad
`62d89639d`, Mojo 1.2.0 and MAX 26.7.0. Batch size is one. Both detectors
use FP32 and return predictions to the host before the clock stops.

## Optimized GPU comparison

With the three changes below, micromojo took **3.405 ms versus 4.112 ms**
for TinyJit at 640×640 and **3.039 ms versus 3.589 ms** at 448×640.
These are medians of three fresh process medians, each with five warmups
and 100 measured calls. Micromojo had lower latency in all six pairs.
The results describe these inputs and this machine.

[Per-run measurements](yolov8_optimized.csv) include the incremental builds
(`base`, `conv`, `fused`, `host`, in order) and the separate final comparison
(`full` for micromojo, `jit` for TinyJit).

## Optimization measurements

The first two changes apply to general tensor and neural network operations.
Only the final change concerns the detector. Each row includes the changes
above it. Times are the mean of two process medians, with the run order
reversed for the second pass. Each process discarded five warmups and
measured 60 GPU calls or 10 CPU calls with the default buffer policy.

| Implementation | GPU 640×640 (ms) | GPU 448×640 (ms) | CPU 640×640 (ms) |
|---|---:|---:|---:|
| Original | 4.211 | 3.870 | 238.66 |
| Direct 1×1 convolution | 3.997 | 3.752 | 213.96 |
| Fused SiLU | 3.606 | 3.307 | 204.47 |
| Combined detection heads | 3.442 | 3.102 | 206.14 |

The combined changes reduced latency by 18.3% and 19.8% on GPU and
13.6% on the square CPU input. Combining the heads helped GPU latency.
On CPU the last step was 0.8% slower on average, with opposite results
in the two runs. That difference does not justify a separate CPU path.

Separate Nsight Systems CUDA traces at 640×640 averaged 20 forward passes
per build, including the split timing runs. Use unprofiled runs above for
latency. Tracing itself increases dispatch time.

- **Convolution.** A single NCHW image with a 1×1 kernel, unit stride and
  zero padding can use the existing matrix product directly. The 24 eligible
  layers skipped both patch extraction and the output transpose. Total
  convolution patch extraction went from 851 to 720 µs per image, output
  transposes from 212 to 123 µs, and GEMM including split reductions from
  1,531 to 1,517 µs. No GEMM kernel changed.
- **Fusion.** Untracked SiLU uses the existing stable softplus formula
  in one unary pass. All 57 calls went from five launches to one, removing
  228 launches per image. Autograd retains the composed operations.
- **Host transfers.** Concatenating the three scales before decoding reduced
  blocking device-to-host copies from nine to three. Each variant moved
  268,800 bytes. Copy engine time fell only from 10.4 to 9.5 µs. The change
  also avoids intermediate waits and 26 net kernel launches, so the latency
  difference cannot be attributed to transfer bandwidth alone.

Total GPU kernel launches per image fell from 1,030 to 728. All timed
detector calls matched the original tinygrad labels and counts, with errors
below 0.01 input pixels and 0.0001 confidence on these two images.

## Original implementation before optimization

### Repeated GPU comparison

Across three fresh processes per implementation, each with 100 timed
calls after warmup, the median of process medians was **4.184 ms for
micromojo versus 4.130 ms for TinyJit** at 640×640 (+1.3%). At 448×640
it was **3.846 versus 3.568 ms** (+7.8%). TinyJit was faster in each pair.
The first detector call in these runs took 5.8–6.2 ms in micromojo and
549–614 ms in tinygrad before JIT capture. These are model calls after
loading, not command-line startup times.

All full calls agreed on labels and counts for the car and three birds.
The largest differences in logged coordinates and confidence against the
original tinygrad CUDA result were below 0.0001 pixels and 0.000002.
This checks two images only. [Per-run statistics](yolov8.csv).

### Initial sweep, warm median latency in milliseconds

| Device | Input H×W | micromojo | micromojo 64 MiB | tinygrad original | TinyJit |
|---|---|---:|---:|---:|---:|
| RTX 5090 | 640×640 | 4.23 | 4.23 | 482.75 | 4.10 |
| RTX 5090 | 448×640 | 3.81 | 3.68 | 437.99 | 3.57 |
| Ryzen 5950X | 640×640 | 230.51 | 226.09 | 1303.37 | 912.13 |
| Ryzen 5950X | 448×640 | 191.35 | 184.99 | 962.40 | 616.93 |

The original Python call spends much more time outside replay. Use TinyJit
as the baseline for repeated fixed-shape inference. The CPU advantage is
specific to the default configurations. During the rectangular CPU run,
process CPU usage was around one core for tinygrad and over 13 cores for
micromojo. We did not match worker counts.

On the GPU the default micromojo feature extractor took 2.88 and 2.61 ms
respectively. The heads, decoding and suppression took 1.33 and 1.21 ms.
About two thirds of latency is in the backbone and feature pyramid. The profiles above break down that cost.

## Method

The reference saves its preprocessed tensor as a NumPy file so micromojo
receives exactly the same input. Both models start with device-resident
weights and input. Timings include model dispatch, backbone, feature fusion,
detection heads, box decoding, suppression and host readback. They exclude
process startup, loading, preprocessing, drawing and file I/O. Both clocks
use device barriers. Each call finishes before the next starts.

The original column repeats the expression `model(x).numpy()` from
tinygrad's Python example. TinyJit wraps the same model for fixed-shape
replay. The first call can include compilation and the second JIT call
captures the graph. micromojo runs compiled Mojo with eager tensor ops.
It folds BatchNorm into weights during every pass and filters candidate
boxes on the host. Tinygrad returns a padded 300-row array. The checker
compares its nonzero detections against micromojo's compact list.

For each shape and device we discard five calls per path, then take the
median of 15. A second micromojo pass times feature extraction and the
heads separately with an extra barrier. Those medians need not sum to the
full latency. The 64 MiB variant enables micromojo's existing device buffer
cache. CPU threading follows each runtime's defaults. First calls in the
CSV are per path, with compiler caches left intact.

## Reproduce

From the repository root, install the optional YOLO packages as described
in the [README](../README.md#yolov8n-object-detection). Use a sibling
`../tinygrad` checkout with both test images. The first command below
uses the sibling example to fetch the nano weights and create its FP32
copy if missing. The GPU measurements require NVIDIA CUDA and Pixi's
Linux bench environment.

```sh
pixi install --locked -e bench
PYTHONPATH=../tinygrad:build/yolopy .pixi/envs/default/bin/python -c \
  'from examples.yolov8 import get_weights_location; get_weights_location("n")'
bash benchmarks/yolo_bench.sh
bash benchmarks/yolo_repeat.sh
```

The scripts measure the current implementation and write per-call logs and `summary.csv` in `build/ybench`.
The repeat script launches three fresh process pairs per shape on CUDA,
reversing the run order for the middle pair. Each process runs five warmups
and 100 measured iterations. In the CSV, suffixes 0 and 67108864 are the
micromojo cache budgets in bytes. Numbered suffixes identify repeat runs,
with `full` for default micromojo and `jit` for tinygrad replay.

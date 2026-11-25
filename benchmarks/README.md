# FP32 matmul baseline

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

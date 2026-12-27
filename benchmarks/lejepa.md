# LeJEPA with a new sketch on every update

[Raw windows](results/a100-lejepa.csv.gz) · [Update checks](results/a100-lejepa.checks.csv) · [Runner](run_lejepa.py) · [Workload](lejepa_steps.mojo)

This [teacher-free probe](../examples/lejepa.mojo) follows the
[LeJEPA example](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md).
Each of 32 synthetic 16×16 RGB images contributes two views. The second
flips the first horizontally and maps pixel values to `0.8 * x + 0.1`.
A shared 128-channel encoder reads 16 patches with 48 channels each.
The projector maps each pooled vector to 128 features. The loss is 0.95
times the mean squared deviation from the view average plus 0.05 times
SIGReg, integrated with 17 knots on the positive half of the interval.

Each step draws fresh Gaussian vectors, normalizes them, and overwrites
the direction matrix **before** replay. Capturing the draw itself would
repeat its seed. Replay computes both branches, their loss and gradients.
AdamW follows the replay. Gradients start empty at capture so each replay
overwrites the previous step's gradients. Inputs stay on device.

## A100 80 GB PCIe

GPULab cluster 101, driver 615.71.09, Xeon Gold 6240R, Mojo 1.3.0 and
MAX 26.8.0. These are **median / nearest-rank p95 µs** across three
alternating trials, each with four warmup updates and seven synchronized
windows of eight updates. Setup and capture are outside the timed windows.

| Directions | Host draw | Device draw | Full step before | Full step after | Training speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 224.79 / 252.02 | 13.72 / 14.10 | 506.08 / 507.37 | 451.42 / 451.66 | 1.12× |
| 256 | 871.26 / 876.41 | 14.74 / 15.14 | 995.80 / 1,007.56 | 490.37 / 490.81 | 2.03× |
| 1,024 | 3,671.55 / 3,721.57 | 17.27 / 17.62 | 3,819.24 / 3,862.27 | 632.75 / 633.62 | 6.04× |

The draw columns time the complete redraw in isolation. The step columns
already include it. CPU generation and work on the GPU can overlap across
updates, so the isolated times do not add to the step time.

Two updates per shape checked 5,219,346 values against the host control.
The largest differences were `2.54e-7` for directions, `9.54e-7` for the
two objective terms, `5.97e-8` for the weighted loss and `3.17e-7` for
gradients, Adam moments and updated weights, all rounded up. Both runs
also had to change their directions between steps. Independent scalar
[quadrature and derivative checks](../tests/test_lejepa.mojo) cover the
small probe.

Two separate runs isolate the contributions.

* Moving normalized directions to the [training stream](results/a100-lejepa-draw.csv.gz)
  took the 1,024-direction step from 3,860.50 to 661.72 µs.
  [Snapshot checks](results/a100-lejepa-draw.checks.csv)
* Computing a [single-axis reduction](results/a100-lejepa-mean.csv.gz)
  by constant strides saved another 26–29 µs across these sizes.
  [All snapshot differences were zero](results/a100-lejepa-mean.checks.csv).

## Reproduce

Use the [GPULab environment](reproduce.md#gpulab-storage) with NumPy
and adjust the CPU affinity to the reservation. The host control
(`f78f41c`) already has indexed parameter initialization. The device
draw comes from `6117289`. The two trees for the combined comparison
differ only in the example and the single-axis reduction in
`tensor.mojo`. Run the same harness against each.

```sh
mkdir -p build/host build/device
git archive f78f41c micromojo examples | tar xf - -C build/host
git archive 6117289 micromojo examples | tar xf - -C build/device
git show 570686b:micromojo/tensor.mojo > build/device/micromojo/tensor.mojo
for tree in host device; do
    pixi run --locked mojo build -O3 -I build/$tree -I build/$tree/examples \
        benchmarks/lejepa_steps.mojo -o build/lejepa-$tree
done
taskset -c 43,91 python benchmarks/run_lejepa.py build/call.csv.gz \
    --before build/lejepa-host --binary build/lejepa-device --scratch /dev/shm
```

For the first isolated comparison, omit the `git show` line. For the
second, export `6117289` into both directories and keep that line.

# BF16 projections for image prediction

[Raw windows](results/a100-jepa-precision.csv.gz) · [Snapshot differences](results/a100-jepa-precision.checks.csv) ·
[Runner](jepa_precision.py) · [Model](../examples/jepa.mojo)

The [FP32 comparison](jepa.md#a100-pcie) holds the precision fixed.
Here the same model changes precision. Both runs use the same inputs,
mask, initial parameters, patch counts and selected queries. The mixed
version rounds the input and weight of each projection to BF16 and
accumulates into FP32. Backward rounds both operands of each gradient
product, including its incoming gradient. Residuals, bias, attention
scores and values, normalization, Smooth L1, AdamW and the momentum
encoder update retain FP32 arithmetic.

## A100 PCIe

The [A100 worker](a100.md) ran the model from `d92baa2` at batch four.
The encoder and predictor use one block each. The predictor has half
the encoder width. Increasing the width grows the number of attention
heads, with 64 channels per encoder head and 32 per predictor head.

Each time is **median µs for FP32 / mixed** over 21 synchronized windows
of 16 replays. The order alternates across trials and shapes. Training
includes both encoders, predictor, loss, reverse pass, optimizer and
moving average. The final columns give the root mean square difference
between initial masked predictions and the two losses at update two.

| Width | Patches | Encoder | Predict | Train | Prediction RMS | Second loss |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 58.5 / 47.8 | 109.9 / 97.1 | 379.1 / 320.7 | 0.00157 | 0.532300 / 0.532140 |
| 128 | 196 | 77.1 / 76.9 | 133.1 / 145.9 | 521.5 / 537.8 | 0.00167 | 0.517179 / 0.517207 |
| 128 | 576 | 163.6 / 134.3 | 201.2 / 202.0 | 814.7 / 768.3 | 0.00156 | 0.505166 / 0.505209 |
| 384 | 64 | 120.3 / 78.4 | 176.5 / 148.1 | 652.1 / 538.1 | 0.00172 | 0.494166 / 0.494078 |
| 384 | 196 | 261.6 / 139.4 | 323.2 / 239.7 | 1,306.8 / 897.6 | 0.00166 | 0.523955 / 0.523950 |
| 384 | 576 | 567.9 / 293.4 | 652.3 / 322.8 | 2,511.2 / 1,286.4 | 0.00163 | 0.532597 / 0.532544 |
| 768 | 64 | 309.9 / 139.6 | 327.7 / 213.4 | 1,309.2 / 847.0 | 0.00171 | 0.488515 / 0.488562 |
| 768 | 196 | 875.8 / 236.4 | 797.5 / 367.5 | 3,323.6 / 1,492.2 | 0.00160 | 0.493742 / 0.493746 |
| 768 | 576 | 1,636.7 / 628.5 | 1,506.8 / 547.5 | 5,797.7 / 2,341.8 | 0.00167 | 0.480096 / 0.480080 |

At width 768 the geometric mean speedups over FP32 were **2.04×** for
training and **2.41×** for inference. At width 384 the ratios were
1.51× and 1.62×. At width 128, mixed execution regressed on prediction
at 196 and 576 patches and training at 196 patches. The geometric means
were 1.07× for both training and inference. FP32 remains the default.

Within each precision all 251,982,866 values agreed bit for bit between
eager and replay. Across precisions, 14,050,916 values differed by more
than `2e-5 + 2e-4 * abs(fp32)`. The largest absolute difference was
below 0.010 and the largest loss change was below 0.000161. The
[small independent oracle](../tests/test_jepa_mixed.mojo) rounds FP32
bit patterns explicitly, evaluates every row and checks all gradients,
moments, weights and teacher updates. Two synthetic updates cannot
establish representation quality or convergence.

## Reproduce

Use the [locked GPU setup](reproduce.md#gpulab-storage) and CPU affinity
appropriate to the worker. Build both binaries from the same package
and examples. The runner rejects mislabeled timings and any bitwise
replay differences. It records cross-precision differences separately.

```sh
mkdir -p build
pixi run --locked test-jepa-mixed
pixi run --locked mojo build -O3 -I . -I examples benchmarks/jepa_steps.mojo -o build/jepa-steps
pixi run --locked mojo build -O3 -I . -I examples -D BF16=1 benchmarks/jepa_steps.mojo -o build/jepa-steps-bf16
taskset -c 43,91 python benchmarks/jepa_precision.py build/precision.csv.gz --scratch /dev/shm
python3 benchmarks/run_jepa.py --report build/precision.csv.gz
```

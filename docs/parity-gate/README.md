# v0.25 parity gate replay

> Historical record of a replay against the tinygrad 0.14.0 release. The oracle now tracks tinygrad HEAD in the local `tinygrad/` checkout; reproduce current results with the commands in the [behavior inventory](../tinygrad-inventory.md#reproduce).

The v0.25 gate remains open and the package stays at 0.1.0. At the end of
session 25, the first pending verification was the physical NVIDIA baseline.
A subsequent [headless RTX replay](../headless-gpu.md#single-device-replay)
verified all 71 named cases and checkpoint exchange after a CUDA cosine fix. The
[behavior inventory](../tinygrad-inventory.tsv) contains 529 rows. A Mojo entry
point and local test are both present for 340 rows. Another 189 need a complete
mapping, and existing scoped mappings still need per-dtype and per-device
coverage. The [v0.24 report](../release-candidate/README.md) retains its mapped
upstream replay and runtime evidence. The [benchmark report](../../benchmarks/README.md)
records the offline CPU classifier and cached transformer results.

## CPU evidence

The 71 named fixtures matched 716 observations. The dtype matrix matched 515
and pointwise replay matched 82. All 24 comparison mutations were rejected and
both FP8 E4M3 compile restrictions passed. The differential TSV reproduced
the v0.24 file byte for byte. The inventory check matched every installed
tinygrad Python source file against the pinned tree. The locked native tensor and
training suites passed.

All 73 CPU reference records reproduced the v0.24 JSON byte for byte
(`c03c9c3a2b244b613b35c98372156f587a886b7672b439f60a9b88006fa5d5ed`).
Safetensors exchange preserved 13 dtypes. Exact training resume and
cross-implementation next-update replay checked 21 tensors per comparison.
The ONNX replay matched five outputs with 34 FP32 values and rejected 12
invalid models. Native CPU and mapped DISK replay passed, along with the
tinygrad PYTHON and mocked DSP comparisons and the NULL dispatch check. The
GGUF replay matched 19 binary payloads and rejected 13 malformed files.
Llama, Qwen2 and Qwen3 matched tokenizer IDs and six 265-value logit arrays
per model. The locked training example ran successfully.

The focused upstream dtype run reported 27 passing test IDs and skipped
the BOOL bitcast case. The mapped NULL schedule test passed with `SPEC=2`.
The broader NULL suite link has no exact test ID and remains unrun.

## Scope of this replay

The Metal replay requires `--gpu-api metal` and verifies the MAX device header
before accepting results. Single- and two-device runs require ordinals 0 and
0–1 respectively. Release commands also specify the expected CUDA or HIP API.
Mojo placement is checked independently for the tensor observations.

The pinned Metal renderer excludes FP64 storage. The Metal profile retains
714 named observations, 479 dtype observations and 80 pointwise observations.
The replay reports the other 40 as `not-applicable`, including bitcasts and
casts that consume an FP64 tensor but produce another dtype. All 169 pure
promotion-rule observations remain applicable. The sequential RNG oracle omits
the unavailable FP64 draw when computing the following FP32 sample. Native
rejection checks cover FP64 construction, transfer, cast, bitcast, RNG and
safetensors placement. Failed RNG draws preserve the seed and both stream
counters. The Metal safetensors test expects 12 dtypes and retains FP64 in
the source archive to test the failed placement.

The pinned renderer eligibility and comparator controls passed. An
Apple-targeted Mojo process on Linux also exercised the FP64 RNG validation
without opening a GPU. It rejected uniform and normal draws before changing
the counters and ran FP64 sampling on CPU in the same build.

## Physical accelerator gate

The `sm_120` named and dtype runners stopped at MAX initialization with
NVML code 9. The two-device replay and checkpoint replay hit the same
blocker. The `gfx942` named and dtype runners stopped at missing
`libamdhip64.so`. Neither runtime reached device assertions. The named,
dtype, checkpoint and runtime probes all emitted Apple M4 AIR on Linux.
Physical Metal execution and the device-side rejection checks remain open.

The subsequent RTX replay verified the single-device CUDA differential and checkpoint gates.
Physical multi-device execution, the other accelerator checkpoint gates and physical
runtime comparisons still need evidence.
Cross-implementation training resume remains CPU-only. The scoped CPU
results and accelerator builds leave the full inventory and release gates
open.

## Evidence archive

The replay bundle includes the pinned upstream source archive, the committed
Mojo code and fixture generators, the shared tensor inputs, generated
interchange fixtures, reference JSON, current replay logs and TSVs, and the
earlier mapped upstream and benchmark reports. From the bundle root, run
`sha256sum -c SHA256SUMS` before reproducing the results. The Mojo checkout
snapshot is in `mojograd/`, and `upstream/`
contains the source tarball to unpack and use as the oracle source tree.

## Reproduce

Use Python 3.13.15, tinygrad 0.14.0 at
`6f87158d77f66a36d5f8bbe915170b24e2acabe8`, Pixi 0.81.0, Mojo 1.2.0
(`2016d0cd`) and MAX Core 26.7.0. The pinned source archive has SHA-256
`8d12651b8e06504732d1999503907efd0815161979437bea1ffce0b8a9ce17cb`.
Use the [source and environment setup](../release-candidate/README.md#reproduce)
and the [Pixi lockfile](../../pixi.lock). Run from the repository root.

```sh
export PYTHONDONTWRITEBYTECODE=1 CACHEDB="$work/native.db"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$oracle" scripts/inventory_tinygrad.py "$upstream" --check
pixi run --locked test
pixi run --locked train
"$oracle" tests/compare_tinygrad.py --evidence "$work/cpu.tsv"
"$oracle" tests/compare_tinygrad.py --reference-cases > "$work/references.json"
"$oracle" tests/test_replay_support.py -v
"$oracle" tests/compare_checkpoint.py
"$oracle" tests/compare_onnx.py
PYTHONPATH="$upstream" "$oracle" tests/compare_gguf.py
"$oracle" tests/compare_runtime.py
PYTHONPATH="$upstream" MOCKDSP=1 "$oracle" tests/compare_runtime.py --oracle-device DSP
"$oracle" scripts/replay_upstream.py "$upstream" "$work/upstream-dtypes" \
    --suite test/backend/test_dtype.py
SPEC=2 RUN_SLOW=1 "$oracle" scripts/replay_upstream.py "$upstream" "$work/upstream-null" \
    --device NULL --suite test/null/test_schedule.py
```

On physical NVIDIA and AMD runners, substitute the installed architecture and
MAX API. Run the matching upstream runtime checks from the v0.24 report as
well. The differential and checkpoint comparators use a CPU oracle.

```sh
"$oracle" tests/compare_tinygrad.py --gpu-only --target-accelerator sm_120 \
    --gpu-api cuda --evidence "$work/cuda.tsv"
"$oracle" tests/compare_tinygrad.py --multi-gpu --target-accelerator sm_120 \
    --gpu-api cuda --evidence "$work/two-cuda.tsv"
"$oracle" tests/compare_checkpoint.py --gpu --target-accelerator sm_120 --gpu-api cuda
"$oracle" tests/compare_tinygrad.py --gpu-only --target-accelerator gfx942 \
    --gpu-api hip --evidence "$work/hip.tsv"
```

On Linux, `--emit air` can check Apple-target compilation. From a macOS
checkout with the matching toolchain, build host executables and replay on
the physical device. Use the supported architecture for that Mac.

```sh
pixi run --locked mojo run -I . --target-accelerator apple-m4 tests/test_metal_dtype.mojo
for runner in run_fixtures run_dtype_matrix test_checkpoint test_runtime; do
    pixi run --locked mojo build -I . --target-accelerator apple-m4 --emit air \
        "tests/$runner.mojo" -o "$work/$runner.air"
done
```

```sh
for runner in run_fixtures run_dtype_matrix test_checkpoint test_runtime; do
    mojo build -I . --target-accelerator apple-m4 "tests/$runner.mojo" -o "$work/$runner"
done
"$oracle" tests/compare_runtime.py --runner "$work/test_runtime" --gpu-api metal --oracle-device METAL
"$oracle" tests/compare_tinygrad.py --gpu-only --gpu-api metal \
    --fixture-runner "$work/run_fixtures" --dtype-runner "$work/run_dtype_matrix" \
    --evidence "$work/metal.tsv"
"$oracle" tests/compare_checkpoint.py --gpu --gpu-api metal --runner "$work/test_checkpoint"
```

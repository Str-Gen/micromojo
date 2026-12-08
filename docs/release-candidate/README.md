# v0.24 release-candidate replay

> Historical record of a replay against the tinygrad 0.14.0 release. The oracle now tracks tinygrad HEAD in the local `tinygrad/` checkout; reproduce current results with the commands in the [behavior inventory](../tinygrad-inventory.md#reproduce).

This replay uses tinygrad 0.14.0 at `6f87158d77f66a36d5f8bbe915170b24e2acabe8`,
Mojo 1.2.0 (`2016d0cd`) and MAX Core 26.7.0. The Linux environment comes
from the [Pixi lockfile](../../pixi.lock). The pinned source archive
matches SHA-256 `8d12651b8e06504732d1999503907efd0815161979437bea1ffce0b8a9ce17cb`.

The candidate gate is open and the package stays at 0.1.0. The
[behavior inventory](../tinygrad-inventory.tsv) still has 529 rows.
Of these, 340 identify both a Mojo entry point and a local test, up
from 268. Of the 189 remaining, 184 lack a Mojo entry point and five
lack a local test. The added links include movement, indexing, autograd,
spatial operations, loss functions, RNG and placement. A linked test can
exercise a subset of the upstream contract, so the surface rows stay open.
Of the rows with local tests and Mojo entries, 74 still lack an upstream
test link.

## CPU differential replay

The 71 named fixtures matched 716 observations. The dtype matrix added 515
observations and pointwise replay added 82, for 1,313 in total across 13
result dtypes and metadata. The 24 negative controls rejected their mutations.
The CPU and `sm_120` PTX FP8 E4M3 compile restrictions also passed. FP8
execution remains open. [Fixture and dtype results](cpu-differential.tsv)

The four multi-device fixtures matched 29 CPU observations covering view
transfer, deferred roots and gradients, collectives and two AdamW updates
with uneven shards. This replay exercises logical CPU ranks. Two physical
accelerators are needed for the corresponding GPU gate.

All 73 reference records reproduced the session 23 JSON byte for byte
(SHA-256 `c03c9c3a2b244b613b35c98372156f587a886b7672b439f60a9b88006fa5d5ed`).
The package tensor and training tests, training example, and inventory
regeneration check passed.

The CPU checkpoint exchange preserved exact payloads for 13 safetensors
dtypes, including NaN payloads and signed zero. Exact native training
resume covered 21 tensors. The bidirectional tinygrad and Mojo training
exchange matched 21 tensors per comparison, including predictions,
gradients, optimizer state and the next RNG draw. CPU ONNX matched 34
FP32 values from five outputs and rejected 12 invalid models.

The prebuilt-runner options reproduced the differential TSV byte for
byte with the session 23 named fixture executable and the current dtype
build. The current prebuilt checkpoint executable passed the CPU exchange
and resume checks.

CPU GGUF matched 19 binary payloads and rejected 13 malformed files.
Llama, Qwen2 and Qwen3 matched tokenizer IDs and six 265-value logit
arrays per model. The runtime comparison matched FP32, INT32 and bool
observations on CPU against tinygrad CPU, PYTHON and mocked DSP. The
native probe also matched the NULL dispatch count and four exact files
for DISK, covering byte, INT32 and FP16 views.

## Accelerator evidence

| Target | Replay outcome | Runtime evidence still due |
| --- | --- | --- |
| NVIDIA `sm_120` | Named fixtures and dtype replay, all four two-device cases and checkpoint replay reached MAX initialization. NVML returned code 9 in every invocation. | The v0.2 physical GPU baseline and the subsequent dtype, training, checkpoint and two-device gates remain open. |
| AMD `gfx942` | Named fixtures and dtype replay reached MAX initialization. Both stopped at missing `libamdhip64.so`. | Native HIP execution, checkpoint exchange and physical multi-device workloads remain open. |
| Apple M4 | The named fixture runner and dtype matrix emitted AIR on Linux. | No physical Metal runner was available. Metal execution and its FP64 restriction, the applicable dtype subset and model/checkpoint replay remain open. |

Each target requested 71 named fixtures, 515 dtype observations and 82
pointwise observations in its single-device replay. Device initialization
failed before any of those observations ran. The
accelerator gate requires the mapped tests and Mojo workloads to pass on
their applicable physical devices.

## Pinned upstream replay

The CPU-default run reported 210 passing test IDs and two skips. The
skips were the BOOL bitcast case and the hardware-gated profiler. Eight
links remain unrun under CPU, including five suite-level links that need
exact IDs, two device-specific tests and one NULL schedule test. The NULL
test passed in its own replay. The CPU run included the slow NN and
optimizer cases, convolutional MNIST, GGUF and the checkpoint references.
[CPU test results](upstream-cpu.tsv) · [NULL test results](upstream-null.tsv)

The initial NULL audit found an incorrect link from the local record
decoder to `TestRealWorld.test_forward_cifar`. That upstream test uses
random tensors and enforces a kernel-count limit. It reported 30 kernels
against a limit of 27, both in the initial run and with upstream CI's
`SPEC=2`. The stale link was removed. The local record-decoding fixture
passed its differential comparison and still needs a matching upstream
test ID.

## Reading the evidence

- The differential report groups observations by fixture, declared result dtype
  and runner mode. `metadata` covers observations such as errors, dispatch
  counts and promotion rules. A pass applies to the whole fixture under its
  existing tolerances and invariant checks. On runner failure, dtype counts
  describe the expected observations and the whole invocation stays open.
- The upstream report links executed test IDs to inventory IDs. It selects only
  exact mappings that have both a local test and a Mojo entry point. The two
  inherited `TestDType` methods expand to the 13 concrete classes used in
  the local matrix. The status includes skips, collection gaps, errors and cases
  that require another runtime. A passing upstream test establishes reference
  behavior for that test. Mojo behavior is evidenced by the linked local test.
- The single-GPU and multi-GPU differential modes compare with the pinned
  CPU oracle. Native placement checks and MAX API, model and ordinal output
  identify the physical run. Use upstream replay on the matching tinygrad
  device and record its result separately. Hardware builds and CPU execution
  of a GPU binary establish compilation and CPU coverage.

## Reproduce

Verify and unpack the archive using the
[inventory commands](../tinygrad-inventory.md#reproduce). Set `upstream`
to that absolute source path. The commands below run from the repository root.

```sh
pixi install --locked
work=$(mktemp -d)
uv venv --python 3.13 "$work/oracle"
oracle="$work/oracle/bin/python"
uv pip install --python "$oracle" --index https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match 'torch==2.9.1+cpu' 'tinygrad==0.14.0' \
    'numpy==2.5.5' 'pytest==9.2.0' 'hypothesis==6.170.17' 'onnx==1.23.2' \
    'gguf==0.19.0' 'safetensors==0.8.0'
export PYTHONDONTWRITEBYTECODE=1 CACHEDB="$work/native.db"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$oracle" scripts/inventory_tinygrad.py "$upstream" --check
"$oracle" tests/compare_tinygrad.py --evidence "$work/differential.tsv"
"$oracle" tests/compare_tinygrad.py --reference-cases > "$work/references.json"
pixi run --locked test
pixi run --locked train
"$oracle" tests/compare_checkpoint.py
"$oracle" tests/compare_onnx.py
PYTHONPATH="$upstream" "$oracle" tests/compare_gguf.py
"$oracle" tests/compare_runtime.py
PYTHONPATH="$upstream" MOCKDSP=1 "$oracle" tests/compare_runtime.py --oracle-device DSP

RUN_SLOW=1 "$oracle" scripts/replay_upstream.py "$upstream" "$work/upstream-cpu" --timeout 240
SPEC=2 RUN_SLOW=1 "$oracle" scripts/replay_upstream.py "$upstream" "$work/upstream-null" \
    --device NULL --suite test/null/test_schedule.py
```

The upstream script stores pytest logs and JUnit XML by module in the new
report directory. `RUN_SLOW=1` opts into upstream's NN, optimizer and other
slow tests. The upstream MNIST case needs dataset files. Its download cache
is scoped to the report directory. Use the existing
[offline classifier and transformer benchmark](../../benchmarks/README.md#offline-classifier-and-gguf-transformer-on-cpu)
for the small local workload measurements.

On physical target runners, use the accelerator architecture and tinygrad
runtime for that machine. This is the NVIDIA Blackwell run list.

```sh
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/test_runtime.mojo -o "$work/runtime"
"$oracle" tests/compare_runtime.py --runner "$work/runtime" --gpu-api cuda --oracle-device CUDA
"$oracle" tests/compare_tinygrad.py --gpu-only --target-accelerator sm_120 --evidence "$work/cuda.tsv"
"$oracle" tests/compare_tinygrad.py --multi-gpu --target-accelerator sm_120 --evidence "$work/two-cuda.tsv"
"$oracle" tests/compare_checkpoint.py --gpu --target-accelerator sm_120
RUN_SLOW=1 "$oracle" scripts/replay_upstream.py "$upstream" "$work/upstream-cuda" --device CUDA --timeout 240
```

For AMD MI300 use `gfx942`, MAX API `hip`, and tinygrad `HIP` for the
corresponding tests. Use the upstream `NV` and `AMD` backends for HCQ
tests. Use `--fixture-runner` and `--dtype-runner` to pass previously
built differential executables. The checkpoint, ONNX, GGUF and runtime
comparators take a prebuilt executable with `--runner`.

On macOS build with the matching Mojo/MAX toolchain and use a Metal
runner. The Linux compile checks used `mojo build --target-accelerator apple-m4 --emit air`
with `tests/run_fixtures.mojo` and `tests/run_dtype_matrix.mojo`. FP64
placement is unsupported on Metal. The unrestricted named
fixture, dtype matrix and safetensors replay request FP64 placement and
need Metal-specific scoping before their full runs can complete.
The [runtime report](../tinygrad-inventory.md#session-22-runtime-evidence)
lists the remaining device and storage backends.

The next gate still needs the physical GPU baseline, per-dtype and
per-device contract coverage, and runtime evidence for the open inventory
rows. Multi-device behavior beyond the four fixtures and cross-implementation
GPU training resume remain open.

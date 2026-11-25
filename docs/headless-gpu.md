# GPU tests in headless Codex sessions

On this Linux host, a systemd user service sees the RTX 5090. Codex CLI 0.172.0's roadmap workspace sandbox constructs a private `/dev` without the NVIDIA character devices. In that sandbox `nvidia-smi -L` fails and `nvmlInit_v2()` returns 9. The same driver and Pixi environment work when the compute device nodes are present. An explicit filesystem read grant for the device files also reproduced the failure.

## Run a project task

The roadmap harness now adds the `mojods_gpu.run_gpu_task` MCP tool when the launching host exposes the NVIDIA control device. The regular Codex shell edits and commits in the workspace. The GPU tool reads those edits and runs a named task with `pixi run --locked`. Mojograd exposes `test-gpu`, `train-gpu` and `replay-gpu-baseline`.

Other mojods repositories can use the same launcher. Run the following in the target checkout, with its locked default Pixi environment already installed. Substitute its GPU task names and the path to this helper.

```bash
gpu_helper=/path/to/mojograd/scripts/gpu_tasks.py
gpu_config=$(uv run --python /usr/bin/python3 --script "$gpu_helper" config "$PWD" test-gpu)
codex -a never -s workspace-write -c "$gpu_config" exec \
  'Call mojods_gpu.run_gpu_task with task test-gpu and report its exit and output.'
```

Configuration applies to that invocation. It preapproves the single tool for the task names supplied at startup. Codex launches the server inside Bubblewrap. The server and its child processes share that GPU sandbox. It exposes the Linux system libraries, GPU driver information, the numbered NVIDIA devices, `nvidiactl`, and `nvidia-uvm`. The host checkout and Pixi environments are mounted read-only. An existing `build/` gets a private copy-on-write layer, and the tool uses temporary space for Pixi task metadata, compiler caches and test outputs. The sandbox has its own PID and network namespaces and a private home. Output and exit status return through MCP.

This launcher was tested on Arch Linux x86-64 with `/usr/bin/bwrap` 0.13.1, `/usr/bin/pixi`, system Python 3.14, `uv`, and a working NVIDIA compute driver. The first configuration run provisions the pinned Python MCP SDK via uv. Install project dependencies and prepare any external fixtures before running an offline task.

## Check the fix

The regression test starts the actual GPU tool, verifies that an unlisted task is rejected, and checks the MAX CUDA device header, layer gradients, SGD trajectory, and Muon/AdamW trajectory against tinygrad 0.14.0.

```sh
uv run --python 3.13 --script tests/test_headless_gpu.py
```

A separate `codex exec` smoke run launched by systemd completed both `test-gpu` and `replay-gpu-baseline` on CUDA device 0, an RTX 5090. The latter reported a loss of 0.05847118 at epoch 50. The same tool configuration, pointed at Pyre's existing checkout and its own locked environment, passed its GPU transfer checks, all 18 inference tests, and its prediction example.

## Single-device replay

The headless run against `df1c966` found one gradient mismatch in `elementwise_backward`. The CUDA FP32 cosine approximation lost precision near a zero, which the tangent derivative amplified. After correcting the cosine range reduction, all 71 named cases, 515 dtype observations and 82 pointwise observations passed on the RTX 5090 at the original tolerances. The separate checkpoint replay passed all 13 safetensors dtypes and exact training resume across 22 tensors. This host exposes one GPU. Physical two-GPU execution remains open. [Per-case RTX evidence](parity-gate/rtx5090-single-device.tsv)

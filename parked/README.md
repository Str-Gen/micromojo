# Parked

Work we are **not** continuing. On 2026-12-11 we decided to keep building native mojograd (`mojograd/`). The evidence is in `max-training/README.md`. Everything here is kept for reference and can be revived, but nothing in the main project depends on it.

The installed environments were deleted to save space. Each entry below says how to recreate its environment.

| Path | What it was | Why parked | Git | Recreate env |
|---|---|---|---|---|
| `max-training/` | Spike: a whole training step compiled as one MAX graph from Python, with a Mojo custom op. It also benchmarks tinygrad-mojo against native mojograd. | Smaller code, but slower on GPU at FP32, 1–2 min cold compiles, silent TF32 and a cuBLAS dependency. MAX could return later as an optional backend. | Tracked in mojograd | `pixi install -e max-spike` |
| `tinygrad-mojo/` | Git worktree of `tinygrad/`, branch `mojo-renderer` (`95532a5`). Adds a Mojo kernel renderer (`DEV=CPU:MOJO`). | The renderer ties Clang kernel for kernel. tinygrad's single-threaded CPU runtime and Python scheduler are the bottleneck, and mojograd replaces those. | Branch `mojo-renderer` in `../tinygrad`'s repo. Ignored here. | `uv sync --python 3.13 --extra testing_minimal` in the worktree |
| `tinygrad-port/` | A literal Mojo port of tinygrad's tensor engine, scheduler and CPU/CUDA training paths (`tgm/`). | Porting tinygrad's compiler stack reproduces what Mojo/MAX already provide. Native mojograd owns only tensor, autograd, fusion and kernels. | Its own local repo (`0bca54d`, **no remote**). Ignored here. | `pixi install` in `tinygrad-port/` |
| Full parity build (branch `main`, `1a7ba4c`) | The tinygrad-parity library: ONNX, GGUF, LLM decode, tokenizer, keccak, sharding, TinyJit, deferred graphs, typed dtype matrix, checkpoints, trainer, W&B tracking, and the parity gate (`tests/`, `scripts/`, `docs/`). | Branch `slim` keeps only tensors, autograd, nn, optimizers and SGEMM, with one kernel body per op on CPU and GPU. | `git show 1a7ba4c:<path>` | `pixi install` on `main` |
| `mojo-renderer-report/` | Phase 2 report: Mojo CPU renderer against Clang. | Belongs to `tinygrad-mojo`. | Tracked in mojograd | — |

`tinygrad-port/` exists only on this disk, so back it up or give it a remote before deleting anything here. To move the worktree back out of `parked/`, use `git -C tinygrad worktree move parked/tinygrad-mojo <dest>`, not `mv`.

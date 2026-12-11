You are running a pruning session in mojograd. The goal is to make mojograd smaller and faster without losing any behavior it has verified against tinygrad HEAD. Work in three parts, in order: record a baseline, prune, then make three targeted additions.

## Context

On 2026-12-11 the project chose native Mojo mojograd as its main line. A MAX-graph-from-Python spike and a Mojo renderer for tinygrad were parked. Read these before starting:
- `parked/README.md`: why each alternative was parked.
- `parked/max-training/README.md`: the spike, its benchmark table and its "Findings".
- `parked/mojo-renderer-report/phase2.md`: why Mojo's select-based lowering beat Clang on softmax.
- `ROADMAP.md` and `docs/tinygrad-inventory.md`: the parity target and how to reproduce it.

A review of tinygrad training traces concluded that a training framework only needs to own four things: tensor/lazy graph, autograd, a fusion planner, and a kernel library. Mojo and MAX already provide the compiler, symbolic simplification and the device runtime (`max.gpu.host`, `max.algorithm`, `linalg`). Code in mojograd that rebuilds one of those is a pruning candidate.

Do not modify `parked/`, `neural-experiments/`, `runs/` or `george-hotz/`. In `tinygrad/`, only run `git -C tinygrad pull --ff-only`.

## Part 0: Baseline (before any change)

1. Create a branch `pruning-run` from `main` and work only there. Start from a clean working tree; if it isn't clean, stop and report.
2. Pull the oracle with `git -C tinygrad pull --ff-only`.
3. Record these numbers in `docs/pruning-run.md`:
   - lines per file in `mojograd/`
   - `pixi run --locked test`
   - the CPU fixture comparison `uv run --script tests/compare_tinygrad.py`, plus `--gpu` if the GPU is reachable
   - `uv run --script scripts/inventory_tinygrad.py --check`
   - benchmarks: `build/train_step {cpu|gpu} 512 2048 20 mlp` and `... 128 0 20 cnn`, built with `pixi run bench-step`'s build command
4. Treat this set of commands as **the gate**. Every commit must leave the gate at least as green as the baseline. If something already fails at baseline, record it and don't fix it unless it blocks your work.

## Part 1: Prune

Remove code, keeping behavior:
- **Unreachable code:** definitions that `mojograd/__init__.mojo`, `tests/`, `examples/` and `benchmarks/` don't reach. Confirm each with a search before deleting it.
- **Duplicate paths:** more than one implementation of the same thing (elementwise execution, broadcasting, reductions, fusion, layout handling) spread across `tensor.mojo`, `typed_tensor.mojo`, `deferred.mojo`, `storage.mojo`, `layout.mojo` and `pointwise.mojo`. Converge on one, keep the faster one, and show the benchmark didn't regress.
- **Dead options and flags:** ones no caller sets to a non-default value.
- **Local reimplementations:** helpers that rebuild something the Mojo stdlib or MAX packages provide. Check that the replacement actually exists in mojo 1.2.0 / max-core 26.7.0 by compiling it.

Do not remove public API. Do not remove any behavior that has a Mojo entry point or a local test in `docs/tinygrad-inventory.tsv`. Do not loosen a fixture tolerance. When in doubt, keep the code and list it in the report as a candidate.

## Part 2: Additions

Each addition needs a measurement before and after on the same machine. Keep it only if it helps without breaking the gate. Report it even if you revert it.

**A. Whole training step as one captured unit, with symbolic batch.**
MAX compiled forward, backward and optimizer into one graph, and changed batch size without recompiling. mojograd already has `TinyJit` and bounded `Dimension`s in `jit.mojo`. Find out whether a full step (zero_grad, forward, loss, backward, `optimizer.step`) on `DeferredTensor`s can be captured and replayed, including a batch size that changes within the declared bounds.
- If it can't, make it work.
- Add a test that a captured AdamW step matches eager values within the existing training tolerances. The test must also show that changing the batch within bounds doesn't increase `compilation_count()`.
- Benchmark eager against captured at the bench shapes.

**B. Close the CPU gap to MAX.**
On this machine (Ryzen 9 5950X), MAX ran the MLP (784→2048→2048→10, batch 512, AdamW) at 44.6 ms per step. Native mojograd ran it at 51.2 ms, split into forward 15.7, backward 30.4 and optimizer 5.0.
- Profile with `perf` to find where the time goes; the backward pass is the largest share.
- Candidates: GEMM tiling and threading for the transposed operands in backward (`_gemm.mojo` already uses `sync_parallelize`); fusing the AdamW update (the `fused` option in `optim.mojo`); elementwise kernels.
- Don't rerun MAX; its environment was deleted. Compare against the 44.6 ms figure.

**C. Select-based lowering.**
tinygrad-mojo's softmax ran 2× faster than Clang's, because `select` lets the compiler vectorize where `?:` branches don't. ReLU in `storage.mojo` already uses `select`.
- Audit the elementwise, reduction, comparison, `where`, softmax and cross-entropy kernels for per-element branches in hot loops: scalar `x if c else y` on data, and `if` inside vectorized loops.
- Rewrite them as SIMD `select` where that vectorizes.
- Measure softmax and log-softmax at 16×4096 and 256×65536, plus the bench steps.

## Constraints

- **FP32 numerics:** results must match tinygrad HEAD in FP32. No TF32, and no vendor BLAS in mojograd itself.
- **Autograd ordering:** build gradients before realizing the forward pass or the loss; see `neural-experiments/gradient_order_probe.py`.
- **Skills:** use the Mojo syntax skill for all Mojo code, and the Mojo GPU fundamentals skill for GPU code.
- **GPU access:** if the GPU isn't visible in your sandbox, follow `docs/headless-gpu.md`. If it still isn't available, report GPU checks as not run; don't claim them.

## Commits and report

- **Commits:** make small atomic local commits, one idea each. Each body names the gate commands you ran and their results. Inspect staged changes before every commit. Don't push, and don't touch other branches or remotes.
- **Report:** finish `docs/pruning-run.md` with four sections:
  - a before/after table: lines per file and in total, gate status, and step times for CPU and GPU, MLP and CNN
  - what you removed and why
  - for each addition (A, B, C): kept or reverted, with numbers
  - candidates you didn't act on
- **Finish:** HEAD is your final commit and `git status` is clean. If you're blocked, report the blocker; don't make a commit that claims completion.

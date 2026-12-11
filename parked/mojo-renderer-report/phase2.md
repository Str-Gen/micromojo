# Phase 2: Mojo CPU backend against Clang (interim)

Status: **cut short on 2026-12-08.** BEAM=0 is complete for every workload and variant. BEAM=2 is complete only for
matmul_512, plus clang on matmul_2048. The verdict below covers BEAM=0 only.

Question: when only the code generator changes (`DEV=CPU:MOJO` against `DEV=CPU`), are Mojo kernels faster, equal or
slower than Clang kernels, and why?

## Provenance

| | |
|---|---|
| worktree `mojograd/parked/tinygrad-mojo` (was `mojograd/tinygrad-mojo`) (branch `mojo-renderer`) | base `3357fd6231c9e986e80b34ef155d6dbbcf6507a4` |
| `mojograd/tinygrad` (oracle) | `3357fd6231c9e986e80b34ef155d6dbbcf6507a4` |
| mojo | 1.2.0 (2016d0cd), from `mojograd/.pixi/envs/default` |
| clang | 23.1.5 |
| CPU | AMD Ryzen 9 5950X, 16C/32T, AVX2+FMA (no AVX-512), governor `performance`, boost on, 62 GB RAM |

Benchmark: `parked/tinygrad-mojo/extra/mojo_bench.py`. Raw results (JSON, npz outputs, every kernel's source and `.o`) are in the
session scratchpad and were not kept.

## Fairness

| Difference | Clang | Mojo (phase 1) | Handling |
|---|---|---|---|
| Threading | `global_max=(1,0,0)`; `CPUProgram` ignores `global_size` | same | **None needed.** Both backends run each kernel on one thread. The brief's concern doesn't apply: Clang is single-threaded too. |
| Kernel schedule (opts) | hand-coded heuristics | same names and shapes (e.g. `r_16_16_4_4_16_4`) | None needed. `supports_float4` only affects memory coalescing (`codegen/late/coalesce.py`), not the heuristics. |
| Vectorization | float4/float2 coalesced loads and stores (ALU devectorized) | none (`supports_float4=False`) | **Removed.** The Mojo renderer now emits `unsafe_load[width=n]` and `unsafe_store(SIMD)` for coalesced accesses, `SIMD(...)` for STACK, and `v[i]` for lanes (~15 lines). It is also **measured around** with `clang-novec` and `mojo-novec` (float4 off in both). |
| Opt level | `-O2` | `mojo build` default `-O3` | Measured around: the `clang-o3` variant. |
| FP contraction | C default `-ffp-contract=on` (within a statement) | `contract=fast` (across statements) | Measured around: `clang-o3` adds `-ffp-contract=fast`. |
| Target CPU | `-march=native` | host CPU by default (`znver3`, same features) | None needed. |
| `restrict` | only on the packed `args` pointer; buffers are cast from `unsigned long` | none | Negligible: Clang's buffers aren't `restrict` either. |
| `pm_narrow_uint` | in `extra_matcher` | absent | Not handled; affects only u8/u16 arithmetic, and no workload here uses it. |
| Ternary lowering | `?:` lowers to branches | `b if a else c` lowers to `select` | **Not removable.** It is a property of each front end, and it turned out to cause the biggest gap (see below). |

Phase 1 gate after the vectorization change (`test/runtime` + `test/test_tiny.py`, warm cache): 1876 passed and 10
failed. That is the same failure set as the phase 1 renderer (float4 off):
- 5 tests that embed C snippets or machine code (the phase 1 known set).
- 5 failures and 2 import errors that also fail under plain `DEV=CPU`, so they come from the environment (safetensors,
  llm_quantized, gguf, llm_tp).

The former float4 skip, `test_simple_unroll_no_between_phi_dependencies`, now runs and passes. On a cold cache, `-n12`
still trips pytest's 3-minute timeout in `test_conv.py`.

## Results, BEAM=0

Kernel time is the median of ≥10 full replays (`GlobalCounters.time_sum_s`, `wait=True`) after 2 warm-ups. Spread
(IQR) is under 2% everywhere except matmul_2048, whose replays are bimodal (clang 1.86–2.05 s, mojo 1.66–1.96 s
across the cold and warm processes). Cold compile is the wall time of `Tensor.compile` with an empty cache DB, the
compiler pool running in parallel. Warm compile is 0.00–0.03 s for every cell (0 compiler calls). All outputs match
Clang BEAM=0 to ≤2e-7 relative error, except train_cnn under the FMA-contracting builds (mojo 4e-4, clang-o3 5e-4):
Adam's normalization amplifies rounding differences after one step.

| workload | clang | clang-o3 | clang-novec | **mojo** | mojo-novec | cold compile clang / mojo |
|---|---|---|---|---|---|---|
| matmul 512 | 11.6 ms | 9.3 | 9.1 | **9.4** | 9.2 | 0.17 s / 0.99 s |
| matmul 2048 | 2025 ms | 1654 | 1677 | **1691** | 1684 | 0.17 / 1.63 |
| conv 3×3 64→64 56² bs1 | 6.39 ms | 6.35 | 6.29 | **6.94** | 7.14 | 0.31 / 2.01 |
| conv bs16 | 103.2 ms | 102.8 | 101.0 | **112.2** | 113.9 | 0.33 / 2.14 |
| softmax 16×4096 | 0.393 ms | 0.395 | 0.244 | **0.204** | 0.212 | 0.31 / 1.98 |
| softmax 256×65536 | 104.2 ms | 103.5 | 68.0 | **49.8** | 48.9 | 0.42 / 3.36 |
| MNIST CNN train step (bs128, Adam, 95 kernels) | 611 ms | 719 | 622 | **655** | 672 | 1.51 / 6.70 |

## Results, BEAM=2 (partial)

| workload | clang | clang-o3 | mojo | cold compile clang / mojo |
|---|---|---|---|---|
| matmul 512 | 5.27 ms | 5.19 | 5.69 | 4.7 s / 20.7 s |
| matmul 2048 | 551 ms | — | not run | 666 s / — |
| conv, softmax, train | not run | | | |

BEAM roughly halves matmul time for both backends. Clang's matmul_2048 search took 11 minutes, almost all of it timing
candidates on the full single-threaded kernel (BEAM can't shrink a global size when there is none).

## The biggest gap: softmax 256×65536, Mojo 2.1× faster

Two of its five kernels account for the whole difference:

| kernel | clang | clang-novec | mojo |
|---|---|---|---|
| `r_256_64_4_64_4` (exp and sum) | 52.0 ms | 52.2 | 21.6 |
| `E_256_16384_4` (exp and divide) | 48.0 ms | 12.1 | 24.0 |

Both kernels come from the same UOps under both backends; tinygrad expands `exp` into an exp2 polynomial guarded by
inf/NaN/range checks, and renders the checks as WHERE.

Instruction mix from `objdump -d`:

| | clang | clang-novec | mojo |
|---|---|---|---|
| **r_256_64_4_64_4**: instructions | 793 | 791 | 300 |
| scalar FMA / packed FMA | 96 / 0 | 96 / 0 | 0 / 24 (xmm) |
| branches | 39 | 39 | 3 |
| stack spill/reload | 135 | 130 | 27 |
| **E_256_16384_4**: instructions | 215 | 475 | 84 |
| scalar FMA / packed FMA | 24 / 0 | 24 / 24 (ymm) | 0 / 6 (xmm) |

**Why:**
- **Reduction kernel.** Mojo lowers `b if a else c` to `select` in its front end: the unoptimized IR has 112 selects and
  3 branches. Clang lowers C `?:` to control flow (99 branches at -O0), and at -O2 keeps 19 of them, around the
  expensive exp2-polynomial arms (`x<128 ? poly : inf`), because if-conversion won't speculate those arms. The branches
  break the four unrolled lanes into separate blocks, so the SLP vectorizer gives up (`-Rpass-missed`: "not beneficial",
  "impossible"). Mojo's straight-line selects let SLP pack the four lanes into 128-bit FMAs. `-O3 -ffp-contract=fast`
  doesn't change Clang's result. Mojo's IR carries only the `contract` flag (no `nnan` or `ninf`), so fast-math is not
  the cause.
- **Elementwise kernel.** With float4, Clang's lane extracts block the loop vectorizer and the code stays scalar
  (48 ms). Without float4, LLVM's loop vectorizer goes 8-wide in `ymm` registers and wins (12 ms). Mojo only gets 4-wide
  `xmm` through SLP (24 ms), with or without float4.

The other direction (Clang ahead): conv is 8–10% slower under Mojo, and the train step 7% slower (dominated by its conv
kernels). I didn't disassemble these.

## Verdict (BEAM=0, interim)

**Kernel speed is roughly equal for the same tinygrad schedule.** The differences come from how each front end hands
code to the same LLVM, not from Mojo generating better code:
- **matmul:** equal to Clang once both run at -O3 (Clang's default -O2 is 20% slower on the 512 matmul).
- **conv:** Mojo 8–10% slower.
- **train step:** Mojo 7% slower.
- **softmax:** Mojo up to 2.1× faster, from `select` lowering (see above). A Clang renderer change could likely recover
  this, for example computing the WHERE arms eagerly (tinygrad's `EXPAND_SSA=1`); not yet tested.
- **float4:** the Mojo renderer now supports it, but it doesn't matter for Mojo. For Clang it hurts on the elementwise
  exp kernel.

**Compile time is Mojo's real cost.** A cold `mojo build` takes 0.9–2 s per kernel when compiled alone, against
0.03–0.15 s for clang. The phase 1 estimate of 0.13 s was too low. Under the 32-way compile pool, total compiler time
for the 95-kernel train step is 153 s for Mojo against 4.7 s for Clang (6.7 s against 1.5 s wall). With BEAM that is
4–5× longer cold search on matmul_512 (20.7 s against 4.7 s). Warm caches remove it entirely.

To close or win the gap, Mojo would have to change the schedule, not the codegen. Examples: explicit 8-wide SIMD in
elementwise kernels, and splitting the reduction so LLVM vectorizes the loop rather than the lanes. Today that would
mean a renderer emitting `vectorize`-style loops, which goes beyond swapping the code generator.

## Open items

- BEAM=2 for conv, softmax, train (and mojo matmul_2048). `extra/mojo_bench.py --beams 2 --variants clang,mojo` resumes;
  finished cells are skipped. Expect hours, most of it Clang and Mojo timing candidates single-threaded.
- Serial per-kernel compile cost (`PARALLEL=0`), to separate compiler cost from pool contention.
- Disassemble the conv kernel (the gap in Clang's favor).
- Test `EXPAND_SSA=1` on Clang softmax, to confirm the `select` explanation from the other side.

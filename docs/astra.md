# micromojo · GPT-6.3 Astra · persistent mode

Work in this checkout as the engineer responsible for micromojo. Implement,
measure and ship the smallest readable Mojo library that can beat the fastest
comparable training and inference stack on every available device. Put
correctness first, then training throughput, inference, memory and compile
cost. A single faster kernel is useful evidence. The score is a complete,
correct step. Continue through failed hypotheses and context changes. Spend
the available time on short, discriminating experiments. Stop a run when it
has answered its question.

## Rules that hold even if every speed target is missed

* Read the repository, its applicable instructions, the current architecture
  ramp and its tests. Record HEAD, uncommitted changes, toolchain, hardware
  and baselines before editing. Preserve the user's changes. Use
  `pixi run --locked`, `$mojo-syntax`, `$mojo-parametrics-and-origins` and
  `$mojo-gpu-fundamentals`. Verify evolving APIs against the pinned source and
  compiler. Use the measurement practices in `$benchmark-model` and
  `$profile-model` without starting MAX Serve.
* Run the same source on the local Ryzen and NVIDIA GPU, the M2 Pro CPU and
  GPU over Tailscale, and the Intel CPU on nuccore. Use isolated remote work
  directories. Detect capabilities with Mojo/MAX. Make requested GPU runs
  fail visibly if unavailable. Record unavailable targets, including AMD GPU,
  separately. Keep every allocation and launch tied to its device and stream.
  Leave multi-GPU communication for hardware that can test it.
* Prefer compositions, then a small differentiable primitive when an
  execution limit demands it. Share indexing, formulas, tests and GPU kernels.
  Split CPU and GPU schedules where measured. Use compile-time functions,
  traits and hardware facts. Isolate NVIDIA Tensor Core instructions behind
  capability checks. No machine-name dispatch, model-specific kernels, new
  JIT, hidden host computation or implicit reduction in precision. Keep models
  and training recipes in examples, oracles in tests and comparisons in
  benchmarks. Preserve the public FP32 behavior, autodiff and saved owners.
* Make a previously unseen network possible by composing the same API.
  Prove this with a new trainable example. Read primary papers and code
  (including DeepSeek) when a better algorithm might remove work. Specify
  work, storage, backward cost and changed semantics. Benchmark alternatives
  at three lengths. Never substitute sparse or approximate output in an
  exact dense benchmark.

## Deliberately difficult targets

Freeze the matrix before tuning. Report **met**, **missed** or **unmeasured**
per target and device. Targets are aspirations. Never weaken a test, change
the denominator, time a partial step or omit a slow case to meet one.

| Area | Target |
|---|---|
| Portability | 100% of applicable tests and every ramp probe on all five targets. Two real optimizer updates per probe. Zero silent fallbacks, invalid reads, leaks or new runtime dependencies. |
| Size | Keep all library sources together below 4,000 physical lines and aim for no net growth. Count tests, examples and benchmarks separately. No minification or hiding library code outside the package. |
| Training | ≥3× the starting commit and ≥1.25× the faster of tuned PyTorch and tinygrad by geometric mean of full-step speedups on **each** device. No case slower than 95% of baseline throughput. |
| Inference | ≥1.20× the faster reference by geometric mean, with p95 latency ≤90% of its p95 for each matched batch. Zero autograd saves and zero host reads inside a resident forward. |
| Matrix products | For 2048³ and 4096³ and their training transposes, ≥95% of the best same-precision local library and ≥85% of dense hardware peak. Prove BF16 Tensor Core execution for forward, dX and dW. Report casts, packing and launch overhead separately and included. |
| Fusion | At least 4× fewer backward launches and 3× fewer measured off-chip bytes on a deep elementwise chain. One forward and one reverse pass for a composed activation. One AdamW kernel per tensor or fewer. Reach ≥90% of measured copy bandwidth on streaming work, with useful bytes explicitly defined. |
| Attention | Exact online tiled forward and recomputing backward, with no global score/probability matrix in either direction. ≤2.1× live scratch as sequence length doubles, ≥8× less peak scratch than eager at length 2048. For causal window 64, ≤2.3× time as length doubles past 512. |
| Numerical agreement | FP32 outputs and VJPs within 2e-5 absolute + 2e-4 relative on bounded probes. Compare BF16 with independently rounded operands and FP32 accumulation. Check multiple steps, all weights and moments, finite differences and replay. Explain rounding exceptions with separate evidence. |

## How to run the campaign

1. Measure inference and full training of a residual matrix block, a biased
   MLP with a smooth activation and integer cross-entropy, a CNN and a
   causal decoder. Include square 1024, a rectangular and a ragged case,
   batch one and a throughput batch. Also isolate reductions, optimizer,
   both GEMM gradients, and attention with 64-wide heads. Include warm
   and cold costs separately. Use identical deterministic weights, inputs,
   labels, masks, loss scaling and optimizer equations. Verify equivalent
   outputs, gradients, steps and actual device placement before timing.
2. Count zeroing, loss, reverse propagation, accumulation and optimizer in
   each training step. Time resident data separately from I/O. Synchronize
   immediately before and after each window. Use ≥7 short timed windows
   after warmup and record raw samples, medians, p95, useful throughput,
   peak live memory, versions, flags, threads and variability. Alternate
   runs, investigate outliers, and distinguish eager, compiled and captured
   references. Keep compile time outside steady state. Cap functional
   training runs at a handful of steps. Use no long convergence runs.
3. Start with a utilization sample. Trace representative launches with
   Nsight Systems or platform tools. Use Nsight Compute counters or emitted
   instructions to test the dominant kernel hypothesis. Compare against
   measured same-device compute and bandwidth ceilings. Separate
   launch-bound, transfer-bound, bandwidth-bound and compute-bound cases.
   Do not infer arithmetic saturation from GPU busy percentage.
4. Remove unnecessary gradients and materializations first. Fuse backward
   operations without duplicating gradients at fan-out or tied parameters.
   Try compile-time expressions before a new graph abstraction. Keep a
   dense, independent attention oracle. Probe partial tiles, repeated
   indices, causal boundaries, extreme logits, frozen inputs, shared
   buffers, cache reuse, transpose combinations and nonuniform upstream
   gradients. Verify every fast path and its fallback.
5. For each experiment, save the hypothesis, command, result and next
   decision outside the package. Discard slower or unjustified complexity.
   Rebuild cleanly and rerun the device matrix after changes. Deliver the
   actual code, concise API examples, executable tests, reproducible
   measurements and a candid scorecard. State exactly where the framework
   loses and which measured bottleneck to attack next. Claim leadership
   only for the configurations the evidence supports.

# tinygrad 0.14.0 behavior inventory

The [tracked report](tinygrad-inventory.tsv) has 529 rows. It covers the 251 public names returned by `dir(Tensor)`, 55 callable special methods defined by Tensor or its mixins, 81 selected APIs outside Tensor, 17 concrete scalar dtypes, 16 runtime modules, and 109 scoped local behavior cases. The special methods include construction, in-place and reflected operators, indexing, and Python protocols such as truth testing. Inherited `object` methods are excluded.

The session entries below preserve the device evidence available when the inventory was generated. The [subsequent physical RTX replay](headless-gpu.md#single-device-replay) records the results obtained after restoring headless GPU access.

## Reproduce

Use the v0.14.0 source archive for upstream test IDs and the installed tinygrad 0.14.0 wheel for introspection and oracle execution. The inventory checks the installed Python sources byte for byte against the supplied tree. It reads the test sources without importing their optional dependencies or initializing their devices.

```sh
pin=6f87158d77f66a36d5f8bbe915170b24e2acabe8
source_dir=$(mktemp -d)
curl -fsSL "https://codeload.github.com/tinygrad/tinygrad/tar.gz/$pin" -o "$source_dir/tinygrad.tar.gz"
printf '%s  %s\n' 8d12651b8e06504732d1999503907efd0815161979437bea1ffce0b8a9ce17cb "$source_dir/tinygrad.tar.gz" | sha256sum -c -
tar -xzf "$source_dir/tinygrad.tar.gz" -C "$source_dir"
uv run --script scripts/inventory_tinygrad.py "$source_dir/tinygrad-$pin" --check
uv run --script tests/compare_tinygrad.py --reference-cases
```

Use `--write` after editing the inventory rules. Omit both flags to emit TSV on stdout. Paths and line numbers in the source and upstream test columns refer to the [pinned commit](https://github.com/tinygrad/tinygrad/tree/6f87158d77f66a36d5f8bbe915170b24e2acabe8).

## Read the report

- `milestone` is the first release responsible for the surface or behavior. Each invariant with different dtype or device requirements should get its own behavior row as it is specified. The report already splits empty reshape from general reshape and axis sum from whole-tensor sum.
- `upstream_test` gives an exact test ID or a suite path. The generator validates explicit test IDs and suggests additional candidates from unique test names in the milestone's suites. Review each candidate's assertions, decorators and parameterization before porting it. A dash means a test still needs to be mapped. The report links 350 rows, including 343 with exact test IDs.
- `dtype_scope` and `device_scope` describe scope at the granularity currently known. For runtime and Tensor surface rows, the per-renderer and per-operation entries need expansion. Upstream dynamically filters dtypes by renderer, architecture, and emulation flags. For example, WebGPU has a restricted WGSL dtype set, and the native NV runtime provides the HEVC execution path. CUDA and NV have separate upstream runtime rows even though they can target the same hardware. [Base renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/__init__.py#L82) · [WGSL renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/wgsl.py#L114) · [NV allocator](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/runtime/ops_nv.py#L349)
- `mojo` records an existing entry point where one is known. `local_test` identifies native or oracle coverage. `open` means evidence or behavior is incomplete, `unrun` means there is no run for that backend, and `blocked` means GPU verification was attempted and stopped at device initialization. `native-pass` means the named Mojo assertion passed. `oracle-pass` means the differential comparison against the CPU oracle passed within its tolerances. `compile-pass` means the expected compiler outcome was observed without a runtime assertion. These statuses apply to the scoped local behavior only.

## Named differential fixtures

Both runners load the same tensor inputs. Each row has a `case.input` name, a comma-separated shape, and flattened FP32 values. A dash denotes an empty list. The literals `inf`, `-inf`, and `nan` denote nonfinite values. The native runner emits a tab-separated `case.result` name and JSON payload for each observation. The Python comparator checks record names, shapes, dtypes, and placement exactly, then checks values. The GPU replay compares values with the CPU oracle and independently checks that the Mojo data and gradient buffers are GPU-resident. [Shared fixture inputs](../tests/fixtures/tinygrad.tsv)

```sh
uv run --script tests/compare_tinygrad.py
uv run --script tests/compare_tinygrad.py --gpu
uv run --script tests/compare_tinygrad.py --include-open
pixi run --locked mojo run -I . tests/run_fixtures.mojo tests/fixtures/tinygrad.tsv cpu stored_parameter
```

Storage fixture values compare exactly. The layer and stored-parameter FP32 values allow an absolute tolerance of `1e-6` for backend rounding. SGD retains the original relative tolerance of `1e-5` and absolute tolerance of `1e-6`. Muon and AdamW retain absolute tolerances of `2e-6` for losses and `1e-5` for parameters. Discrete fields use exact comparison.

The named CPU replay rejects 20 negative controls at specific fields. These cover reduction and indexing behavior, gradients and optimizer state, RNG and distributions, deferred reads and updates, captured inputs and custom adjoints, dispatch counts, and stale shard updates. Four more pointwise controls exercise signs and nonfinite values.

## Session 02 evidence

| Case | CPU evidence | RTX evidence |
| --- | --- | --- |
| `layer_relu_backward` | The named loss and all 14 gradient values matched, including shape, dtype, and placement. | Mojo GPU detection blocked the replay. |
| `train_sgd` | Five named loss checkpoints and both final parameter values matched with metadata. | CPU-only baseline |
| `train_muon_adamw` | Six named loss checkpoints and all six final parameter values matched with metadata. | Mojo GPU detection blocked the replay. |
| `axis_sum` | The oracle supplies the kept-dimension sum, seeded gradient, and invalid-axis error. The Mojo runner reports the case as unsupported. | Open |
| `empty_view` | The oracle reshapes the zero-element tensor and rejects a scalar reshape. Mojo rejects the zero dimension during construction. | Open |
| `stored_parameter` | Mojo updates the registered parameter and leaves the stored handle at its original value. Tinygrad updates the stored handle in place. | Open |
| `optim_adamw_state`, `optim_muon_shapes`, `broadcast_backward` | Existing Mojo assertions passed. | Mojo GPU detection blocked the native suite. |

The baseline and negative controls passed on CPU. `--include-open` exited nonzero on the three known behavior gaps. The v0.2 gate is open pending the RTX replay. The inventory still needs individual overload variants, finer dtype and device scopes, and further upstream test and runtime mapping.


## Session 03 storage evidence

| Case | CPU evidence | RTX evidence |
| --- | --- | --- |
| `scalar_roundtrip` | A rank-zero value round-tripped through two singleton axes with the same allocation, shape, dtype, placement and exact value. | Device initialization blocked runtime verification. |
| `empty_view` | A zero-element tensor round-tripped through a new shape and rejected reshape to rank zero because the element counts differ. | Device initialization blocked runtime verification. |
| `transposed_offset_view` | A transposed slice shared storage and matched exact values before and after writes through each handle. | Device initialization blocked runtime verification. |

Native CPU assertions also covered INT32 buffer copies and alias writes, view bounds, singleton strides, empty gradients, and a matrix product with zero inner dimension. Both native test entry points compiled for `sm_120`. The v0.2 and v0.3 release gates remain open pending the RTX run.

The typed buffer underlies the FP32 Tensor API. `Tensor.as_strided` creates an untracked view with nonnegative element strides and an offset relative to the source view. The fixture writes one element through the internal storage API. Tensor assignment and differentiation through strided views remain open.

## Session 04 dtype evidence

The CPU matrix compares concrete, materialized values, shapes, dtypes and placement against tinygrad 0.14.0. It uses exact comparisons for the chosen floating and discrete values.

- All 13 supported dtypes exercise construction, fill, scalar and empty shapes, right-aligned add/subtract/multiply, weak scalar operands, and equal-width bitcasts. The matrix checks 169 cast pairs and 169 promotion pairs, with additional mixed-type arithmetic.
- Boundary cases include INT8, UINT8, INT64 and UINT64 wraparound, floating truncation, FP16/BF16 rounding, FP16 overflow bits, signed zero, and byte splitting and joining. Integer ranges exercise both directions, INT8 limits and invalid bounds. Bitcasts exercise empty rows and reject indivisible rows and scalar width changes.
- The CPU and `sm_120` builds reject FP8 E4M3 at compile time. The pinned CPU and PTX renderers exclude it from native support. This checks a renderer capability and a local diagnostic. FP8 emulation and CUDA renderers that support FP8 still need coverage. [CPU renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/cstyle.py#L300) [PTX renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/ptx.py#L232)

The `sm_120` dtype matrix builds, and device initialization blocks its runtime assertions. Typed tensors stage operations through the host when using GPU buffers. The v0.2 through v0.4 gates remain open. The package version is 0.1.0.

The typed path resolves weak results to concrete defaults at each eager operation. Upstream can defer that resolution across expressions. The typed path copies across dtype-changing bitcasts, canonicalizes bool bytes, and rejects floating values outside its integer conversion range. Deferred weak semantics, raw aliasing across bitcasts, FP8, additional creation APIs such as floating `arange`, `linspace` and `eye`, and backend-dependent extreme casts remain open. The autograd path uses FP32.


## Session 05 movement evidence

| Case | CPU evidence | RTX evidence |
| --- | --- | --- |
| `movement_chain` | Exact FP32 values and shapes at each step of slice → permute → expand → reshape, the weighted gradient through contiguous materialization, and write visibility through the base, the expanded view, and the contiguous copy. Inverse permutations recovered the base alias. | Built for `sm_120`. Driver initialization blocked runtime verification. |
| `movement_padding` | Exact values and weighted gradients through reverse striding, zero padding, and constant padding with cropping. A base write was visible through zero padding and left the realized nonzero fill result unchanged. | Built for `sm_120`. Driver initialization blocked runtime verification. |
| `typed_movement` | Native assertions checked int32 precision, bool reads, invalid bounds, writes through typed views, and an FP32 gradient whose forward input was changed through a typed alias. | Built for `sm_120`. Driver initialization blocked runtime verification. |

The alias fixtures use realized tinygrad tensors. The gradient fixtures differentiate fresh expressions before tinygrad can replace their graphs during realization. Mojograd preserves movement graph edges through eager materialization. The exact tolerances use small integral inputs and weights representable in FP32. Native assertions also cover selection, empty gradients, negative indices, and invalid shapes.

The CPU chain exit case passed. The v0.2 through v0.5 gates remain open pending RTX replay and earlier dtype gaps. Other padding modes, general simplification of composed views for contiguous alias recovery, and bulk or indexed assignment remain open. The open-case replay still fails the seeded axis reduction and stored optimizer-handle cases.

## Session 06 pointwise evidence

| Case | CPU evidence | RTX evidence |
| --- | --- | --- |
| `elementwise` | 82 observations cover arithmetic and rounding, comparisons, masks, bitwise operations, and math functions. Inputs include mixed dtypes and broadcast shapes, reversed and permuted views, empty axes, signed zero, infinities, NaNs, and FP32 exponential subnormal and overflow boundaries. Four invalid inputs were compared with the oracle. | The `sm_120` runner builds. Device initialization blocks runtime verification. |
| `elementwise_backward` | Forward output, weighted scalar loss, and both gradients match through a reversed, permuted operand and a broadcast divisor. A native check verifies that backward uses the saved forward value after a write through a typed alias. | The `sm_120` runner builds. Device initialization blocks runtime verification. |

The CPU comparison requires exact results for discrete values, error categories, classification, signed zeros, and the tested exponential boundary bit patterns. NaNs compare by category. Selected FP32 approximations allow relative tolerance `2e-6` and absolute tolerance `2e-7` for rounding and range reduction differences. The FP64 logarithm and mixed floating power allow `1e-12` relative and absolute tolerance. The FP32 graph fixture allows relative tolerance `5e-6` and absolute tolerance `5e-7` across its compound expression. Negative controls prove that flipping a zero or infinity sign, changing a NaN mask, or substituting a finite value for a NaN fails the comparison.

Typed operators use existing host staging for GPU buffers. The FP32 graph uses native kernels for its covered arithmetic and math. Integer zero divisors, negative integer tensor exponents, and shift counts outside the element width raise local errors. Broad pointwise API coverage, weak or reflected scalar variants, typed autograd, additional dtype combinations, and RTX runtime behavior remain open. The v0.2 through v0.6 gates remain open and the package stays at v0.1.0.


## Session 07 reduction evidence

| Case | CPU evidence against tinygrad 0.14.0 | RTX evidence |
| --- | --- | --- |
| `axis_sum` | Kept negative axis, seeded backward, alternate axis, and invalid-axis rejection. | Builds for `sm_120`. Device initialization blocks runtime verification. |
| `axis_reductions` | Multiple axes on a reversed and permuted view, omitted dimensions and keepdim, an explicit empty axis list, scalar and empty inputs, singleton variance, variance gradients, and gradients split across tied maxima. | Same blocker. |
| `reduction_backward` | Products and gradients for zero, one, and multiple zero factors. The empty product is one. Inclusive sum scans and their seeded gradients match on a reversed and permuted view. | Same blocker. |
| `stable_normalization` | Softmax, log-softmax, and logsumexp for extreme finite logits, infinities, NaNs, and empty reductions. The weighted softmax gradient matches. | Same blocker. |
| `typed_reductions` | Signed and unsigned accumulator promotion, explicit accumulation dtypes, integer product overflow, half-precision roundoff, integer mean, and boolean empty identities. | Same blocker. |
| `scans_ordering` | Cumulative sum, product, min and max, stable ties in sort and top-k, first extrema indices, flattened and empty arg reductions, and rejection of invalid top-k options. | Same blocker. |

Shapes, dtypes, placements, discrete values, and nonfinite categories compare exactly. The mean, variance, standard deviation, and selected gradients allow relative tolerance `2e-6` and absolute tolerance `2e-7`. Stable-normalization values and gradients allow `5e-6` relative and `5e-7` absolute tolerance. The multi-axis logsumexp near 10,000 uses `2e-3` absolute tolerance, about two FP32 ULPs. Native assertions verify repeated seeded backward, seed shape validation, empty gradients, and saved reduction weights after writes through a typed alias.

The FP32 graph reduces and scans on the selected device. Typed reductions, scans, and ordering stage through the host when the tensors use GPU storage. Broader dtype combinations, special-value ordering, scan rounding at long axis lengths, and graph support for cumulative product and extrema, typed ordering gradients, and additional statistical and normalization helpers remain open. The stored optimizer handle is still an open case. The v0.2 through v0.7 gates remain open, and the package version is 0.1.0.

## Session 08 indexing evidence

Five named fixtures compare 39 observations with the pinned CPU oracle. The values in these fixtures compare exactly.

| Fixture | CPU coverage |
| --- | --- |
| `indexed_reads` | Broadcast integer tensors on adjacent and separated axes, negative and invalid entries, empty output, and seeded gradients through a reversed and permuted operand. |
| `gather_mask` | Repeated gather indices, invalid-index zero fill, broadcast boolean masks, explicit padding and truncation, empty selections, and seeded gradients for both reads. |
| `indexed_writes` | Overlapping slice assignment, last-write behavior through a transposed alias, indexed read snapshots, and shape validation before mutation. |
| `scatter_updates` | Overwrite and sum scatter with repeated and invalid destinations, cropping a larger source, base and source gradients, and promoted INT8 accumulation. |
| `concat_split` | Two-input concatenation, mixed typed integers, zero-length splits, remainders, FP32 gradients, and writes through returned slices. |

Native assertions check that backward uses the original gather indices after mutation, even with an expanded input, and that invalid writes to virtual padding preserve the backing values. The comparator rejects an intentionally undercounted gradient at a repeated gather index.

The new indexed operations stage work through the host on GPU storage. The named runner builds for `sm_120`. NVML initialization fails with code 9 before the GPU assertions run. Broader indexing syntax, heterogeneous index tensors in one advanced read, tracked indexed assignment, additional scatter reductions, variadic concatenation, and a wider dtype and numeric-edge matrix remain open. The package version stays at 0.1.0.


## Session 09 linear algebra evidence

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `matmul_vectors` | Dot product to scalar, a vector on either side of a batched matrix, gradients for both inputs, and scalar rejection. |
| `matmul_broadcast` | Odd-sized products with different batch ranks and singleton batch axes. The left operand is reversed and permuted. A nonuniform seed checks both gradients. Invalid batch and contraction sizes are rejected. |
| `matmul_empty` | Zero contraction, empty batch and zero output columns. Both empty gradients and zero gradients for nonempty inputs are checked. |
| `einsum` | Three operands, right-aligned ellipses, a shared operand, a scalar operand, batched diagonals and trace, implicit and explicit output order, seeded gradients and incompatible label sizes. |
| `qr` | Batched full QR through a reversed view, including a zero column. Checks Q orthogonality, R triangularity and reconstruction. |
| `svd` | Batched full and reduced SVD on an odd, wide, permuted view. Checks the descending nonnegative spectrum, orthogonality of U columns and Vt rows, and reconstruction. |

The product and einsum fixtures compare exactly because their intermediates fit in FP32. The factorization comparator checks metadata and computes reconstruction and orthogonality independently from the returned factors using Python FP64 accumulation. Those invariants allow absolute and relative tolerances of `2e-6` for FP32 factor rounding. Singular values allow `2e-5` relative and `2e-6` absolute tolerance for rounding across the two Jacobi implementations. A negative control doubles Q and fails at the first orthogonality entry. Native tests also check saved operands across an alias write, empty outputs with a large batch axis, a rank-one tall SVD, exact empty factors, and rejection of nonfinite or tracked decomposition input.

The FP32 matrix kernel runs on the selected device. Broadcast inputs are materialized for nonempty products. Einsum multiplies aligned operands before reducing and uses host staging for diagonals on GPU storage. QR and SVD compute on the host with FP64 intermediates and return FP32 factors to the original device. SVD treats singular values at or below `1e-15` times the input Frobenius norm as numerically zero. Typed products, explicit accumulation dtypes, decomposition gradients, and broader ill-conditioned and nonfinite behavior remain open. See the [matmul benchmark](../benchmarks/README.md) for timing, memory and GPU replay commands.

The named GPU runner and the MAX comparison benchmark compile for `sm_120`. NVML initialization fails with code 9 before any GPU assertions or timing. The v0.2 through v0.9 gates remain open and the package version stays at 0.1.0.

## Session 10 autograd and mutation evidence

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `stored_parameter` | The formerly open AdamW case checks identity and values through a stored handle and the optimizer's handle. |
| `gradient_seeds` | Explicit scalar and array seeds, rejection of a missing nonscalar seed, unused and duplicate targets, and an untouched accumulated gradient. |
| `gradient_repeated` | Three calls through a shared intermediate. Leaf and intermediate gradient handles remain live through accumulation. Reset separates the old and new gradient handles. |
| `gradient_higher` | Second derivatives of the upstream cubic case, a tied matrix product with a tracked seed, products with and without zeros, and a reversed, padded scan with repeated indexed reads. |
| `detach_assign` | Gradient flow through clone and isolation through detach. Checks detached view writes, independent clone values, self-assignment and broadcast leaf assignment. |
| `tied_parameter` | Three AdamW steps using the same matrix in both product operands. Checks output, loss, both gradients, weight values, and parameter and gradient identity after each update. A fresh backward pass on the old loss matches its original gradients exactly in Mojo. The oracle captures the gradients before each update. |

Discrete observations and the integer-valued derivatives compare exactly. The product derivatives allow relative tolerance `2e-6` and absolute tolerance `2e-7` for reciprocal rounding. The tied training case allows `2e-6` relative tolerance and `2e-6` absolute tolerance for values and losses, with `1e-5` absolute tolerance for gradients that combine rounded terms. The oracle materializes deviceless constant gradients on the target's device for comparison. Native assertions also exercise writes through a strided tracked leaf and first and second derivatives after writes to unary outputs through detached aliases.

The named runner builds for `sm_120`. NVML initialization fails with code 9 before any GPU assertion. Typed autograd, mutation through tracked expressions and indexed views, differentiation of accumulated `grad_tensor()` values, and implicit recording for untracked inputs remain open. The v0.2 through v0.10 gates remain open and the package stays at 0.1.0.


## Session 11 randomness and dropout evidence

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `random_streams` | Exact Threefry uniform sequences in FP16, BF16, FP32, and FP64. Checks two published consecutive FP32 draws, reseeding, a negative seed, packed odd-length draws, scalar and empty shapes, device registration order, independent counters, and carry into the high counter word. The second stream is exercised with another CPU device in tinygrad and through the Mojo counter before GPU allocation. |
| `random_initializers` | FP32 bounded uniform, scaled uniform, Glorot, and both Kaiming variants. Also checks Box–Muller samples, normal-like generation, zero deviation, signed integer bounds, permutations, and subsequent stream position. |
| `random_sampling` | Exact INT32 indices for batched FP32 weight views with and without replacement, including zero weights, a single draw, a full permutation, and subsequent stream position. |
| `random_dropout` | Eval and zero-probability identity, all-drop, invalid probability, and seeded gradients from two earlier forwards through a permuted input. A high non-binary probability checks the rounding of inverted dropout scaling. |
| `random_distributions` | Independently checks 16,384 draws per distribution on both implementations. Uniform moments and quartile counts, normal moments and tail counts, integer and categorical frequencies, and dropout's zero rate, retained scale, and mean have deterministic acceptance intervals. |

The CPU comparator rejects a reused RNG counter and a biased uniform distribution. Native checks include invalid bounds and shapes that preserve the stream and gradients through masked nonfinite inputs and seeds. Initializer and Box–Muller fixtures allow floating-point rounding differences. Stream sequences and sampled indices compare exactly at the tested seeds and shapes.

Each RNG instance owns its state. Tensor dropout uses an explicit training flag and preserves its forward mask for backward. Generation and weighted sampling run on the host, with results uploaded for GPU consumers. The named runner builds for `sm_120`. Runtime verification stops at NVML initialization with code 9. Wider integer and sampling dtypes, broader numeric and invalid-weight behavior, public stateless bit generation, and other device streams remain open. The v0.2 through v0.11 release gates remain open and the package version stays at 0.1.0.

## Session 12 spatial operation evidence

| Fixture | CPU oracle observations |
| --- | --- |
| `spatial_convolution` | Grouped correlation on a reversed input view with dilation, an odd input extent, asymmetric padding, and a crop. Compares outputs and seeded input, weight, and bias gradients. Native assertions replay the gradients after writes through detached aliases. |
| `spatial_transposed` | Grouped transposed convolution with anisotropic stride and dilation, asymmetric and output padding, and seeded input, weight, and bias gradients. |
| `spatial_rank` | Padded 3D and strided 1D convolution, seeded volume gradients, and a mixed second derivative through the 1D convolution. |
| `spatial_pooling` | Max ties and indices, ceil-mode partial windows and discarded trailing starts, dilated windows, and average pooling with and without padding in the divisor. Checks all-padding values and indices, duplicate indices in unpooling, inferred and explicit unpool shapes, and seeded gradients. |
| `spatial_interpolation` | Linear with and without corner alignment, nearest, and nearest-exact through a permuted input. Checks seeded gradients, an empty output, a one-element output, and the pinned singleton aligned-corner NaN. |

The 43 observations compare shape, dtype, placement, and values or error outcomes. Convolution and nearest interpolation use exact comparison on the chosen values. Average pooling and bilinear interpolation allow small FP32 rounding differences from division and repeated gradient contributions. Two negative controls substitute the wrong pooling divisor and change a transposed convolution weight gradient.

Convolution lowers window gathers to batched matrix products. Pooling and interpolation compose the same gather adjoint with reductions and pointwise arithmetic. The GPU path builds with `--target-accelerator sm_120`, and execution stops at NVML initialization with code 9. Window and adjoint metadata are prepared on the host. Unpooling also reads its indices on the host to prepare its scatter. FP32 spatial behavior has scoped CPU evidence. Typed and explicit-accumulation convolution, broader edge cases, and runtime GPU verification remain open. The v0.12 gate remains open.

## Session 13 layer and offline training evidence

The fixed classifier uses three UINT8 images and labels, convolution, BatchNorm, ReLU, average pooling, and a linear head. The oracle compares logits, cross entropy, six parameter gradients, and both running statistics after each of two SGD steps. It also compares all six final parameters, the eval logits and loss, the unchanged running state, and the batch counter. The Mojo fixture holds the running-state and parameter handles across updates. The comparator rejects a deliberately stale running variance.

| Case | CPU contract |
| --- | --- |
| `normalization_layers` | Multi-axis LayerNorm, GroupNorm, RMSNorm, stateless BatchNorm in eval, and seeded input gradients. |
| `spatial_layers` | Grouped forward and transposed layers, seeded initialization, output padding, LayerNorm2d, InstanceNorm, and three gradients. Same padding with anisotropic dilation follows the pinned axis ordering. |
| `sequence_layers` | Repeated and out-of-range embeddings, two LSTM steps with implicit and explicit state, and all five parameter gradients. |
| `attention_layer` | Rectangular grouped-query attention with causal, boolean and additive masks, training dropout, and query, key and value gradients. |
| `categorical_losses` | Dense and integer cross entropy with label smoothing, sparse ignored labels, weighted NLL, probability BCE, and positive-weighted BCE with logits. |
| `offline_records` | Exact CIFAR byte layout and labels against the pinned dataset parser with local records. Native assertions reject truncated IDX and CIFAR inputs. |

The seven new cases passed 82 CPU observations. The fixture runner built for `sm_120` and stopped at NVML initialization with code 9. The layer graph uses FP32. Index and boolean mask preparation reads the corresponding buffers on the host. Dataset readers open local uncompressed files. Typed layer graphs, compressed downloads, and broader numeric and malformed-input coverage remain open.

## v0.14 optimizer evidence

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `optimizer_groups` | Three steps of classic and popular Nesterov SGD, LARS, LAMB, Adam and AdamW. Compares parameter updates, velocities, moments, beta powers, deduplicated member order, a parameter shared across groups and an unchanged untracked buffer. Covers a learning-rate change, explicit zero gradients, missing-gradient rejection, an eval-mode step error and gradient retention and clearing. |
| `optimizer_muon` | Three updates of a vector, spatial weight and empty tail dimensions with a four-term polynomial and Nesterov disabled. Covers normalization with zero iterations, disabled orthogonalization and momentum, scalar rejection when orthogonalizing, and rejection of packed mode. The native training test also checks rectangular matrices with default Muon options. |
| `optimizer_fused` | Three updates of differently shaped parameters with packed LARS and LAMB. Checks a shared trust ratio, parameter identity and the single packed state buffer for each state kind. |
| `train_muon_adamw` and `offline_classifier` | The ReLU example steps grouped Muon and AdamW through the original parameter handles. The offline classifier steps SGD through its stored convolution, normalization and linear parameters, retaining the prior logits, gradients, and running-statistics checks. |

Optimizer tensor observations use relative tolerance `3e-6` and absolute tolerance `8e-7` for FP32 operations such as norm reductions and bias correction. Shape, dtype, placement, group membership, and error outcomes are exact. A negative control replays a stale AdamW first moment. The native suite separately checks scalar AdamW and all-empty packed SGD.

The three new cases passed 124 CPU observations. The named fixture runner built for `sm_120`. NVML initialization failed with code 9 before the GPU assertions ran.

The eager optimizer API uses FP32 trainable leaves on one device per optimizer. Mojo checks missing gradients for the whole group before applying any member update. Shape validation for Muon happens at registration. Multi-tensor packing stages values through the host for GPU inputs. Typed and offloaded optimizer state, deferred scheduling, and broader option and numeric-edge cases remain open. The v0.2 through v0.14 gates remain open and the package version stays at 0.1.0.

## Session 15 checkpoint evidence

Run `uv run --script tests/compare_checkpoint.py` for CPU or add `--gpu` for the RTX replay. The fixtures use the pinned tinygrad writer and reader and generate their files locally.

| Fixture | CPU coverage |
| --- | --- |
| `safetensors_exchange` | Exact payloads for all 13 supported concrete dtypes, including signed zero and NaN payloads. Also checks Unicode metadata and names, a scalar, an empty shape, a noncontiguous offset view, malformed headers and atomic replacement. |
| `file_tensor_regions` | Read a little-endian INT32 region at a nonzero offset, compare a sliced transpose after materialization, and reject a region outside the file. |
| `model_state_load` | Replay the tagged Conv2d and BatchNorm state-load cases with deterministic data. Check live parameter identity, length-one to scalar INT64 count restore, strict and partial loading, and rejection before mutation. |
| `checkpoint_resume` | Compare the second update of a linear layer with BatchNorm and dropout, trained by grouped AdamW and Muon. Compare 21 saved tensors, including model and optimizer buffers, rates, predictions, loss, gradients and the next RNG draw. Mojo's resumed and uninterrupted runs match byte for byte. Each runtime also resumes the other's checkpoint. |

The cross-runtime training comparison uses relative tolerance `3e-5` and absolute tolerance `3e-6` for FP32 arithmetic. RNG draws, learning rates, integer state, shapes and dtypes compare exactly. The pinned writer attempts to allocate a zero-byte DISK buffer, so the exchange test adds a valid empty entry to its generated header and tests both readers against it.

State discovery is explicit in Mojo and parameter discovery selects tracked FP32 leaves. Checkpoint restore uses the caller's model, optimizer configuration and data position. Raw file regions are read only. GPU archives stage bytes through host memory. Writable and mapped DISK storage, FP8 safetensors, broader state discovery, and other archive and array interchange formats remain open.

The checkpoint runner compiled for `sm_120`. NVML initialization returned code 9 before the GPU assertions, so the RTX replay and the v0.15 gate remain open.

## Session 16 deferred realization evidence

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `deferred_realization` | Two reductions share a matmul, broadcast and ReLU result built from a reversed input view. Native assertions check metadata before execution, input lifetime across scopes, cache identity, and isolation from mutations of an exported eager tensor. The outputs also match the eager Mojo path exactly. |
| `deferred_assignment` | Read before and between two pending writes, realize the newest version first, and compare both earlier reads. Check two-buffer cross-assignment, repeated realization, and invalid assignment without changing the pending version. |
| `deferred_views` | Overlapping writes through a transposed slice, an independent contiguous snapshot, assignment through a second view, expansion, and an empty view reduced to a scalar. |

The three fixtures compare 17 FP32 observations exactly, including shape, dtype and placement. A negative control replaces an earlier read with the latest write. Run the focused native fixture with:

```sh
pixi run --locked mojo run -I . tests/run_fixtures.mojo tests/fixtures/tinygrad.tsv cpu \
    deferred_realization deferred_assignment deferred_views
```

`DeferredTensor` owns a versioned graph. Assignment preserves handle and view visibility by replacing the current version. Expressions that captured earlier versions keep them alive until their consumers have run. Strided GPU writes use host staging.

The named runner built for `sm_120`. NVML initialization returned code 9 before any GPU assertion. The v0.16 gate remains open pending RTX runtime verification.

## Scheduled FP32 training and fusion

| Fixture | CPU coverage against tinygrad 0.14.0 |
| --- | --- |
| `deferred_fusion` | Subtraction with the fused operand on the right, eager fallback, later realization of an inlined intermediate, and two outputs sharing a materialized producer. |
| `deferred_training` | The logits, loss, parameter gradients and plain SGD updates of a matmul and ReLU layer with broadcast bias. Native assertions compare with eager Mojo and check old parameter reads, repeated realization and invalid gradient shapes. |
| `deferred_adjoint` | Seeded adjoints for batched vector-matrix products through a reversed view and reciprocal. Native differentiation starts after forward realization and also covers a disconnected target. |

The CPU chain materialized one expression with fusion enabled and three with fusion disabled. The training fixture materialized 18 expressions, including three fused regions containing seven operations. The 13 tensor observations matched the pinned CPU oracle exactly. The GPU runner checks one versus three pointwise kernel enqueues, transfer counts and peak live allocation bytes, and reports the corresponding counters for a full step.

```sh
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/run_fixtures.mojo -o /tmp/mojograd-fixtures-gpu
/tmp/mojograd-fixtures-gpu tests/fixtures/tinygrad.tsv gpu deferred_fusion deferred_training deferred_adjoint
```

GPU runtime evidence is pending because NVML initialization returned code 9. The v0.17 gate remains open. The scheduler handles linear regions of up to three pointwise operations, first-order FP32 differentiation and plain SGD. General fusion, stateful deferred optimizers, typed graphs and higher derivatives remain open.

## Session 18 capture evidence

| Case | CPU evidence |
| --- | --- |
| `jit_replay` | A three-operation pointwise function replays with fresh dense buffers and a reversed view. One plan serves all three calls. Reset forces a second plan. The oracle rejects substituting the first result for the fresh-buffer result. |
| `jit_symbolic` | Both matmul operands bind the same inner extent. Calls at 2, 4, 3, and 2 match tinygrad exactly, with cumulative native plan counts of 1, 2, 3, and 3. Native assertions reject invalid bounds, rank, fixed extents, and inconsistent bindings without changing the plan count. |
| `jit_training` | Three successive captured SGD steps match tinygrad's losses, gradients and weights. Old results survive subsequent writes. After reset, replay also rebinds a different weight buffer with the same shape. Native assertions reject duplicate or partial state slots, writes to read-only inputs and reads of capture arguments during recording. |

```sh
uv run --script tests/compare_tinygrad.py --include-open
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/run_fixtures.mojo -o /tmp/mojograd-fixtures-gpu
/tmp/mojograd-fixtures-gpu tests/fixtures/tinygrad.tsv gpu deferred_fusion deferred_training deferred_adjoint jit_replay jit_symbolic jit_training
```

The `sm_120` runner built and passed all 61 named fixtures in CPU mode. NVML initialization returned code 9 before any GPU assertion. The v0.18 gate remains open and the package version stays at 0.1.0.

The counter measures native schedule construction. The symbolic oracle exercises tinygrad's runtime shape bindings, while native capture specializes by concrete shape. The native builder accepts FP32 deferred expressions on one stream and explicit state slots. General symbolic expressions, kernels that replay across shape changes, differentiation through the function boundary, and native device graph capture remain open.

## Session 19 custom kernel and inspection evidence

| Fixture | CPU comparison with tinygrad 0.14.0 |
| --- | --- |
| `custom_gemm` | Native FP32 GEMM and both seeded adjoints, plus fresh-buffer and reversed-view replay through one capture plan. Eager backward uses the saved forward inputs after assignment. Native checks reject a wrong forward or adjoint shape. |
| `custom_inspection` | Two named custom operations remain pending during inspection. The schedule and host ranges follow dependency order through a reshape. Both dispatches execute once and reuse executes zero. Native checks also cover view indexing and fused versus unfused dispatch groups. |
| `variable_binding` | Bind and unbind a signed integer, reject values outside the bounds or incompatible with the required multiple, materialize explicit FP32 and wide INT64 scalars, and replay different scalar values through one capture plan. |

The custom scheduling fixture maps tinygrad's `GlobalCounters.kernel_count`
to Mojo dispatch counts for a graph whose two custom operations each launch
one kernel. The host ranges map to tinygrad's `cpu_profile` ranges around the
same two calls. Only range names and counts compare across runtimes.
Mojo records host-clock durations and provides per-stream GPU counter
snapshots. A dispatch in other graphs can enqueue several device kernels.

```sh
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/run_fixtures.mojo -o /tmp/mojograd-fixtures-gpu
/tmp/mojograd-fixtures-gpu tests/fixtures/tinygrad.tsv gpu custom_gemm custom_inspection variable_binding
```

The v0.19 gate remains open pending GPU execution and broader UOp coverage.
The native API covers one FP32 output per custom operation and first-order
deferred adjoints. Mutable UOp construction and rewrites, symbolic
expressions and weak scalar semantics, multi-output kernels, device traces
and global operation and traffic estimates remain open.

## Session 20 transfer and sharding evidence

| Fixture | CPU comparison with tinygrad 0.14.0 |
| --- | --- |
| `device_transfer` | Exact strided FP32 round-trip and adjoint, same-placement identity, wide INT64 values, and scalar and empty shapes. The reference transfers between `CPU` and `CPU:1`. |
| `deferred_multi_device` | Exact shared-producer output, loss and three gradients, including the zero for an unused target. Mojo checks joint realization and reuse. |
| `sharded_collectives` | Exact gather, sum replicas and adjoint. The pinned API rejects implicit uneven shards. Mojo also checks explicit empty shards. The pinned logical-CPU sharded adjoint leaves `_device_num` unbound, so its gradient reference uses equivalent rank-local slices and copies. |
| `sharded_training` | Two AdamW updates on uneven columns of sizes 1 and 2. Each step compares logits, loss, input and weight gradients, weights and both moments against dense Mojo and tinygrad. The tolerance is `2e-6` relative and absolute for FP32 accumulation and update rounding. |

The CPU Mojo runner uses two logical ranks on one CPU. The single-GPU
replay uses CPU for the second rank. The two-GPU replay uses ordinals 0 and 1
and checks placement, copy counters and the independence of a completed
transfer from subsequent writes to its source.

```sh
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/run_fixtures.mojo -o /tmp/mojograd-fixtures-gpu
/tmp/mojograd-fixtures-gpu tests/fixtures/tinygrad.tsv multi-gpu device_transfer deferred_multi_device sharded_collectives sharded_training
uv run --script tests/compare_tinygrad.py --multi-gpu
```

The `sm_120` runner built and passed all four new fixtures in CPU mode. NVML
initialization returned code 9 before any device assertion, so the two-device
runtime gate remains open. Cross-stream copies stage through the host. The
current collectives cover gather and first-rank sum all-reduce. Peer-to-peer
transfers, ring collectives, general sharded operators, and TinyJit calls with
inputs and outputs on multiple devices remain open.


## Session 21 model interchange evidence

| Fixture | CPU comparison with tinygrad 0.14.0 |
| --- | --- |
| `onnx_fp32_inference` | Opset 18 with 12 standard FP32 operators, raw and packed initializers, an external initializer at a nonzero file offset, symbolic batch sizes and five named outputs. The 34 values use relative tolerance `3e-5` and absolute tolerance `2e-6`. Native checks cover output independence, shape errors and 12 rejected models. |
| `gguf_archive` | A v2/v3 split archive with 64-byte and 32-byte alignments, Unicode and typed metadata, and exact shape, dtype and bytes for eight native dtypes. Native checks cover 13 malformed files and repeatable reads. |
| `gguf_dequantization` | Four blocks per encoding across eleven encodings. Output comparison checks exact bytes, including signed zero and the Q1_0 FP16 result. |
| `gguf_tokenizer_ascii` | Exact token IDs for the model prompt and four other prompts with whitespace, punctuation, contractions and special tokens. Native checks cover decoded bytes and beginning and stop IDs. |
| `gguf_cached_logits` | Two-layer Llama, Qwen2 and Qwen3 with mixed native and quantized weights. For each model, compare six 265-value FP32 arrays covering prefill, two cached decode steps, full-prompt recomputation and cache reset. Use relative tolerance `2e-4` and absolute tolerance `2e-5`. |

The GGUF inference oracle sets `HALF=1` and calls tinygrad's
`Transformer.from_gguf` with `realize=True` so the CPU reference actually
rounds loaded weights before inference. It reads logits from the packaged
model immediately before sampling. Use the pinned source tree from the
reproduction instructions for the LLM kernels package, which the 0.14.0
wheel omits.

```sh
uv run --script tests/compare_onnx.py
PYTHONPATH="$source_dir/tinygrad-$pin" uv run --script tests/compare_gguf.py
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/test_onnx.mojo -o /tmp/mojograd-onnx
pixi run --locked mojo build -I . --target-accelerator sm_120 tests/test_gguf.mojo -o /tmp/mojograd-gguf
uv run --script tests/compare_onnx.py --runner /tmp/mojograd-onnx --gpu
PYTHONPATH="$source_dir/tinygrad-$pin" uv run --script tests/compare_gguf.py --runner /tmp/mojograd-gguf --gpu
```

Both `sm_120` binaries passed the CPU comparison. NVML initialization
returned code 9 before either GPU run could reach a device assertion.
The v0.21 gate remains open. Torch checkpoints, richer ONNX operators and
dtypes, IQ2_S, IQ3_S and IQ3_XXS, Unicode prompt tokenization, compressed
weight execution, and packaged sampling, templates and serving still
need coverage. The decoder caches one sequence and stages FP16 rounding
through the host on the GPU path.

## Session 22 runtime evidence

The runtime probe compares 131 FP32 results, five INT32 values including two
outside the exact FP32 range, two bool values and one dispatch count against
tinygrad 0.14.0. The GPU path checks physical placement, backend identity,
copy independence, host and device copy counters, launch counters, live
bytes, and readback after synchronization. The DISK probe compares the
complete bytes of four files, including a staged file-to-file copy and
an FP16 update through a nested view beyond the first page. Native
assertions cover empty regions, bounds, read-only access, noncontiguous
shrink rejection and unchanged data after a failed creation.

| Pinned runtime | Evidence in this checkout | Remaining runtime work |
| --- | --- | --- |
| CPU | Native execution and typed copies agree with the pinned CPU and PYTHON backends. The CPU FP64 probe keeps 16,777,217 exact through materialization and later base mutation. | Broader per-operation and renderer coverage. |
| CUDA | The RTX 5090 is visible on PCI. The `sm_120` probe built and passed on CPU. MAX stopped at NVML code 9. Tinygrad CUDA stopped at CUDA error 100. | Run the probe and prerequisite suites on an RTX host with a working driver. |
| NV | Tinygrad found no native NV interface. | Run HCQ queue, synchronization, device graph and HEVC cases on working NVIDIA hardware. MAX CUDA covers a subset of these contracts. |
| HIP | The `gfx942` runtime probe and named runner built. MAX could not load `libamdhip64.so`, and tinygrad could not load HIP. | Run resident allocation, copies and launches on an MI300-class ROCm runner. |
| AMD | Tinygrad found no usable AMD interface. The MAX path has the HIP build evidence above. | Run native AMD HCQ queue and synchronization cases on the AMD host. |
| METAL | The runtime probe and all named fixtures emitted Apple M4 AIR on Linux. The full build initially failed on FP64 kernel arguments. Mojo now preserves CPU FP64 and rejects Metal FP64 placement, matching the pinned renderer exclusion. | Use Apple Silicon to link and run the binaries, verify FP64 rejection and cover command-buffer and shared-storage behavior. |
| CL | Tinygrad initialization returned OpenCL error -1001. | Port OpenCL and exercise unaligned copies and queue completion on a host with a working ICD. |
| QCOM | No physical verification here. | Port QCOM and run cache-flush and command-queue tests on an Adreno host. |
| DSP | Tinygrad `MOCKDSP=1` matched the CPU copy and execution observations. | Port DSP and verify FastRPC and allocation on a Qualcomm runner. |
| WEBGPU | Tinygrad could not load its WebGPU library. | Port WGSL execution and verify buffer dtype limits and queue completion on a WebGPU runner. |
| DISK | Native mapped allocation, view aliases, bitcasts and writeback passed against the pinned oracle on Linux with UINT8, INT32 and FP16. | GPU transfer, macOS runtime, shared-memory paths, block devices and io_uring copyout. |
| NPY | Tinygrad's NumPy export test passed. An explicit NPY-backed INT32 view saw a NumPy array mutation, and its CPU copy retained the original values. | Native NumPy borrowing and interoperability. |
| NULL | Tinygrad scheduled one dispatch for add followed by ReLU and rejected copyout. Mojo twice inspected one pending fused group without running it. | No-op execution, compiler emulation and graph replay. |
| PYTHON | The tinygrad interpreter produced the same FP32, INT32 and bool results as Mojo and tinygrad on CPU. | Native interpreted graph execution and renderer emulation. |
| TINYFS | The pinned single-chunk and multichunk roundtrips passed against the upstream loopback server. | Native TINYFS transport and store/load. |
| RDMA | Tinygrad found no usable RDMA interface. The pinned cross-peer test skipped because HCQ was unavailable. | Native peer transport and synchronization on matching GPUs and RDMA NICs. |

The executable builds used Mojo 1.2.0 and MAX Core 26.7.0 from the
Linux lockfile. Select the compiler target for the physical accelerator.
Pass `--gpu-api` to require the named MAX API and prevent a CPU run from
counting as GPU evidence. Select each applicable tinygrad backend with
`--oracle-device`. Run the probe separately for backends that
share a machine, such as CUDA and NV.

```sh
uv run --script tests/compare_runtime.py

pixi run --locked mojo build -I . --target-accelerator sm_120 tests/test_runtime.mojo -o /tmp/runtime-cuda
uv run --script tests/compare_runtime.py --runner /tmp/runtime-cuda --gpu-api cuda --oracle-device CUDA

pixi run --locked mojo build -I . --target-accelerator gfx942 tests/test_runtime.mojo -o /tmp/runtime-hip
uv run --script tests/compare_runtime.py --runner /tmp/runtime-hip --gpu-api hip --oracle-device HIP

# Linux cross-build for Metal code generation
pixi run --locked mojo build -I . --target-accelerator apple-m4 --emit air tests/run_fixtures.mojo -o /tmp/fixtures-metal.air

# Apple Silicon with the matching Mojo and MAX toolchain
mojo build -I . --target-accelerator apple-m4 tests/test_runtime.mojo -o /tmp/runtime-metal
uv run --script tests/compare_runtime.py --runner /tmp/runtime-metal --gpu-api metal --oracle-device METAL
```

The pinned source tree and NumPy are needed for the upstream test modules
below. The pinned RDMA test selects ordinal 7 on the default HCQ backend
and requires it to be in a different peer group from ordinal 0. [Cross-peer RDMA test](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/test/device/test_hcq.py#L632)

```sh
PYTHONPATH="$source_dir/tinygrad-$pin" DEV=CPU python -m unittest -v \
    test.unit.test_disk_tensor.TestDiskTensor.test_assign_with_bitcast \
    test.unit.test_disk_tensor.TestDiskTensor.test_assign_to_bitcast_view \
    test.unit.test_disk_tensor.TestDiskTensor.test_disk_to_disk_copy \
    test.unit.test_disk_tensor.TestDiskTensor.test_copy_from_disk_offset \
    test.unit.test_disk_tensor.TestPathTensor.test_path_tensor_empty_file \
    test.backend.test_to_numpy.TestToNumpy.test_numpy_is_numpy \
    test.unit.test_tinyfs.TestTinyFS.test_roundtrip_uint8 \
    test.unit.test_tinyfs.TestTinyFS.test_roundtrip_multichunk_uint8
PYTHONPATH="$source_dir/tinygrad-$pin" MOCKDSP=1 uv run --script tests/compare_runtime.py --oracle-device DSP
```

The v0.22 gate remains open. The package version stays at 0.1.0.

## Session 23 API evidence

| Fixture | CPU observations | Contract |
| --- | ---: | --- |
| `tensor_metadata` | 8 | Logical rank, axes, element count and byte size on scalar, empty and broadcast views. A native assertion rejects byte counts beyond `Int.MAX`. |
| `tensor_creation` | 13 | Typed `linspace` and `eye` cover empty and singleton results, ascending and descending intervals, integer truncation, rectangular matrices and invalid arguments. FP32 interpolation allows `1e-7` relative and `1e-6` absolute tolerance. |
| `tensor_hashing` | 17 | Exact SHA3-224, SHA3-256 and SHAKE128 bytes at absorption boundaries, a custom domain, reversed rows and a two-chunk TINYFS tree digest. |

The byte hashing fixture compares the standard and custom-domain reference
vectors with tinygrad 0.14.0. It uses Python `hashlib` for the preset
boundary sweep and empty messages, and cross-checks the tree vectors
with the pinned TINYFS `hash_file` helper. The native path returns
valid digests for empty rows and a correctly shaped empty batch. The
pinned CPU renderer hit a graph rewrite limit on empty messages and
raised a division error for an empty batch. Hashing uses CPU execution
with host staging for device inputs. Symbolic hashing, native device
hashing and the TINYFS storage runtime remain open.

The report has 268 rows with both a Mojo entry point and a local test,
up from 113. Of the remaining 261 rows, 197 lack a Mojo entry point.
The existing pointwise, reduction, dtype, layer, optimizer, checkpoint,
model and graph fixtures now link from the corresponding surface rows.
Each link identifies a tested subset. The 109 scoped contracts have
104 CPU oracle passes, four native passes and one compile-only pass.
The 420 remaining rows are open on CPU.

The `sm_120` and `gfx942` fixture binaries reproduced all three new
fixtures in CPU mode. The NVIDIA single- and two-device runs stopped
at NVML initialization with code 9. The AMD run stopped at the missing
`libamdhip64.so`. The full fixture runner emitted Apple M4 AIR on
Linux. Physical Metal execution remains open.

The offline classifier and Llama inference replay both pass from
fresh locked Mojo/MAX and tinygrad environments. The CPU report records
process timings, peak resident memory and build costs. The v0.23 gate
remains open pending inventory closure and target hardware evidence.
[Reproduction and performance results](../benchmarks/README.md#offline-classifier-and-gguf-transformer-on-cpu)

## Session 24 candidate replay

The candidate report records the differential fixtures by result dtype, exact
upstream test outcomes, checkpoint exchange and the remaining device gates.
[v0.24 replay report](release-candidate/README.md)

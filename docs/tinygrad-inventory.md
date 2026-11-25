# tinygrad 0.14.0 behavior inventory

The [tracked report](tinygrad-inventory.tsv) has 425 rows. It covers the 251 public names returned by `dir(Tensor)`, 55 callable special methods defined by Tensor or its mixins, 77 selected APIs outside Tensor, 17 concrete scalar dtypes, 16 runtime modules, and nine scoped local behavior cases. The special methods include construction, in-place and reflected operators, indexing, and Python protocols such as truth testing. Inherited `object` methods are excluded.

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
- `upstream_test` gives an exact test ID or a suite path. The generator validates explicit test IDs and suggests additional candidates from unique test names in the milestone's suites. Review each candidate's assertions, decorators and parameterization before porting it. A dash means a test still needs to be mapped. This first pass links 248 rows, including 241 with exact test IDs.
- `dtype_scope` and `device_scope` describe scope at the granularity currently known. For runtime and Tensor surface rows, the per-renderer and per-operation entries need expansion. Upstream dynamically filters dtypes by renderer, architecture, and emulation flags. For example, WebGPU has a restricted WGSL dtype set, and the native NV runtime provides the HEVC execution path. CUDA and NV have separate upstream runtime rows even though they can target the same hardware. [Base renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/__init__.py#L82) · [WGSL renderer](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/renderer/wgsl.py#L114) · [NV allocator](https://github.com/tinygrad/tinygrad/blob/6f87158d77f66a36d5f8bbe915170b24e2acabe8/tinygrad/runtime/ops_nv.py#L349)
- `mojo` records an existing entry point where one is known. `local_test` identifies native or oracle coverage. `open` means evidence or behavior is incomplete, `unrun` means there is no run for that backend, and `blocked` means GPU verification was attempted and stopped at device initialization. `native-pass` means the named Mojo assertion passed. `oracle-pass` means the existing training comparison against the CPU oracle passed within its tolerances. These statuses apply to the scoped local behavior only.

## Session 01 evidence

| Case | CPU evidence | RTX evidence |
| --- | --- | --- |
| `layer_relu_backward` | Native assertions and the oracle independently produced loss 15.078125 and identical input, weight and bias gradients. | GPU initialization blocked. |
| `axis_sum` | Oracle produced shape `[2, 1]`, values `[6, 15]`, seeded gradients, and an out-of-bounds axis error. Mojo supports whole-tensor sum. | Open |
| `empty_view` | Oracle reshaped `[3, 2, 0]` to `[7, 0]` and rejected a scalar reshape. The native test confirms Mojo currently rejects an empty dimension. | Open |
| `stored_parameter` | Oracle showed AdamW updating the tensor behind the stored handle. Mojo installs a fresh leaf after a step. | Open |
| `train_sgd` | Five loss checkpoints and both final parameters matched. | CPU-only example |
| `train_muon_adamw` | Six loss checkpoints and all six final parameter values matched. | GPU initialization blocked. |
| `optim_adamw_state`, `optim_muon_shapes`, `broadcast_backward` | Existing Mojo assertions passed. | GPU initialization blocked. |

The v0.2 gate still needs named fixture exchange with a Mojo runner, comparison failures for intentionally incorrect axis, dtype and gradient results, and a completed RTX replay. The three known gaps have CPU oracle observations ready for that runner. The report also needs further behavior and fixture rows for individual overload variants, the dtype-by-operation/device matrix, and remaining upstream tests and runtime contracts.

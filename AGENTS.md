# mojograd

## tinygrad is the oracle, at HEAD

Parity, fixtures, the behavior inventory and benchmarks all compare against **tinygrad HEAD**: the git checkout in `tinygrad/` (cloned from github.com/tinygrad/tinygrad, gitignored here).

- Before parity work, bring it to HEAD: `git -C tinygrad pull --ff-only`. Then rerun the parity runners and fix whatever drifted.
- Track HEAD in everything you add: depend on plain `tinygrad`, with the oracle scripts' `[tool.uv.sources]` entry pointing at `../tinygrad`. Reports may record the commit they ran against (`git -C tinygrad rev-parse HEAD`) as provenance. A tinygrad commit, tag, version string or archive hash written in as a requirement is a pin; replace any you find.
- Answer tinygrad questions from the source on disk (`tinygrad/tinygrad/`, its `test/`, `extra/`, `examples/`) rather than from memory or the web.

Running it:

- Oracle scripts run with `uv run --script <script>`, which installs the checkout as an editable package. Each script refuses to run if tinygrad is loaded from anywhere else.
- For tinygrad's own tests and experiments, the checkout has its own uv env: in `tinygrad/`, `uv sync --python 3.13 --extra testing_minimal`, then `uv run --no-sync python -m pytest test/... -n12`.
- Set the device. Unset, tinygrad picks the GPU and calls `nvcc`, which this machine lacks: use `DEV=CPU`, or `DEV=CUDA:PTX` for the RTX 5090.

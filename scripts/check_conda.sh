#!/usr/bin/env bash
# Run from the repository root after conda-build. Pass gpu to require both devices.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
version=$(awk -F'"' '/^version = / {print $2}' pixi.toml)
cat >"$tmp/pixi.toml" <<TOML
[workspace]
name = "classifier"
channels = ["file://$PWD/build/conda", "https://conda.modular.com/max", "conda-forge"]
platforms = ["linux-64"]

[dependencies]
micromojo = "==$version"
mojo = "==1.3.0"
TOML
awk '/^```mojo$/ {code=1; next} /^```$/ && code {exit} code' README.md >"$tmp/demo.mojo"
cd "$tmp"
pixi install
pixi run --locked mojo run --target-accelerator=none demo.mojo | tee cpu.txt
if [[ ${1:-} == gpu ]]; then
    sed 's/var device = Device()/var device = Device.gpu()/' demo.mojo >gpu.mojo
    pixi run --locked mojo run gpu.mojo | tee gpu.txt
fi
python3 - <<'PY'
import ast
import math
from pathlib import Path

def read(path):
    first, second, logits = path.read_text().splitlines()
    values = [float(first), float(second), *ast.literal_eval(logits)]
    assert len(values) == 14 and all(map(math.isfinite, values)), values
    assert values[1] < values[0], values
    return values

cpu = read(Path("cpu.txt"))
if Path("gpu.txt").exists():
    gpu = read(Path("gpu.txt"))
    # Allow FP32 reduction order differences, including near-zero logits.
    for a, b in zip(cpu, gpu):
        assert math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5), (a, b)
PY

#!/usr/bin/env bash
# From the checkout root, use `bash benchmarks/baseline.sh`.
set -euo pipefail
baseline=f7270bc515441744cdf8419aa5a04fc7b8e7ea6a
src=$(mktemp -d)
trap 'rm -rf -- "$src"' EXIT
git archive "$baseline" micromojo | tar -xf - -C "$src"
# The original DeviceContext requires MAX 26.7. Keep its dynamic
# libraries beside the comparison build for subsequent runs.
env_dir="$PWD/build/${baseline:0:7}"
mkdir -p "$env_dir"
git archive "$baseline" pixi.toml pixi.lock | tar -xf - -C "$env_dir"
# Expand the APIs the starting commit lacks. Keep all data, shapes,
# equations, timing boundaries and verification output identical.
# Both compile-time arms are type-checked by the pinned compiler.
sed -e 's/attention, swiglu/attention, silu/' \
    -e '/^from micromojo import Dual, fused/d' \
    -e '/^def residual_error/,/^$/d' \
    -e 's/return fused\[residual_error, mean=True\](scores, self.x)/return self.loss(self.prediction(scores))/' \
    -e 's/max_pool2d\[nhwc_input=True\](conv\[combine=F.add_relu, nhwc_output=True\](x))/max_pool2d(conv(x).relu())/' \
    -e 's/causal=True, heads=4/mask=self.mask.copy()/' \
    -e 's/swiglu(up, gate)/(up * silu(gate))/' \
    -e 's/v.matmul\[COMPUTE\](weight, bias=skip\^)/skip + v.matmul[COMPUTE](weight)/' \
    -e 's/matmul\[COMPUTE\](w\[2\], bias=w\[3\].copy())/matmul[COMPUTE](w[2]) + w[3]/' \
    -e 's/gelu(x.matmul\[COMPUTE\](w\[0\]), bias=w\[1\].copy())/gelu(x.matmul[COMPUTE](w[0]) + w[1])/' \
    benchmarks/steps.mojo >"$src/steps.mojo"
pixi run --locked --manifest-path "$env_dir/pixi.toml" mojo build -O3 \
    -D BASELINE=1 -I "$src" "$src/steps.mojo" -o "$PWD/build/steps-before"

#!/usr/bin/env bash
# Two-GPU example. Keep the optional transport out of the core module.
set -euo pipefail

src=${FLYWHEEL_SRC:-../../mojo-packet-processing/mojopps/packages/flywheel/src}
if [[ ! -f $src/flywheel/link.mojo ]]; then
    echo "Set FLYWHEEL_SRC to the directory containing flywheel/link.mojo" >&2
    exit 1
fi
mkdir -p build
case ${1:-} in
    test)
        shift
        mojo build -O3 -I . -I examples -I "$src" tests/test_gradient_pair.mojo -o build/test-gradient-pair
        build/test-gradient-pair "$@"
        ;;
    package)
        shift
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        mojo precompile "$src/flywheel" -o "$tmp/flywheel.mojoc"
        cp build/micromojo.mojoc tests/test_gradient_pair.mojo examples/gradient_pair.mojo "$tmp/"
        cd "$tmp"
        mojo run -I . test_gradient_pair.mojo "$@"
        ;;
    build)
        mojo build -O3 -I . -I examples -I "$src" benchmarks/data_parallel.mojo -o build/data-parallel
        ;;
    *)
        echo "Expected test, package or build" >&2
        exit 1
        ;;
esac

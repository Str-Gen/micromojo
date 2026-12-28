#!/usr/bin/env bash
# Flywheel examples. Keep the optional transport out of the core module.
set -euo pipefail

src=${FLYWHEEL_SRC:-../../flywheel/src}
uring=${IO_URING_SRC:-"$src/../deps/io_uring"}
if [[ ! -f $src/flywheel/link.mojo ]]; then
    echo "Set FLYWHEEL_SRC to the directory containing flywheel/link.mojo" >&2
    exit 1
fi
if [[ ! -f $uring/io_uring/__init__.mojo ]]; then
    echo "Initialize Flywheel's io_uring submodule or set IO_URING_SRC to its checkout root" >&2
    exit 1
fi
includes=(-I . -I examples -I "$src" -I "$uring")
mkdir -p build
case ${1:-} in
    test)
        shift
        mojo build -O3 "${includes[@]}" tests/test_gradient_pair.mojo -o build/test-gradient-pair
        build/test-gradient-pair "$@"
        ;;
    jepa|lejepa)
        name=$1
        shift
        mojo build -O3 "${includes[@]}" "tests/test_${name}_pair.mojo" -o "build/test-$name-pair"
        "build/test-$name-pair" "$@"
        ;;
    bench-jepa|bench-lejepa)
        name=${1#bench-}
        shift
        mojo build -O3 "${includes[@]}" "benchmarks/${name}_pair.mojo" -o "build/$name-pair"
        "build/$name-pair" "$@"
        ;;
    stream|batches|batch-pair)
        name=$1
        shift
        mojo build -O3 "${includes[@]}" "benchmarks/jepa_${name//-/_}.mojo" -o "build/jepa-$name"
        "build/jepa-$name" "$@"
        ;;
    package)
        shift
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        mojo precompile "$uring/io_uring" -o "$tmp/io_uring.mojoc"
        mojo precompile -I "$tmp" "$src/flywheel" -o "$tmp/flywheel.mojoc"
        cp build/micromojo.mojoc tests/test_gradient_pair.mojo examples/gradient_pair.mojo "$tmp/"
        cd "$tmp"
        mojo run -I . test_gradient_pair.mojo "$@"
        ;;
    build)
        mojo build -O3 "${includes[@]}" benchmarks/data_parallel.mojo -o build/data-parallel
        ;;
    *)
        echo "Expected test, jepa, lejepa, bench-jepa, bench-lejepa, stream, batches, batch-pair, package or build" >&2
        exit 1
        ;;
esac

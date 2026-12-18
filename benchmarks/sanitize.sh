#!/usr/bin/env bash
# Run from the repository root on a CUDA host.
set -euo pipefail
mkdir -p build
sanitizer=(compute-sanitizer)
if ! command -v compute-sanitizer >/dev/null; then
    sanitizer=(pixi exec -c nvidia -c conda-forge -s cuda-sanitizer-api compute-sanitizer)
fi
if (( !$# )); then
    set -- capture fusion sequence bf16 attention one_cycle gemm movement rows nn moe
fi
for target in "$@"; do
    binary="build/test_$target"
    pixi run --locked mojo build -O3 -I . -I examples "tests/test_$target.mojo" -o "$binary"
    MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 "${sanitizer[@]}" --error-exitcode 21 \
        --tool memcheck --leak-check full "$binary"
    case "$target" in
        gemm|bf16|attention|nn|rows|one_cycle|moe)
            MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 "${sanitizer[@]}" --error-exitcode 21 \
                --tool racecheck "$binary"
            MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 "${sanitizer[@]}" --error-exitcode 21 \
                --tool synccheck "$binary" ;;
    esac
done

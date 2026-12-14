#!/usr/bin/env bash
# Run from micromojo with ../tinygrad and the example's Python dependencies.
set -euo pipefail
out=build/ybench
mkdir -p "$out"
repeats=${REPEATS:-15}
pixi run --locked mojo build -O3 -I . -I examples benchmarks/yolo_bench.mojo -o "$out/mojo-bench"
for image in car.jpg Chicken.jpg; do
  for device in gpu cpu; do
    prefix="$out/$image-$device"
    echo "Measuring $prefix"
    (
      export DEV=CPU
      if [[ $device == gpu ]]; then
        export DEV=CUDA CUDA_PATH="$PWD/.pixi/envs/bench"
        export PATH="$CUDA_PATH/bin:$PATH" LD_LIBRARY_PATH="$CUDA_PATH/lib:${LD_LIBRARY_PATH:-}"
      fi
      PYTHONPATH="$PWD/../tinygrad:$PWD/build/yolopy" .pixi/envs/default/bin/python \
        benchmarks/yolo_reference.py "$image" "$repeats" > "$prefix-tinygrad.log"
    )
    for cache in 0 67108864; do
      PYTHONPATH=build/yolopy pixi run --locked "$out/mojo-bench" \
        "$device" "$out/$image.npy" "$repeats" "$cache" > "$prefix-$cache.log"
    done
  done
done
python3 benchmarks/yolo_summary.py "$out" "$repeats"

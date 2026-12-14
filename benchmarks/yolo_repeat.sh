#!/usr/bin/env bash
# After yolo_bench.sh, repeat the closest comparison in fresh processes.
set -euo pipefail
out=build/ybench
for image in car.jpg Chicken.jpg; do
  for run in 1 2 3; do
    prefix="$out/$image-gpu-$run"
    order="jit full"
    if [[ $run == 2 ]]; then order="full jit"; fi
    for mode in $order; do
      if [[ $mode == jit ]]; then
        (
          export DEV=CUDA CUDA_PATH="$PWD/.pixi/envs/bench"
          export PATH="$CUDA_PATH/bin:$PATH" LD_LIBRARY_PATH="$CUDA_PATH/lib:${LD_LIBRARY_PATH:-}"
          PYTHONPATH="$PWD/../tinygrad:$PWD/build/yolopy" .pixi/envs/default/bin/python \
            benchmarks/yolo_reference.py "$image" 100 --jit-only > "$prefix-jit.log"
        )
      else
        PYTHONPATH=build/yolopy pixi run --locked "$out/mojo-bench" \
          gpu "$out/$image.npy" 100 0 > "$prefix-full.log"
      fi
    done
  done
done
python3 benchmarks/yolo_summary.py "$out" "${REPEATS:-15}" --repeat

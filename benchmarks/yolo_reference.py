"""Time tinygrad's original detector, then replay it through TinyJit."""
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from tinygrad import Device, TinyJit
from tinygrad.nn.state import load_state_dict, safe_load
from examples.yolov8 import YOLOv8, preprocess

root = Path("../tinygrad")
image, repeats = sys.argv[1:3]
x = preprocess([cv2.imread(str(root / "test/models/efficientnet" / image))]).contiguous().clone().realize()
np.save(f"build/ybench/{image}.npy", x.numpy())
model = YOLOv8(w=0.25, r=2, d=0.33, num_classes=80)
load_state_dict(model, safe_load(root / "weights/yolov8n_f32.safetensors"), verbose=False)
sync = Device[Device.DEFAULT].synchronize
runs = [("original", model), ("jit", TinyJit(model))]
if "--jit-only" in sys.argv:
    runs = runs[1:]
for mode, run in runs:
    for i in range(5 + int(repeats)):
        sync()
        start = perf_counter_ns()
        out = run(x).numpy()
        sync()
        ms = (perf_counter_ns() - start) / 1e6
        print("time", mode, i, ms, flush=True)
        for row in out[out[:, 4] > 0]:
            print("box", mode, i, *row)

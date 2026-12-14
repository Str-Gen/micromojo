"""Synchronized batch-one detector timings. Run via benchmarks/yolo_bench.sh."""

from std.python import Python
from std.sys import argv
from std.time import perf_counter_ns

from micromojo import Device
from yolov8 import load_model, tensor


def main() raises:
    var args = argv()
    var repeats = Int(args[3])
    var cache = Int(args[4])
    var device = Device.gpu(cache_bytes=cache) if args[1] == "gpu" else Device(
        cache_bytes=cache
    )
    var np = Python.import_module("numpy")
    var x = tensor(np.load(args[2]), device)
    var model = load_model("../tinygrad/weights/yolov8n.safetensors", device)
    for i in range(repeats + 5):
        device.synchronize()
        var start = perf_counter_ns()
        var boxes = model.detect(x)
        device.synchronize()
        print("time full", i, Float64(perf_counter_ns() - start) / 1e6)
        for box in boxes:
            print(
                "box full",
                i,
                box.left,
                box.top,
                box.right,
                box.bottom,
                box.score,
                box.label,
            )

    # Separate pass so the extra barrier cannot perturb full inference.
    for i in range(repeats + 5):
        device.synchronize()
        var start = perf_counter_ns()
        var maps = model.features(x)
        device.synchronize()
        var mid = perf_counter_ns()
        var boxes = model.detect_maps(maps)
        device.synchronize()
        var end = perf_counter_ns()
        print("time features", i, Float64(mid - start) / 1e6)
        print("time heads", i, Float64(end - mid) / 1e6)
        _ = boxes^

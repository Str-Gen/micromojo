"""Train the benchmarks/train_step.mojo MLP as one compiled MAX graph per step.

pixi run -e max-spike python parked/max-training/bench.py --device gpu
pixi run -e max-spike python parked/max-training/bench.py --check fixture.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

sys.path.insert(0, str(Path(__file__).resolve().parent))
from maxgrad import KERNELS, AdamW, Linear, Var, cross_entropy, gradients  # noqa: E402


def mlp_layers(fan_in, hidden, classes):
    return [Linear("l1", fan_in, hidden), Linear("l2", hidden, hidden), Linear("l3", hidden, classes)]


def build(layers, fan_in, batch, device, kernels):
    """Stage forward + backward + AdamW into one graph; returns the graph."""
    shapes = [s for layer in layers for s in layer.shapes.values()]
    ref = DeviceRef.from_device(device)
    inputs = [TensorType(DType.float32, [batch, fan_in], ref), TensorType(DType.int32, [batch], ref)]
    inputs += AdamW.state_types(shapes, ref)
    with Graph("train_step", input_types=inputs, custom_extensions=[kernels]) as g:
        x, y, *state = g.inputs
        n = len(shapes)
        params, ms, vs, (b1_t, b2_t) = state[:n], state[n:2 * n], state[2 * n:3 * n], state[3 * n:]
        leaves = [Var(ops.buffer_load(p)) for p in params]
        h = Var(x.tensor)
        for i, layer in enumerate(layers):
            h = layer(h, leaves[2 * i], leaves[2 * i + 1])
            if i < len(layers) - 1:
                h = h.relu()
        loss = cross_entropy(h, y.tensor)
        grads = gradients(loss, leaves)
        AdamW().step(params, ms, vs, b1_t, b2_t, grads)
        g.output(loss.value)
    return g


def to_dev(array, device):
    return Buffer.from_numpy(np.ascontiguousarray(array)).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--reshape-to", type=int, default=256, help="second batch size, run without recompiling")
    ap.add_argument("--static", action="store_true", help="compile a fixed batch instead of a symbolic one")
    ap.add_argument("--check", type=Path, help="tinygrad fixture from oracle.py; overrides the shape flags")
    ap.add_argument("--kernels", type=Path, default=KERNELS)
    a = ap.parse_args()
    device = CPU() if a.device == "cpu" else Accelerator()
    fix = json.loads(a.check.read_text()) if a.check else None
    if fix:
        fan_in, hidden, classes, a.batch = fix["fan_in"], fix["hidden"], fix["classes"], fix["batch"]
    else:
        fan_in, classes = 784, 10
        hidden = a.hidden
    layers = mlp_layers(fan_in, hidden, classes)
    shapes = [s for layer in layers for s in layer.shapes.values()]
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    graph = build(layers, fan_in, a.batch if a.static or fix else "batch", device, a.kernels)
    t1 = time.perf_counter()
    session = InferenceSession(devices=[device])
    model = session.load(graph, custom_extensions=[a.kernels])
    t2 = time.perf_counter()

    if fix:
        init = [np.array(fix["init"][k], np.float32).reshape(s) for k, s in zip(fix["names"], shapes)]
        x = np.array(fix["x"], np.float32).reshape(a.batch, fan_in)
        y = np.array(fix["y"], np.int32)
    else:
        init = [rng.uniform(-l.bound, l.bound, s).astype(np.float32) for l in layers for s in l.shapes.values()]
        x = rng.uniform(0, 1, (a.batch, fan_in)).astype(np.float32)
        y = (np.arange(a.batch) % classes).astype(np.int32)
    state = [to_dev(p, device) for p in init]
    state += [to_dev(np.zeros(s, np.float32), device) for s in shapes * 2]  # m, then v
    state += [to_dev(np.ones(1, np.float32), device) for _ in range(2)]
    xb, yb = to_dev(x, device), to_dev(y, device)

    def step(xb, yb):
        loss = model.execute(xb, yb, *state)[0]
        return float(loss.to(CPU()).to_numpy().reshape(-1)[0])

    if fix:
        losses = [step(xb, yb) for _ in range(len(fix["losses"]))]
        final = [s.to(CPU()).to_numpy() for s in state[:len(shapes)]]
        loss_err = max(abs(p - q) for p, q in zip(losses, fix["losses"]))
        param_err = max(float(np.abs(f.reshape(-1) - np.array(fix["final"][k], np.float32)).max())
                        for f, k in zip(final, fix["names"]))
        ok = loss_err < 1e-4 and param_err < 1e-5
        print(json.dumps(dict(check="tinygrad", device=a.device, ok=ok, loss_max_abs_err=loss_err,
                              param_max_abs_err=param_err, losses=losses, oracle_losses=fix["losses"])))
        sys.exit(0 if ok else 1)

    t3 = time.perf_counter()
    step(xb, yb)
    t4 = time.perf_counter()
    for _ in range(2):
        step(xb, yb)
    times = []
    for _ in range(a.steps):
        s = time.perf_counter()
        last = step(xb, yb)
        times.append(time.perf_counter() - s)
    total = float(np.median(times))
    flops = 6.0 * (fan_in * hidden + hidden * hidden + hidden * classes) * a.batch
    result = dict(device=a.device, batch=a.batch, hidden=hidden, symbolic_batch=not a.static,
                  build_s=t1 - t0, compile_s=t2 - t1, first_step_s=t4 - t3,
                  step_ms_median=total * 1e3, step_ms_min=min(times) * 1e3,
                  samples_per_s=a.batch / total, gflops=flops / total / 1e9, loss=last)
    if a.reshape_to and not a.static:
        b2 = a.reshape_to
        xb2, yb2 = to_dev(x[:b2], device), to_dev(y[:b2], device)
        s = time.perf_counter()
        step(xb2, yb2)
        result["reshape_batch"] = b2
        result["reshape_first_step_s"] = time.perf_counter() - s
        s = time.perf_counter()
        step(xb2, yb2)
        result["reshape_second_step_s"] = time.perf_counter() - s
    print(json.dumps(result))


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.13"
# dependencies = ["tinygrad", "numpy"]
# [tool.uv.sources]
# tinygrad = { path = "../tinygrad-mojo", editable = true }
# ///
"""The bench.py MLP + AdamW step under tinygrad-mojo (branch mojo-renderer), with TinyJit.

DEV=CPU:MOJO uses the Mojo kernel renderer; DEV=CPU (Clang) and DEV=CUDA:PTX are baselines
from the same checkout. Needs MOJO=<mojograd>/.pixi/envs/default/bin/mojo and
MODULAR_HOME=<mojograd>/.pixi/envs/default/share/max for CPU:MOJO.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tinygrad
from tinygrad import Context, Device, Tensor, TinyJit, nn

ROOT = Path(__file__).resolve().parents[1] / "tinygrad-mojo"
assert Path(tinygrad.__file__).resolve().is_relative_to(ROOT), tinygrad.__file__

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--hidden", type=int, default=2048)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--check", type=Path)
a = ap.parse_args()

fix = json.loads(a.check.read_text()) if a.check else None
fan_in, hidden, classes, batch = (fix["fan_in"], fix["hidden"], fix["classes"], fix["batch"]) if fix else (784, a.hidden, 10, a.batch)
layers = [nn.Linear(fan_in, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, classes)]
params = [getattr(layer, kind) for layer in layers for kind in ("weight", "bias")]
rng = np.random.default_rng(0)
if fix:
    init = [np.array(fix["init"][n], np.float32).reshape(p.shape) for n, p in zip(fix["names"], params)]
    x = np.array(fix["x"], np.float32).reshape(batch, fan_in)
    y = np.array(fix["y"], np.int32)
else:
    init = [rng.uniform(-1 / np.sqrt(l.weight.shape[1]), 1 / np.sqrt(l.weight.shape[1]), p.shape).astype(np.float32)
            for l in layers for p in (l.weight, l.bias)]
    x = rng.uniform(0, 1, (batch, fan_in)).astype(np.float32)
    y = (np.arange(batch) % classes).astype(np.int32)
for layer, (w, b) in zip(layers, zip(init[::2], init[1::2])):
    layer.weight, layer.bias = Tensor(w).realize(), Tensor(b).realize()
params = [getattr(layer, kind) for layer in layers for kind in ("weight", "bias")]
X, Y = Tensor(x).realize(), Tensor(y).realize()
opt = nn.optim.AdamW(params, lr=1e-3)


def forward():
    h = X
    for i, layer in enumerate(layers):
        h = layer(h)
        if i < len(layers) - 1:
            h = h.relu()
    return h


@TinyJit
def step():
    opt.zero_grad()
    loss = forward().sparse_categorical_crossentropy(Y)
    loss.backward()  # differentiate before realizing anything
    Tensor.realize(loss, *opt.schedule_step())
    return loss


losses = []


def run():
    loss = step()
    Device[Device.DEFAULT].synchronize()
    losses.append(loss.item())
    return losses[-1]


info = dict(backend="tinygrad-mojo", device=Device.DEFAULT, renderer=type(Device[Device.DEFAULT].renderer).__name__,
            tinygrad_mojo_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            cachelevel=os.environ.get("CACHELEVEL", "default"), beam=os.environ.get("BEAM", "0"))
with Context(TRAINING=1):
    if fix:
        for _ in fix["losses"]:
            run()
        final = {n: p.numpy().reshape(-1) for n, p in zip(fix["names"], params)}
        loss_err = max(abs(p - q) for p, q in zip(losses, fix["losses"]))
        param_err = max(float(np.abs(final[n] - np.array(fix["final"][n], np.float32)).max()) for n in fix["names"])
        ok = loss_err < 1e-4 and param_err < 1e-5
        print(json.dumps(dict(info, check="tinygrad", ok=ok, loss_max_abs_err=loss_err, param_max_abs_err=param_err,
                              losses=losses, oracle_losses=fix["losses"])))
        sys.exit(0 if ok else 1)
    t = time.perf_counter(); run(); first = time.perf_counter() - t      # schedule + compile + run
    t = time.perf_counter(); run(); capture = time.perf_counter() - t    # JIT capture
    run()
    times = []
    for _ in range(a.steps):
        t = time.perf_counter(); last = run(); times.append(time.perf_counter() - t)
    total = float(np.median(times))
    flops = 6.0 * (fan_in * hidden + hidden * hidden + hidden * classes) * batch
    print(json.dumps(dict(info, batch=batch, hidden=hidden, first_step_s=first, capture_step_s=capture,
                          step_ms_median=total * 1e3, step_ms_min=min(times) * 1e3,
                          samples_per_s=batch / total, gflops=flops / total / 1e9, loss=last, losses=losses)))

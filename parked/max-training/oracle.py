# /// script
# requires-python = ">=3.13"
# dependencies = ["tinygrad", "numpy"]
# [tool.uv.sources]
# tinygrad = { path = "../../tinygrad", editable = true }
# ///
"""Write a tinygrad HEAD fixture for bench.py --check: a small MLP trained with AdamW."""

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("DEV", "CPU")
import numpy as np  # noqa: E402
import tinygrad  # noqa: E402
from tinygrad import Context, Tensor, nn  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "tinygrad"
assert Path(tinygrad.__file__).resolve().is_relative_to(ROOT), tinygrad.__file__

FAN_IN, HIDDEN, CLASSES, BATCH, STEPS = 16, 32, 10, 8, 5
rng = np.random.default_rng(1)
layers = [nn.Linear(FAN_IN, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, CLASSES)]
names, init = [], {}
for i, layer in enumerate(layers):
    for kind in ("weight", "bias"):
        t = getattr(layer, kind)
        value = rng.uniform(-0.5, 0.5, t.shape).astype(np.float32)
        setattr(layer, kind, Tensor(value).realize())
        names.append(f"l{i + 1}.{kind}")
        init[names[-1]] = value.reshape(-1).tolist()
x = rng.uniform(0, 1, (BATCH, FAN_IN)).astype(np.float32)
y = (np.arange(BATCH) % CLASSES).astype(np.int32)
X, Y = Tensor(x).realize(), Tensor(y).realize()
params = [getattr(layer, kind) for layer in layers for kind in ("weight", "bias")]
opt = nn.optim.AdamW(params, lr=1e-3)

losses = []
with Context(TRAINING=1):
    for _ in range(STEPS):
        opt.zero_grad()
        h = X
        for i, layer in enumerate(layers):
            h = layer(h)
            if i < len(layers) - 1:
                h = h.relu()
        loss = h.sparse_categorical_crossentropy(Y)
        loss.backward()  # differentiate before realizing anything (see gradient_order_probe.py)
        Tensor.realize(loss, *opt.schedule_step())
        losses.append(loss.item())

json.dump(dict(
    tinygrad_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    device=os.environ["DEV"], fan_in=FAN_IN, hidden=HIDDEN, classes=CLASSES, batch=BATCH,
    names=names, init=init, x=x.reshape(-1).tolist(), y=y.tolist(), losses=losses,
    final={n: p.numpy().reshape(-1).tolist() for n, p in zip(names, params)},
), sys.stdout)

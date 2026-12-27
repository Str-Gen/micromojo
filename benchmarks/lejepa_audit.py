"""Locate drift between LeJEPA engines and replay the first objective in FP64."""

import argparse
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lejepa_reference import evaluate, problem
from run_lejepa import SKETCHES, TORCH, WIDTH


def audit(args, path):
    count = args.directions
    subprocess.run([args.binary.resolve(), "1", path, str(args.batch), *(["crops"] if args.crops else [])],
                   check=True)
    runs = {}
    for engine in TORCH:
        options = SimpleNamespace(engine=engine, check=path, batch=args.batch, crops=args.crops)
        pairs = evaluate(options, count)
        runs[engine] = [ref for _, ref in pairs]
        runs["mojo"] = [actual for actual, _ in pairs]

    print("engine,reference,step,values,outside,max_abs,max_state_abs")
    for name, reference in [("mojo", e) for e in TORCH] + [(e, "eager") for e in TORCH if e != "eager"]:
        for step, (value, ref) in enumerate(zip(runs[name], runs[reference], strict=True), 1):
            delta = np.abs(value - ref)
            outside = np.count_nonzero(delta > 2e-5 + 2e-4 * np.abs(ref))
            print(name, reference, step, delta.size, outside, delta.max(), delta[3:].max(), sep=",")

    # Locate the largest first-step spread across *updated weights*.
    # The first three scalars are consistency, penalty and total loss.
    params, compute = problem(args, torch.float64)
    first = np.stack([steps[0] for steps in runs.values()])
    spread = np.ptp(first, axis=0)
    offset = 3
    candidates = []
    for i, p in enumerate(params):
        size = p.numel()
        start = offset + 3 * size
        j = int(np.argmax(spread[start:start + size]))
        candidates.append((spread[start + j], i, j, offset + j, start + j))
        offset += 4 * size
    if offset != first.shape[1]:
        raise ValueError("unexpected LeJEPA parameter layout")
    _, i, j, grad, weight = max(candidates)
    directions = np.fromfile(path / f"{count}-1.bin", np.float32, count=WIDTH * count)
    draw = torch.tensor(directions.reshape(WIDTH, count), dtype=torch.float64, device="cuda")
    compute(draw)[-1].backward()
    initial = params[i].detach().flatten()[j].item()
    reference = params[i].grad.flatten()[j].item()
    print("parameter,index,engine,initial,gradient,weight,fp64_update_from_gradient")
    for name, states in [*runs.items(), ("fp64", None)]:
        g = float(states[0][grad]) if states else reference
        value = float(states[0][weight]) if states else ""
        update = initial * (1 - 1e-4 * 0.01) - 1e-4 * g / (abs(g) + 1e-8)
        print(i, j, name, initial, g, value, update, sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/lejepa-steps"))
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--directions", type=int, choices=SKETCHES, default=256)
    parser.add_argument("--crops", action="store_true")
    parser.add_argument("--scratch", type=Path)
    options = parser.parse_args()
    if options.batch < 1:
        parser.error("batch must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(712)
    torch.cuda.set_stream(torch.cuda.Stream())
    with tempfile.TemporaryDirectory(dir=options.scratch) as root:
        audit(options, Path(root))

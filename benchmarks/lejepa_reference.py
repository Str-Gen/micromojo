"""FP32 LeJEPA on CUDA. Check identical directions or time fresh device draws."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reference import block, norm, positions
from reference import sampler
from run_lejepa import SKETCHES, WIDTH


def problem(args, dtype=torch.float32):
    """Keep the original FP32 inputs, positions and initial parameters for the FP64 audit."""
    b = args.batch
    uniform = sampler(712)
    images = torch.tensor(uniform((b, 16, 16, 3), 1), device="cuda")
    views = torch.stack((images, images.flip(2) * 0.8 + 0.1))
    patches = views.reshape(2 * b, 4, 4, 4, 4, 3).transpose(2, 3).reshape(2 * b, 16, 48).to(dtype)
    pos = positions(4, WIDTH, target="cuda").to(dtype)
    if args.crops:
        crops = torch.stack([images[:, r:r + 8, c:c + 8] for r in (0, 8) for c in (0, 4, 8)])
        small = crops.reshape(6 * b, 2, 4, 2, 4, 3).transpose(2, 3).reshape(6 * b, 4, 48).to(dtype)
        local_pos = positions(2, WIDTH, target="cuda").to(dtype)

    def parameter(rows, cols):
        return torch.tensor(uniform((rows, cols), 1 / np.sqrt(rows)), device="cuda", dtype=dtype, requires_grad=True)

    def linear(inputs, outputs):
        return [torch.tensor(uniform(shape, 1 / np.sqrt(inputs)), device="cuda", dtype=dtype, requires_grad=True)
                for shape in ((outputs, inputs), (outputs,))]

    patch = parameter(48, WIDTH)
    enc = [parameter(WIDTH, WIDTH) for _ in range(4)]
    enc.extend([parameter(WIDTH, 2 * WIDTH), parameter(2 * WIDTH, WIDTH)])
    up = linear(WIDTH, 2 * WIDTH)
    down = linear(2 * WIDTH, WIDTH)
    params = [patch, *enc, *up, *down]
    t = torch.linspace(0, 3, 17, device="cuda", dtype=dtype)
    gaussian = torch.exp(-0.5 * t.square())
    weights = gaussian * (6 / 16)
    weights[0] *= 0.5
    weights[-1] *= 0.5

    def compute(directions):
        h = norm(block(patches @ patch + pos, enc, heads=2)).mean(1)
        if args.crops:
            local = norm(block(small @ patch + local_pos, enc, heads=2)).mean(1)
            h = torch.cat((h, local))
        z = F.linear(F.gelu(F.linear(h, *up), approximate="tanh"), *down).reshape(-1, b, WIDTH)
        anchors = z[:2] if args.crops else z
        consistency = (z - anchors.mean(0, keepdim=True)).square().mean()
        angles = (z @ directions).unsqueeze(-1) * t
        real = angles.cos().mean(1) - gaussian
        imag = angles.sin().mean(1)
        penalty = ((real.square() + imag.square()) @ weights).mean() * b
        return consistency, penalty, 0.95 * consistency + 0.05 * penalty

    return params, compute


def evaluate(args, count):
    """Collect both checked states, or time the requested implementation."""
    graph = args.engine.endswith("graph")
    compiled = args.engine == "compile-graph"
    params, compute = problem(args)
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True, capturable=graph)
    supplied = torch.empty((WIDTH, count), device="cuda")
    advance = opt.step
    if compiled:
        compute = torch.compile(compute, dynamic=False, fullgraph=True)
        advance = torch.compile(advance, dynamic=False)

    def step():
        opt.zero_grad(set_to_none=True)
        directions = supplied if args.check else F.normalize(torch.randn(WIDTH, count, device="cuda"), dim=0)
        terms = compute(directions)
        terms[-1].backward()
        advance()
        return directions, *terms

    run = step
    if args.check:
        supplied.zero_()
        initial = [p.detach().clone() for p in params]
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    if graph:
        for _ in range(3):
            step()
        recorded = torch.cuda.CUDAGraph()
        with torch.cuda.graph(recorded, stream=torch.cuda.current_stream()):
            buffers = step()

        def run():
            recorded.replay()
            return buffers

        if args.check:
            with torch.no_grad():
                for p, init in zip(params, initial):
                    p.copy_(init)
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        opt.state[p][key].zero_()

    if args.check:
        previous = None
        states = []
        for index in (1, 2):
            data = np.fromfile(args.check / f"{count}-{index}.bin", np.float32)
            directions = data[:WIDTH * count].reshape(WIDTH, count)
            if np.array_equal(directions, previous) or not np.allclose(
                np.linalg.norm(directions, axis=0), 1, atol=2e-6, rtol=0
            ):
                raise ValueError("invalid or unchanged projection directions")
            previous = directions
            supplied.copy_(torch.from_numpy(directions))
            _, *state = run()
            for p in params:
                state.extend([p.grad, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], p])
            ref = torch.cat([x.detach().flatten() for x in state]).cpu().numpy()
            actual = data[WIDTH * count:]
            if ref.shape != actual.shape or not np.isfinite(ref).all() or not np.isfinite(actual).all():
                raise ValueError("invalid LeJEPA snapshot")
            states.append((actual, ref))
        return states

    for _ in range(1 if graph else 4):
        result = run()
    torch.cuda.synchronize()
    print(count, "train", "warm_ms", (time.perf_counter_ns() - start) / 1e6, sep=",")
    first = result[0].clone()
    for window in range(1, 8):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for _ in range(args.reps):
            result = run()
        torch.cuda.synchronize()
        print(count, "train", window, (time.perf_counter_ns() - start) / args.reps / 1e6, sep=",")
    if torch.equal(first, result[0]) or not torch.isfinite(result[-1]):
        raise ValueError("unchanged directions or nonfinite final loss")
    print(count, "train", "loss", result[-1].item(), sep=",", flush=True)


def measure(args, count):
    states = evaluate(args, count)
    if args.check:
        for index, (actual, ref) in enumerate(states, 1):
            error = np.abs(actual - ref)
            bad = np.count_nonzero(error > 2e-5 + 2e-4 * np.abs(ref))
            print(count, index, error.size, bad, error.max(), *error[:3], error[3:].max(), sep=",", flush=True)
            if bad:
                raise ValueError(f"{bad} LeJEPA values outside FP32 tolerances at {count} directions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["eager", "graph", "compile-graph"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--crops", action="store_true", help="add six local crops to the two global views")
    parser.add_argument("--check", type=Path, help="directory of Mojo snapshots containing the two direction draws")
    options = parser.parse_args()
    if min(options.reps, options.batch) <= 0:
        parser.error("batch and repetitions must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(712)
    torch.cuda.set_stream(torch.cuda.Stream())
    for sketches in SKETCHES:
        measure(options, sketches)

"""Independent PyTorch reference for jepa_steps.mojo, including teacher updates."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reference import mixed_matmul, sampler
from verify import compare


def positions(side, width, *, target=None):
    r, c = np.indices((side, side)).reshape(2, -1)
    pairs = np.arange(width // 2)
    angles = np.stack([r, c], axis=1)[:, pairs % 2] * 10000.0 ** (-4 * (pairs // 2) / width)
    data = np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(side**2, width)
    return torch.tensor(data, device=device if target is None else target, dtype=torch.float32)


def norm(x):
    return F.layer_norm(x, (x.shape[-1],))


def block(x, weights, queries=None, *, heads=None, project=torch.matmul):
    q, k, v, out, up, down = weights
    heads = args.width // 64 if heads is None else heads
    h = norm(x)
    z = x if queries is None else queries
    features = h if queries is None else norm(z)

    def split(t):
        return t.view(*t.shape[:-1], heads, -1).transpose(1, 2)

    y = F.scaled_dot_product_attention(split(project(features, q)), split(project(h, k)), split(project(h, v)))
    z = z + project(y.transpose(1, 2).reshape(z.shape), out)
    return z + project(F.gelu(project(norm(z), up), approximate="tanh"), down)


def measure(mode, full, *, loss_only=False):
    b, side = args.batch, args.side
    n = side * side
    train = mode == "train"
    graph = args.engine.endswith("graph")
    uniform = sampler(42)
    x = torch.tensor(uniform((b, n, 48), 1), device=device)
    width, hidden = args.width, args.width // 2
    pos, pred_pos = positions(side, width), positions(side, hidden)
    r, c = np.indices((side, side)).reshape(2, -1) // (side // 2)
    quadrants = [np.flatnonzero(2 * r + c == q) for q in range(4)]
    targets = np.stack([np.r_[quadrants[i % 4], quadrants[3 - i % 4]] for i in range(b)])
    visible = np.stack([np.setdiff1d(np.arange(n), ids) for ids in targets])
    rows = torch.arange(b, device=device)[:, None]
    ids = torch.tensor(targets, device=device)
    ctx = torch.tensor(visible, device=device)
    blocks = args.blocks
    tgt = ids.reshape(blocks * b, n // (2 * blocks))

    def weight(i, j):
        return torch.tensor(uniform((i, j), 1 / np.sqrt(i)), device=device, requires_grad=train)

    def layer(width):
        return [weight(width, width) for _ in range(4)] + [weight(width, 2 * width), weight(2 * width, width)]

    enc = [weight(48, width), *layer(width)]
    proj = weight(width, hidden)
    token = torch.tensor(uniform((hidden,), .02), device=device, requires_grad=train)
    pred, head = layer(hidden), weight(hidden, width)
    params = [*enc, proj, token, *pred, head]
    if train:
        teacher = [p.detach().clone() for p in enc]
        opt = torch.optim.AdamW(params, lr=1e-4, fused=device == "cuda", capturable=graph)

    def compute():
        if mode == "encoder":
            return (norm(block(project(x, enc[0]) + pos, enc[1:], project=project)),)
        if train:
            z = project(x, teacher[0]) + pos
            y = norm(block(z, teacher[1:], None if full else z[rows, ids], project=project))
            if full:
                y = y[rows, ids]
            y = y.reshape(blocks * b, n // (2 * blocks), width)
        patches = project(x[rows, ctx], enc[0]) + pos[ctx]
        context = project(norm(block(patches, enc[1:], project=project)), proj) + pred_pos[ctx]
        queries = pred_pos[tgt] + token
        inputs = torch.cat((context.repeat_interleave(blocks, dim=0), queries), dim=1)
        features = block(inputs, pred, None if full else queries, project=project)
        output = project(norm(features[:, n // 2:] if full else features), head)
        if not train:
            return (output,)
        loss = F.smooth_l1_loss(output, y)
        return (loss,) if loss_only else (y, output, loss)

    if args.engine == "compile-graph":
        compute = torch.compile(compute, dynamic=False, fullgraph=True)
    if train:
        advance = torch.compile(opt.step, dynamic=False) if args.engine == "compile-graph" else opt.step

    def step():
        if not train:
            return compute()
        opt.zero_grad(set_to_none=True)
        result = compute()
        result[-1].backward()
        advance()
        with torch.no_grad():
            torch._foreach_lerp_(teacher, enc, .01)
        return result

    def snapshot(index, result):
        tensors = list(result)
        if train:
            for p in params:
                tensors.extend([p.grad, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], p])
            tensors.extend(teacher)
        stem = "train-loss" if loss_only else mode
        path = args.verify / f"{stem}-{index}.bin"
        with path.open("wb") as file:
            for t in tensors:
                t.detach().cpu().numpy().tofile(file)
        if args.check and not loss_only:
            count, bad, error = compare(args.check / path.name, path, False)
            print(path.name, count, bad, error, sep=",")
            if bad:
                raise ValueError(f"{bad} values outside the FP32 tolerances")

    group = "" if blocks == 2 else f"{blocks}x-"
    label = f"{mode},{b},{n},{'bf16-' if args.bf16 else ''}{group}{'full' if full else 'selected'}"
    run = step
    sync()
    start = time.perf_counter_ns()
    if graph:
        if args.verify and train:
            initial = [p.detach().clone() for p in params]
        for _ in range(3):
            step()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=torch.cuda.current_stream()):
            buffers = step()

        def run():
            captured.replay()
            return buffers

        if args.verify and train:
            with torch.no_grad():
                for p, init in zip(params, initial):
                    p.copy_(init)
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        opt.state[p][key].zero_()
                for t, p in zip(teacher, enc):
                    t.copy_(p)
    if args.verify:
        for i in range(1, 3 if train else 2):
            snapshot(i, run())
        return
    for _ in range(1 if graph else 4):
        result = run()
    sync()
    print(label, "warm_ms", (time.perf_counter_ns() - start) / 1e6, sep=",")
    for number in range(1, 8):
        sync()
        start = time.perf_counter_ns()
        for _ in range(args.reps):
            result = run()
        sync()
        print(label, number, (time.perf_counter_ns() - start) / args.reps / 1e6, sep=",")
    sample = result[-1].square().mean().item()
    if not np.isfinite(sample):
        raise ValueError("nonfinite JEPA output")
    print(label, "mean_square", sample, sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["cpu", "gpu", "graph", "compile-graph"])
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--side", type=int, default=14)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="round only the projection products, including both adjoints")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--check", type=Path, help="compare a Mojo snapshot directory against --verify")
    args = parser.parse_args()
    if args.width < 1 or args.width % 64:
        parser.error("--width must be a positive multiple of 64")
    if args.blocks < 1 or args.side**2 // 2 % args.blocks:
        parser.error("--blocks must divide half the patch count")
    if min(args.side, args.batch, args.reps) < 1 or args.side % 2 or (args.check and not args.verify):
        parser.error("use positive sizes, even side, and --verify with --check")
    if args.check and args.verify.resolve() == args.check.resolve():
        parser.error("use separate snapshot directories for --verify and --check")
    if args.verify:
        args.verify.mkdir(parents=True, exist_ok=True)
    device = "cpu" if args.engine == "cpu" else "cuda"
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    project = torch.matmul
    if args.bf16:
        if device != "cuda":
            parser.error("--bf16 requires a CUDA device")
        mixed = mixed_matmul(device, args.engine.startswith("compile"), save_rounded=True)

        def project(x, weight):
            return mixed(x.flatten(0, 1), weight).view(*x.shape[:-1], weight.shape[-1])

    if device == "cuda":
        torch.cuda.set_stream(torch.cuda.Stream())
    for name in ("encoder", "predict", "train"):
        measure(name, args.full, loss_only=not args.verify)
    # Returning intermediates can change Inductor's fusion decisions.
    # Also check the timed graph from the same initial weights.
    if args.verify and args.engine == "compile-graph":
        measure("train", args.full, loss_only=True)

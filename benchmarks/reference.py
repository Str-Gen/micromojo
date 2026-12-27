"""Matched AdamW and inference references for steps.mojo. See steps.md."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


BATCH = dict(block=1024, mlp=1024, ragged=127, cnn=16, decoder=4)


def sampler(seed):
    """Same SplitMix64 sequence as micromojo.random, including draw order."""
    state, step = seed, 0x9E3779B97F4A7C15

    def uniform(shape, bound):
        nonlocal state
        size = int(np.prod(shape))
        z = np.arange(1, size + 1, dtype=np.uint64) * np.uint64(step) + np.uint64(state)
        state = (state + size * step) % (1 << 64)
        z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
        u = ((z ^ (z >> 31)) >> 11).astype(np.float64) / (1 << 53)
        return (u * (2 * bound) - bound).astype(np.float32).reshape(shape)

    return uniform


def inputs(name, n):
    uniform = sampler(42)
    if name == "block":
        x, classes, shapes = (n, 1024), 1, [(1024, 1024)]
    elif name == "cnn":
        x, classes = (n, 3, 16, 16), 10
        shapes = [(16, 3, 3, 3), (16,), (16, classes), (classes,)]
    elif name == "decoder":
        x, classes = (n, 64, 128), 1
        shapes = [(128, 128)] * 4 + [(128, 256)] * 2 + [(256, 128)]
    else:
        i, h, classes = (255, 513, 257) if name == "ragged" else (256, 512, 256)
        x, shapes = (n, i), [(i, h), (h,), (h, classes), (classes,)]
    return uniform(x, 1), (np.arange(n, dtype=np.int32) * 3 + 1) % classes, [uniform(s, .02) for s in shapes]


def mixed_matmul(device, compiled, *, save_rounded=False):
    """Round both operands of each of the three products, with FP32 outputs."""
    import torch

    def product(x, y):
        if device == "cuda":
            return torch.mm(x, y, out_dtype=torch.float32)
        return x.float() @ y.float()

    # PyTorch 2.8's fake-tensor kernel lacks the out_dtype argument to
    # mm. Expose just that same operation and its shape to Inductor.
    if compiled and device == "cuda":
        @torch.library.custom_op("microbench::product", mutates_args=())
        def cuda_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.mm(x, y, out_dtype=torch.float32)

        @cuda_product.register_fake
        def _(x, y):
            return x.new_empty((x.shape[0], y.shape[1]), dtype=torch.float32)

        # Dynamo can trace an OpOverload captured by a local autograd
        # function even when it cannot reconstruct a CustomOpDef.
        product = torch.ops.microbench.product.default

    class Mixed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            x, y = a.bfloat16(), b.bfloat16()
            if save_rounded:
                ctx.save_for_backward(x, y)
            else:
                ctx.save_for_backward(a, b)
            return product(x, y)

        @staticmethod
        def backward(ctx, dy):
            a, b = ctx.saved_tensors
            # Keep the original step harness's independent casts. The
            # image harness also reuses the incoming rounded gradient.
            if save_rounded:
                dy = dy.bfloat16()
            return (product(dy.bfloat16(), b.T.bfloat16()) if ctx.needs_input_grad[0] else None,
                    product(a.T.bfloat16(), dy.bfloat16()) if ctx.needs_input_grad[1] else None)

    return Mixed.apply


def run(name, batch, train):
    data, labels, params = inputs(name, batch)
    if tiny:
        x, y = Tensor(data).realize(), Tensor(labels).realize()
        w = [Tensor(p).realize() for p in params]
        opt = AdamW(w, lr=1e-4, fused=args.optimizer == "fused") if train else None
    else:
        x = torch.tensor(data, device=device)
        y = torch.tensor(labels, dtype=torch.long, device=device)
        w = [torch.tensor(p, device=device, requires_grad=train) for p in params]
        optim = {} if args.optimizer == "auto" else {args.optimizer: True}
        opt = torch.optim.AdamW(w, lr=1e-4, capturable=capture, **optim) if train else None

    def mm(a, b):
        return mixed(a, b) if args.bf16 else a @ b

    def norm(a):
        if tiny:
            return a / (a.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return F.rms_norm(a, (128,), eps=1e-5)

    def forward(a):
        if name == "block":
            return (mm(a, w[0]) + a).relu()
        if name == "cnn":
            h = ops.conv2d(a, w[0], w[1], padding=1).relu()
            return mm(ops.max_pool2d(h, (2, 2)).mean((-2, -1)), w[2]) + w[3]
        if name != "decoder":
            return mm(ops.gelu(mm(a, w[0]) + w[1], approximate="tanh"), w[2]) + w[3]
        rows = norm(a).reshape(-1, 128)
        q, k, v = [mm(rows, p).reshape(batch, 64, 4, 32).permute(0, 2, 1, 3) for p in w[:3]]
        h = ops.scaled_dot_product_attention(q, k, v, is_causal=True)
        r = a.reshape(-1, 128) + mm(h.permute(0, 2, 1, 3).reshape(-1, 128), w[3])
        z = norm(r)
        return (r + mm(mm(z, w[4]) * ops.silu(mm(z, w[5])), w[6])).reshape(a.shape)

    def loss(pred, a):
        if name in ("block", "decoder"):
            return (pred - a).square().mean()
        return pred.sparse_categorical_crossentropy(y) if tiny else F.cross_entropy(pred, y)

    def compute(a):
        prediction = forward(a)
        if not train:
            return prediction
        value = loss(prediction, a)
        return (prediction, value) if args.verify else value

    if args.engine == "compile-graph":
        compute = torch.compile(compute, dynamic=False, fullgraph=True)
        if train:
            advance = torch.compile(opt.step, dynamic=False)

    def step(a):
        if not train:
            return compute(a)
        opt.zero_grad()
        out = compute(a)
        value = out[1] if args.verify else out
        if tiny:
            grads = value.gradient(*w)
            if args.verify:
                out[0].realize(value, *grads)
            for p, grad in zip(w, grads):
                p.grad = grad
            if args.verify:
                opt.step()
                return out
            return value.realize(*opt.schedule_step())
        value.backward()
        if args.engine == "compile-graph":
            advance()
        else:
            opt.step()
        return out

    def save(index, out):
        parts = list(out) if train else [out]
        if train:
            for i, p in enumerate(w):
                if tiny and opt.fused:
                    section = slice(opt.pos_params[i], opt.pos_params[i+1])
                    m, v = opt.m[0][section], opt.v[0][section]
                elif tiny:
                    m, v = opt.m[i], opt.v[i]
                else:
                    m, v = opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]
                parts.extend([p.grad, m, v, p])
        suffix = str(index) if train else f"infer-{batch}"
        with (args.verify / f"{name}-{suffix}.bin").open("wb") as file:
            for tensor in parts:
                (tensor.numpy() if tiny else tensor.detach().cpu().numpy()).astype("f").tofile(file)

    execute = torch.compile(step, dynamic=False) if args.engine == "compile" else step
    if args.verify and not capture:
        for index in range(1, 3 if train else 2):
            save(index, execute(x))
        return

    if tiny:
        execute = TinyJit(step)
    label = f"{name},{batch},{'train' if train else 'infer'}"
    sync()
    start = time.perf_counter_ns()
    for _ in range(3):
        execute(x)
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = execute(x)
        if args.verify:
            # Restore the original values in place after warmup. These are
            # the exact parameter and optimizer addresses bound by capture.
            if train:
                with torch.no_grad():
                    for p, initial in zip(w, params):
                        p.copy_(torch.as_tensor(initial, device=device))
                        for key in ("step", "exp_avg", "exp_avg_sq"):
                            opt.state[p][key].zero_()
            for index in range(1, 3 if train else 2):
                graph.replay()
                save(index, result)
            return
        execute = lambda a: graph.replay()
    execute(x)
    sync()
    print(label, "warm_ms", (time.perf_counter_ns() - start) / 1e6, sep=",")
    for number in range(1, 8):
        sync()
        start = time.perf_counter_ns()
        for _ in range(args.reps):
            execute(x)
        sync()
        print(label, number, (time.perf_counter_ns() - start) / args.reps / 1e6, sep=",")
    final = loss(forward(x), x).item()
    assert np.isfinite(final)
    print(label, "loss", final, sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["torch", "compile", "graph", "compile-graph", "tinygrad"])
    parser.add_argument("target", choices=["cpu", "gpu"])
    parser.add_argument("--bf16", action="store_true", help="round linear projection operands in both directions")
    parser.add_argument("--case", choices=list(BATCH))
    parser.add_argument("--optimizer", choices=["auto", "fused", "foreach"], default="auto")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--verify", type=Path, help="write inference and two training updates, skipping timing")
    args = parser.parse_args()
    tiny, capture = args.engine == "tinygrad", args.engine.endswith("graph")
    if args.reps <= 0 or (args.bf16 and tiny):
        parser.error("use positive reps and torch for BF16")
    if tiny and args.optimizer == "foreach":
        parser.error("foreach requires PyTorch")
    if args.verify:
        args.verify.mkdir(parents=True, exist_ok=True)
    if tiny:
        os.environ.setdefault("DEV", "CPU" if args.target == "cpu" else "METAL" if sys.platform == "darwin" else "NV")
        from tinygrad import Device, Tensor, TinyJit
        from tinygrad.helpers import Context
        from tinygrad.nn.optim import AdamW
        ops, device = Tensor, Device.DEFAULT
        assert (device == "CPU") == (args.target == "cpu")
        sync = Device[device].synchronize
        print(device, type(Device[device].renderer).__name__, file=sys.stderr)
    else:
        import torch
        import torch.nn.functional as F
        ops = F
        device = "cpu" if args.target == "cpu" else "mps" if sys.platform == "darwin" else "cuda"

        if args.bf16:
            mixed = mixed_matmul(device, args.engine.startswith("compile"))

        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if args.engine.startswith("compile"):
            # Fifteen distinct static forward or training programs share this code object.
            torch._dynamo.config.recompile_limit = 64
        sync = (lambda: None) if device == "cpu" else getattr(torch, device).synchronize
        print(torch.__version__, device, "threads", torch.get_num_threads(), file=sys.stderr)
        if capture:
            assert device == "cuda"
            stream = torch.cuda.Stream()
            torch.cuda.set_stream(stream)
    for model, n in BATCH.items():
        if args.case and args.case != model:
            continue
        for size, training in [(1, False), (n, False), (n, True)]:
            with Context(TRAINING=training) if tiny else torch.set_grad_enabled(training):
                run(model, size, training)

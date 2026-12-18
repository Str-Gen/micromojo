"""Rotate full, half and paired training blocks or compare packed gradient transfer."""

from std.math import isfinite, sqrt
from std.sys import argv
from std.time import perf_counter_ns

from micromojo import Device, RNG, SGD, Tensor
from micromojo.nn import mse_loss
from gradient_pair import GradientPair

comptime F = Tensor[.float32]


def blocks[
    Step: def(Int) raises
](
    a: Device,
    b: Device,
    title: String,
    variants: Int,
    reps: Int,
    step: Step,
) raises:
    for block in range(8):
        for i in range(variants):
            var variant = (i + block) % variants
            a.synchronize()
            b.synchronize()
            var start = perf_counter_ns()
            for _ in range(reps if block else 4):
                step(variant)
            a.synchronize()
            if variant == variants - 1 or variants == 2:
                b.synchronize()
            var elapsed = perf_counter_ns() - start
            if block:
                print(
                    "time",
                    title,
                    variant,
                    block,
                    Float64(elapsed) / Float64(reps) * 1e-3,
                    sep=",",
                )


def report(title: String, label: StringSpan, pair: GradientPair):
    print(
        "buffers",
        title,
        label,
        Int(pair.uses_peer()),
        pair.exchanges(),
        pair.transfer_bytes(),
        pair.device_bytes(),
        pair.staged_bytes(),
        sep=",",
    )


def gradients(
    a: Device,
    b: Device,
    title: String,
    method: StringSpan,
    parts: Int,
    width: Int,
    reps: Int,
) raises:
    var left = [F.full([width], 1, a, requires_grad=True) for _ in range(parts)]
    var right = [
        F.full([width], 1, b, requires_grad=True) for _ in range(parts)
    ]
    var direct = GradientPair(left, right, method=method, pack=False)
    var packed = GradientPair(left, right, method=method, pack=True)
    for i in range(parts):
        left[i].backward(F.full([width], Float64(i), a))
        right[i].backward(F.full([width], Float64(i + 2), b))

    def step(v: Int) raises {mut direct, mut packed}:
        if v:
            packed.average()
        else:
            direct.average()

    blocks(a, b, title, 2, reps, step)
    for i in range(parts):
        var x = left[i].grad().values()
        var y = right[i].grad().values()
        for j in range(width):
            if x[j] != Float32(i + 1) or x[j] != y[j]:
                raise Error("Failed gradient check")
    report(title, "direct", direct)
    report(title, "packed", packed)


struct Model(Movable):
    var x: F
    var weights: List[F]

    def __init__(
        out self, device: Device, rows: Int, width: Int, start: Int
    ) raises:
        var inputs = RNG(10)
        inputs.state += UInt64(width * start) * RNG.STEP
        self.x = inputs.uniform(
            [rows, width], -1, 1, device, requires_grad=False
        )
        var rng = RNG(11)
        var scale = sqrt(3.0 / Float64(width))
        self.weights = []
        for _ in range(2):
            self.weights.append(
                rng.uniform([width, width], -scale, scale, device)
            )
            self.weights.append(F.full([width], 0, device, requires_grad=True))

    def loss(self) raises -> F:
        var y = self.x.matmul(
            self.weights[0], bias=self.weights[1].copy()
        ).relu()
        return mse_loss(
            y.matmul(self.weights[2], bias=self.weights[3].copy()), self.x
        )

    def backward(self) raises:
        for p in self.weights:
            p.zero_grad()
        self.loss().backward()


def train[
    All: def() raises, One: def() raises, A: def() raises, B: def() raises
](
    a: Device,
    b: Device,
    title: String,
    reps: Int,
    full: Model,
    half: Model,
    left: Model,
    right: Model,
    mut pair: GradientPair,
    whole_step: All,
    one_step: One,
    left_step: A,
    right_step: B,
) raises:
    var total = SGD(full.weights, lr=0.1)
    var single = SGD(half.weights, lr=0.1)
    var first = SGD(left.weights, lr=0.1)
    var second = SGD(right.weights, lr=0.1)
    var original = full.loss().item()

    def step(
        v: Int,
    ) raises {mut pair, mut total, mut single, mut first, mut second, imm}:
        if v == 0:
            whole_step()
            total.step()
        elif v == 1:
            one_step()
            single.step()
        else:
            left_step()
            right_step()
            pair.average()
            first.step()
            second.step()

    blocks(a, b, title, 3, reps, step)
    report(title, "pair", pair)
    var delta = Float32(0)
    for i in range(len(full.weights)):
        var x = full.weights[i].values()
        var y = left.weights[i].values()
        var z = right.weights[i].values()
        for j in range(len(x)):
            if not isfinite(x[j]) or not isfinite(y[j]) or y[j] != z[j]:
                raise Error("Nonfinite weights or replica drift")
            delta = max(delta, abs(x[j] - y[j]))
    var final = full.loss().item()
    var combined = (left.loss().item() + right.loss().item()) * 0.5
    print("loss", title, original, final, combined, delta, sep=",")
    if not (
        final < original
        and combined < original
        and abs(final - combined) < 1e-4
        and delta < 1e-4
    ):
        raise Error("Training diverged from full batch")


def benchmark(
    a: Device,
    b: Device,
    title: String,
    method: StringSpan,
    rows: Int,
    width: Int,
    reps: Int,
    graph: Bool,
    pack: Bool,
) raises:
    var full = Model(a, rows, width, 0)
    var half = Model(a, rows // 2, width, 0)
    var left = Model(a, rows // 2, width, 0)
    var right = Model(b, rows // 2, width, rows // 2)
    var pair = GradientPair(
        left.weights, right.weights, method=method, pack=pack
    )

    def backward_all() raises {imm}:
        full.backward()

    def backward_half() raises {imm}:
        half.backward()

    def backward_left() raises {imm}:
        left.backward()

    def backward_right() raises {imm}:
        right.backward()

    if graph:
        var all_graph = a.capture(backward_all)
        var half_graph = a.capture(backward_half)
        var left_graph = a.capture(backward_left)
        var right_graph = b.capture(backward_right)

        def run_all() raises {imm}:
            all_graph.replay()

        def run_half() raises {imm}:
            half_graph.replay()

        def run_left() raises {imm}:
            left_graph.replay()

        def run_right() raises {imm}:
            right_graph.replay()

        train(
            a,
            b,
            title,
            reps,
            full,
            half,
            left,
            right,
            pair,
            run_all,
            run_half,
            run_left,
            run_right,
        )
    else:
        train(
            a,
            b,
            title,
            reps,
            full,
            half,
            left,
            right,
            pair,
            backward_all,
            backward_half,
            backward_left,
            backward_right,
        )


def main() raises:
    var args = argv()
    if len(args) != 8:
        raise Error(
            "Expected ordinal auto|peer|staged gradients|graph|eager"
            " rows_or_parts width reps pack_0_or_1"
        )
    var other = Int(args[1])
    var method = String(args[2])
    var name = String(args[3])
    var rows = Int(args[4])
    var width = Int(args[5])
    var reps = Int(args[6])
    var pack = Int(args[7])
    if (
        name not in ("gradients", "graph", "eager")
        or rows <= 0
        or width <= 0
        or reps <= 0
        or pack not in (0, 1)
    ):
        raise Error("Check the benchmark arguments")
    if (
        width > Int.max // rows
        or width > Int.max // width
        or (name != "gradients" and rows % 2)
    ):
        raise Error("Need valid dimensions and two equal shards")
    var title = String(t"{other},{method},{name},{rows},{width},{reps},{pack}")
    var a = Device.gpu(cache_bytes=512 << 20)
    var b = Device.gpu(other, cache_bytes=512 << 20)
    if name == "gradients":
        gradients(a, b, title, method, rows, width, reps)
    else:
        benchmark(
            a, b, title, method, rows, width, reps, name == "graph", Bool(pack)
        )

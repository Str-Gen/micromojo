"""Compare one and two GPU JEPA updates at fixed global batch size."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.testing import assert_equal
from micromojo import AdamW, Device, LAMB, update_ema
from micromojo.nn import smooth_l1_loss
from data_parallel import blocks, report
from gradient_pair import GradientPair
from jepa import MaskedPrediction, PatchEncoder, PatchGrid
from jepa_steps import sample
from ramp_common import F32


struct Shard(Movable):
    var x: F32
    var model: MaskedPrediction
    var teacher: PatchEncoder
    var online: List[F32]
    var frozen: List[F32]
    var result: ArcPointer[List[F32]]

    def __init__(out self, d: Device, grid: PatchGrid, first: Int, stop: Int, total: Int, width: Int) raises:
        var x, model = sample(d, grid, first, stop, total, width)
        self.x = x^
        self.model = model^
        self.teacher = self.model.encoder.frozen()
        self.online = self.model.encoder.parameters()
        self.frozen = self.teacher.parameters()
        self.result = ArcPointer(List[F32]())

    def compute(self) raises:
        var y = self.teacher.targets(self.x, self.model.mask)
        var pred = self.model(self.x)
        var loss = smooth_l1_loss(pred, y)
        self.result[].extend([y.detach(), pred.detach(), loss.detach()])
        loss.backward()

    def update(self, mut opt: LAMB) raises:
        opt.step()
        update_ema(self.frozen, self.online, 0.99)


def compare(full: F32, left: F32, right: F32, *, join: Bool = False) raises -> Float32:
    var actual = left.values()
    if join:
        actual.extend(right.values())
    else:
        assert_equal(actual, right.values())
    var expected = full.values()
    assert_equal(len(actual), len(expected))
    var worst = Float32(0)
    for i in range(len(actual)):
        var error = abs(expected[i] - actual[i])
        if not (error <= 2e-5 + 2e-4 * abs(expected[i])):
            raise Error(String(t"mismatch at {i}: {expected[i]} vs {actual[i]}"))
        worst = max(worst, error)
    return worst


def main() raises:
    var args = argv()
    var method = String(args[1]) if len(args) > 1 else "auto"
    var side = Int(args[2]) if len(args) > 2 else 24
    var batch = Int(args[3]) if len(args) > 3 else 8
    var reps = Int(args[4]) if len(args) > 4 else 16
    var width = Int(args[5]) if len(args) > 5 else 128
    if len(args) > 6 or side < 2 or side % 2 or batch < 2 or reps < 0 or width <= 0 or width % 64:
        raise Error(
            "usage: jepa-pair [auto|peer|staged] [even side] [global batch >= 2] "
            "[reps, 0 to verify] [encoder width, multiple of 64]"
        )
    var a = Device.gpu(0, cache_bytes=256 << 20)
    var b = Device.gpu(1, cache_bytes=256 << 20)
    var grid = PatchGrid(1, side, side)
    var n = batch // 2
    var whole = Shard(a, grid, 0, batch, batch, width)
    var left = Shard(a, grid, 0, n, batch, width)
    var right = Shard(b, grid, n, batch, batch, width)
    var opt = AdamW(whole.model.parameters(), lr=1e-4)
    var first = AdamW(left.model.parameters(), lr=1e-4)
    var second = AdamW(right.model.parameters(), lr=1e-4)
    var pair = GradientPair(first.params, second.params, method=method)

    def full() raises {imm}:
        whole.compute()

    def one() raises {imm}:
        left.compute()

    def two() raises {imm}:
        right.compute()

    # Each stream records a fresh backward into empty gradient slots.
    # Replay overwrites the same buffers even after the in-place reduction.
    var all_graph = a.capture(full)
    var left_graph = a.capture(one)
    var right_graph = b.capture(two)

    def step(v: Int) raises {mut opt, mut first, mut second, mut pair, imm}:
        if v:
            left_graph.replay()
            right_graph.replay()
            pair.average(n, batch - n)
            left.update(first)
            right.update(second)
        else:
            all_graph.replay()
            whole.update(opt)

    var title = String(t"jepa,{method},{grid.size()},{batch},{reps}")
    if len(args) > 5:
        title += String(t",{width}")
    for update in range(1, 3):
        step(0)
        step(1)
        var worst = Float32(0)
        for i in range(2):
            worst = max(worst, compare(whole.result[][i], left.result[][i], right.result[][i], join=True))
        var local = (left.result[][2].item() * Float32(n) + right.result[][2].item() * Float32(batch - n)) / Float32(batch)
        if not (abs(whole.result[][2].item() - local) < 2e-6):
            raise Error("local means disagree with the global loss")
        for i in range(len(opt.params)):
            worst = max(worst, compare(opt.params[i].grad(), first.params[i].grad(), second.params[i].grad()))
            worst = max(worst, compare(opt.params[i], first.params[i], second.params[i]))
            worst = max(worst, compare(opt.m[i], first.m[i], second.m[i]))
            worst = max(worst, compare(opt.v[i], first.v[i], second.v[i]))
        for i in range(len(whole.frozen)):
            worst = max(worst, compare(whole.frozen[i], left.frozen[i], right.frozen[i]))
        print("verified", title, update, worst, sep=",")
    if reps:
        blocks(a, b, title, 2, reps, step)
    report(title, "pair", pair)
    for shard in [whole.result.copy(), left.result.copy(), right.result.copy()]:
        if not isfinite(shard[][2].item()):
            raise Error("nonfinite final loss")
    for i in range(len(first.params)):
        assert_equal(first.params[i].values(), second.params[i].values())

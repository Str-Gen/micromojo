"""Time one versus two GPU LeJEPA updates with the same global characteristic function."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.testing import assert_equal, assert_true
from flywheel import DeviceLink, LinkMethod
from micromojo import AdamW, Device, RNG
from data_parallel import blocks, report
from gradient_pair import GradientPair
from jepa import PatchGrid, patchify
from jepa_pair import compare
from lejepa import LeJEPA, local_crops
from sketch_pair import SketchShard, exchange, resample
from ramp_common import F32, I32


def network(d: Device, sketches: Int, state: UInt64) raises -> LeJEPA:
    var rng = RNG()
    rng.state = state
    return LeJEPA(PatchGrid(1, 4, 4), 48, 128, 128, sketches, d, rng)


def main() raises:
    var args = argv()
    var method = String(args[1]) if len(args) > 1 else "auto"
    var policy = String(args[2]) if len(args) > 2 else "moments"
    var batch = Int(args[3]) if len(args) > 3 else 32
    var sketches = Int(args[4]) if len(args) > 4 else 256
    var reps = Int(args[5]) if len(args) > 5 else 8
    var multi = len(args) == 7 and args[6] == "crops"
    if ((len(args) > 6 and not multi) or policy not in ["moments", "features"]
        or batch < 2 or sketches < 1 or reps < 0):
        raise Error(
            "usage: lejepa-pair [auto|peer|staged] [moments|features] "
            "[global batch >= 2] [directions] [reps, 0 to verify] [crops]"
        )
    var a = Device.gpu(0, cache_bytes=256 << 20)
    var b = Device.gpu(1, cache_bytes=256 << 20)
    var n = batch // 2
    var rng = RNG(712)
    var images = rng.uniform([batch, 16, 16, 3], -1, 1, a, requires_grad=False)
    var flip = I32([Int32(15 - i) for i in range(16)], [16], a)
    var other = images.gather(flip, axis=2) * 0.8 + 0.1
    var views = F32.stack([patchify(images, 4), patchify(other, 4)])
    var xa = views.narrow(1, 0, n)
    var xb = views.narrow(1, n, batch - n).to(b)
    var student_a = network(a, sketches, rng.state)
    var student_b = network(b, sketches, rng.state)
    var whole = LeJEPA(PatchGrid(1, 4, 4), 48, 128, 128, sketches, a, rng)
    var crops = local_crops(images, 4) if multi else views.copy()
    var ca = crops.narrow(1, 0, n) if multi else xa.copy()
    var cb = crops.narrow(1, n, batch - n).to(b) if multi else xb.copy()
    var pa = PatchGrid(1, 2, 2).positions(128, a) if multi else whole.encoder.position.copy()
    var pb = pa.to(b) if multi else student_b.encoder.position.copy()
    var split_rng = RNG()
    split_rng.state = rng.state
    var moments = policy == "moments"
    var count = 8 if multi else 2
    var left = SketchShard(student_a.regularizer, n, batch - n, first=True, moments=moments, views=count, global_views=2)
    var right = SketchShard(student_b.regularizer, batch - n, n, first=False, moments=moments, views=count, global_views=2)
    var link = DeviceLink[.float32](a.gpu_context(), b.gpu_context(), method=LinkMethod.parse(method))
    var opt = AdamW(whole.parameters(), lr=1e-4)
    var first = AdamW(student_a.parameters(), lr=1e-4)
    var second = AdamW(student_b.parameters(), lr=1e-4)
    var pair = GradientPair(first.params, second.params, method=method)
    var weights = F32([0.95, 0.05], [2], a)
    var result = ArcPointer(List[F32]())

    def full() raises {imm}:
        var terms = whole.loss(whole.project_crops(views, crops, pa), 2) if multi else whole(views)
        result[].append(terms.detach())
        terms.backward(weights)

    def send_a() raises {imm}:
        left.prepare(student_a.project_crops(xa, ca, pa) if multi else student_a.project(xa))

    def send_b() raises {imm}:
        right.prepare(student_b.project_crops(xb, cb, pb) if multi else student_b.project(xb))

    def finish_a() raises {imm}:
        left.backward()

    def finish_b() raises {imm}:
        right.backward()

    var all_graph = a.capture(full)
    var before_a = a.capture(send_a)
    var before_b = b.capture(send_b)
    var after_a = a.capture(finish_a)
    var after_b = b.capture(finish_b)

    def step(v: Int) raises {mut rng, mut split_rng, mut opt, mut first, mut second, mut pair, mut link, imm}:
        if v:
            resample(left, right, split_rng)
            before_a.replay()
            before_b.replay()
            exchange(link, left, right)
            after_a.replay()
            after_b.replay()
            pair.average(n, batch - n)
            first.step()
            second.step()
        else:
            whole.regularizer.resample(rng)
            all_graph.replay()
            opt.step()

    var model = "lejepa-crops" if multi else "lejepa"
    var title = String(t"{model},{method},{policy},{batch},{sketches},{reps}")
    for update in range(1, 3):
        step(0)
        step(1)
        assert_equal(rng.state, split_rng.state)
        assert_equal(left.sketch.directions.values(), whole.regularizer.directions.values())
        assert_equal(right.sketch.directions.values(), whole.regularizer.directions.values())
        var expected = result[][0].values()
        var x = left.terms().values()
        var y = right.terms().values()
        var avg = (x[0] * Float32(n) + y[0] * Float32(batch - n)) / Float32(batch)
        assert_true(abs(avg - expected[0]) <= 2e-5 + 2e-4 * abs(expected[0]))
        assert_equal(x[1], y[1])
        assert_true(abs(x[1] - expected[1]) <= 2e-5 + 2e-4 * abs(expected[1]))
        var worst = Float32(0)
        for i in range(len(opt.params)):
            worst = max(worst, compare(opt.params[i].grad(), first.params[i].grad(), second.params[i].grad()))
            worst = max(worst, compare(opt.params[i], first.params[i], second.params[i]))
            worst = max(worst, compare(opt.m[i], first.m[i], second.m[i]))
            worst = max(worst, compare(opt.v[i], first.v[i], second.v[i]))
        print("verified", title, update, abs(avg - expected[0]), abs(x[1] - expected[1]), worst, sep=",")
    if reps:
        blocks(a, b, title, 2, reps, step)
    report(title, "gradients", pair)
    print("loss-bytes", title, 4 * (left._receive.numel() + right._receive.numel()), link.staged_bytes(), sep=",")
    for tensor in [result[][0].copy(), left.terms(), right.terms()]:
        for value in tensor.values():
            if not isfinite(value):
                raise Error("nonfinite final loss")
    for i in range(len(first.params)):
        assert_equal(first.params[i].values(), second.params[i].values())

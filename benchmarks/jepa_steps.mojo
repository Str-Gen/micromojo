"""Resident I-JEPA inference and complete AdamW + momentum encoder steps."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.time import perf_counter_ns

from micromojo import AdamW, Device, LAMB, RNG, update_ema
from micromojo.nn import smooth_l1_loss
from jepa import BlockMask, MaskedPrediction, PatchGrid
from ramp_common import F32
from steps import COMPUTE, save, windows


def sample(
    d: Device, grid: PatchGrid, first: Int, stop: Int, total: Int, width: Int = 128, blocks: Int = 2,
) raises -> Tuple[F32, MaskedPrediction]:
    """Draw this shard's patches and start all weights at the same global RNG offset."""
    var hidden = [grid.quadrant(b % 4) + grid.quadrant(3 - b % 4) for b in range(first, stop)]
    var mask = BlockMask(d, grid.size(), hidden, blocks)
    var rng = RNG(42)
    var stride = UInt64(grid.size() * 48) * RNG.STEP
    rng.state += UInt64(first) * stride
    var x = rng.uniform([stop - first, grid.size(), 48], -1, 1, d, requires_grad=False)
    rng.state += UInt64(total - stop) * stride
    var model = MaskedPrediction(grid, mask, 48, width, width // 2, d, rng, heads=width // 64)
    return x^, model^


def measure(
    d: Device, side: Int, batch: Int, mode: String, full: Bool, replay: Bool, reps: Int, output: String,
    width: Int = 128, blocks: Int = 2,
) raises:
    var grid = PatchGrid(1, side, side)
    var x, model = sample(d, grid, 0, batch, batch, width, blocks)
    ref mask = model.mask
    var train = mode == "train"
    var teacher = model.encoder.frozen() if train else model.encoder.copy()
    var online = model.encoder.parameters()
    var frozen = teacher.parameters()
    var params = model.parameters()
    var opt: Optional[LAMB] = None
    if train:
        opt = AdamW(params, lr=1e-4)
    var result = ArcPointer(List[F32]())
    var variant = "full" if full else "selected"
    var tag = "bf16-" if COMPUTE == DType.bfloat16 else ""
    var group = "" if blocks == 2 else String(t"{blocks}x-")
    var label = String(t"{mode},{batch},{grid.size()},{tag}{group}{variant}")

    def compute() raises {imm}:
        result[].clear()
        if train:
            var target = teacher.targets[COMPUTE](x, mask, full=full)
            var pred = model.predict[COMPUTE](x, full=full)
            var loss = smooth_l1_loss(pred, target)
            if output:
                result[].extend([target.detach(), pred.detach()])
            result[].append(loss.detach())
            loss.backward()
        else:
            with d.no_grad():
                var y = model.encoder[COMPUTE](x) if mode == "encoder" else model.predict[COMPUTE](x, full=full)
                if y.requires_grad() or len(y.node[].parents) or y.device() != d:
                    raise Error("wrong inference tracking or device")
                result[].append(y^)

    def evaluate[Run: def() raises](run: Run, setup: Int) raises {mut opt, imm}:
        def step() raises {mut opt, imm}:
            # Empty gradient slots at capture make replay overwrite the
            # gradients. AdamW advances its beta powers on the host.
            if train and not replay:
                opt.value().zero_grad()
            run()
            if train:
                opt.value().step()
                update_ema(frozen, online, 0.99)

        if not reps:
            # The live allocation probe observes two training updates
            # or one no-grad forward, without timing or host copies.
            for _ in range(2 if train else 1):
                step()
            return
        if output:
            for i in range(1, 3 if train else 2):
                step()
                var values = result[].copy()
                if train:
                    ref state = opt.value()
                    for j in range(len(params)):
                        values.extend([params[j].grad(), state.m[j].copy(), state.v[j].copy(), params[j].detach()])
                    values.extend(frozen.copy())
                save(String(t"{output}/{mode}-{i}.bin"), values)
            return
        windows(d, label, reps, step, setup)
        var sample = result[][0].square().mean().item()
        if not isfinite(sample):
            raise Error("nonfinite JEPA output")
        print(label, "mean_square", sample, sep=",")

    if replay:
        d.synchronize()
        var start = perf_counter_ns()
        var graph = d.capture(compute)
        var setup = perf_counter_ns() - start

        def play() raises {imm}:
            graph.replay()

        evaluate(play, setup)
    else:
        evaluate(compute, 0)


def main() raises:
    var args = argv()
    var target = String(args[1]) if len(args) > 1 else ""
    var reps = Int(args[2]) if len(args) > 2 else 4
    var side = Int(args[3]) if len(args) > 3 else 14
    var batch = Int(args[4]) if len(args) > 4 else 4
    var variant = String(args[5]) if len(args) > 5 else "both"
    var scaled = len(args) > 6 and args[6] == "--width"
    if scaled and len(args) == 7:
        raise Error("--width needs a positive multiple of 64")
    var width = Int(args[7]) if scaled else 128
    var path = 8 if scaled else 6
    var blocks = 2
    if len(args) > path and args[path] == "--blocks":
        if len(args) == path + 1:
            raise Error("--blocks needs a divisor of half the patch count")
        blocks = Int(args[path + 1])
        path += 2
    var output = String(args[path]) if len(args) > path else ""
    if (
        len(args) > path + 1 or target not in ["cpu", "gpu", "replay"] or min(reps, side, batch, width) < 1
        or side % 2 or width % 64 or blocks < 1 or (side * side // 2) % blocks
        or variant not in ["both", "selected", "full"] or (output and variant == "both")
    ):
        raise Error(
            "usage: jepa-steps cpu|gpu|replay [reps] [even grid side] [batch] "
            "[both|full|selected] [--width multiple-of-64] [--blocks count] [snapshot dir]"
        )
    var d = Device(gpu=target != "cpu", cache_bytes=256 << 20)
    for mode in ["encoder", "predict", "train"]:
        for full in [True, False]:
            # The unmasked encoder always uses every query.
            if variant == "both" and mode == "encoder" and not full:
                continue
            if variant != "both" and full != (variant == "full"):
                continue
            measure(d, side, batch, mode, full, target == "replay", reps, output, width, blocks)

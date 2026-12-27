"""Time a fresh SIGReg sketch on every LeJEPA update, including the draw."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.time import perf_counter_ns

from micromojo import AdamW, Device, RNG
from jepa import PatchGrid, patchify
from lejepa import LeJEPA, local_crops
from ramp_common import F32, I32
from steps import save, windows


def measure(d: Device, batch: Int, sketches: Int, reps: Int, output: String, multi: Bool) raises:
    var rng = RNG(712)
    var images = rng.uniform([batch, 16, 16, 3], -1, 1, d, requires_grad=False)
    var flip = I32([Int32(15 - i) for i in range(16)], [16], d)
    var other = images.gather(flip, axis=2) * 0.8 + 0.1
    var views = F32.stack([patchify(images, 4), patchify(other, 4)])
    var model = LeJEPA(PatchGrid(1, 4, 4), 48, 128, 128, sketches, d, rng)
    var crops = local_crops(images, 4) if multi else views.copy()
    var positions = PatchGrid(1, 2, 2).positions(128, d) if multi else model.encoder.position.copy()
    var opt = AdamW(model.parameters(), lr=1e-4)
    var weights = F32([0.95, 0.05], [2], d)
    var result = ArcPointer(List[F32]())

    def compute() raises {imm}:
        var terms = model.loss(model.project_crops(views, crops, positions), 2) if multi else model(views)
        var loss = (terms * weights).sum()
        result[].extend([terms.detach(), loss.detach()])
        loss.backward()

    d.synchronize()
    var start = perf_counter_ns()
    var graph = d.capture(compute)
    var setup = perf_counter_ns() - start
    if not reps:
        # One byte view per allocation recorded by Device.alloc. Inputs,
        # model state and the separate redraw are outside this recording.
        var storage = 0
        for buf in graph._buffers[]:
            storage += len(buf)
        print(batch, sketches, len(graph._buffers[]), storage, sep=",")
        return

    def redraw() raises {mut rng, imm}:
        model.regularizer.resample(rng)

    def update() raises {mut rng, mut opt, imm}:
        # Capture uses a fixed address for directions and overwrites
        # empty gradient slots. Draw from a new seed on every step.
        redraw()
        graph.replay()
        opt.step()

    if output:
        for i in range(1, 3):
            update()
            var values: List[F32] = [model.regularizer.directions.copy(), result[][0].copy(), result[][1].copy()]
            for j in range(len(opt.params)):
                values.extend([opt.params[j].grad(), opt.m[j].copy(), opt.v[j].copy(), opt.params[j].detach()])
            save(String(t"{output}/{sketches}-{i}.bin"), values)
        return
    windows(d, String(t"{sketches},train"), reps, update, setup)
    var final = result[][1].item()
    if not isfinite(final):
        raise Error("nonfinite LeJEPA loss")
    print(sketches, "train", "loss", final, sep=",")
    windows(d, String(t"{sketches},draw"), reps, redraw)


def main() raises:
    var args = argv()
    var reps = Int(args[1]) if len(args) > 1 else 8
    var output = String(args[2]) if len(args) > 2 else ""
    var batch = Int(args[3]) if len(args) > 3 else 32
    var multi = len(args) == 5 and args[4] == "crops"
    if reps < 0 or batch < 1 or (len(args) > 4 and not multi) or (not reps and output):
        raise Error("usage: lejepa-steps [reps, 0 for storage] [snapshot directory or empty string] [batch] [crops]")
    var d = Device.gpu(cache_bytes=128 << 20)
    for count in [64, 256, 1024]:
        measure(d, batch, count, reps, output, multi)

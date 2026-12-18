"""MNIST training and evaluation for the xmojo notebook. Build with -I . -I examples."""

from std.os import getenv
from std.sys import argv
from std.time import perf_counter_ns
from micromojo import AdamW, Device, RNG, Tensor, cross_entropy
from mnist import LinearModel, batch, read_idx

comptime F = Tensor[DType.float32]
comptime I = Tensor[DType.int32]
comptime B = 128
comptime EVAL_BATCH = 500


def elapsed_ms(device: Device, start: Int) raises -> Float64:
    device.synchronize()
    return Float64(perf_counter_ns() - start) / 1e6


def train(model: LinearModel, device: Device, path: String, steps: Int, replay: Bool) raises:
    var images = read_idx(path + "/train-images-idx3-ubyte", 16)
    var labels = read_idx(path + "/train-labels-idx1-ubyte", 8)
    if len(labels) != 60000 or len(images) != 60000 * 784:
        raise Error("Expected the uncompressed MNIST training set")
    var rng = RNG(1)
    var order = rng.permutation(len(labels))
    var opt = AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    var x = F.full([B, 1, 28, 28], 0, device)
    var y = I.full([B], 0, device)
    var loss = F.full([], 0, device)

    def forward_backward() raises {imm}:
        var objective = cross_entropy(model(x), y)
        loss.assign(objective.detach())
        objective.backward()

    def loop[Step: def() raises](var update: Step) raises {mut opt, mut order, mut rng, imm}:
        device.synchronize()
        var start = perf_counter_ns()
        for step in range(steps):
            var offset = (step % (len(labels) // B)) * B
            if step > 0 and offset == 0:
                order = rng.permutation(len(labels))
            var xy = batch(images, labels, order[offset : offset + B], device)
            x.assign(xy[0])
            y.assign(xy[1])
            if not replay:
                opt.zero_grad()
            update()
            # AdamW advances its bias correction on the host.
            opt.step()
            if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
                print("Step", step + 1, "  batch loss", loss.item())
        print("Train ms", elapsed_ms(device, start))

    if replay:
        # Capture with empty gradient slots so each replay overwrites them.
        device.synchronize()
        var start = perf_counter_ns()
        var graph = device.capture(forward_backward)
        print("Train capture ms", elapsed_ms(device, start))

        def recorded() raises {imm}:
            graph.replay()

        loop(recorded)
    else:
        loop(forward_backward)


def evaluate(model: LinearModel, device: Device, path: String, replay: Bool) raises:
    var images = read_idx(path + "/t10k-images-idx3-ubyte", 16)
    var labels = read_idx(path + "/t10k-labels-idx1-ubyte", 8)
    if len(labels) != 10000 or len(images) != 10000 * 784:
        raise Error("Expected the uncompressed MNIST test set")
    var x = F.full([EVAL_BATCH, 1, 28, 28], 0, device)
    var scores = F.full([EVAL_BATCH, 10], 0, device)

    def forward() raises {imm}:
        scores.assign(model(x))

    def test[Predict: def() raises](var predict: Predict) raises {imm}:
        device.synchronize()
        var start = perf_counter_ns()
        var correct = 0
        for offset in range(0, len(labels), EVAL_BATCH):
            var rows = [offset + i for i in range(EVAL_BATCH)]
            x.assign(batch(images, labels, rows, device)[0])
            predict()
            var logits = scores.values()
            for r in range(EVAL_BATCH):
                var best = 0
                for c in range(1, 10):
                    if logits[r * 10 + c] > logits[r * 10 + best]:
                        best = c
                correct += Int(best == Int(labels[offset + r]))
        print("Eval ms", elapsed_ms(device, start))
        print("Test accuracy", Float64(correct) / 100, "%  correct", correct)

    with device.no_grad():
        if replay:
            device.synchronize()
            var start = perf_counter_ns()
            var graph = device.capture(forward)
            print("Eval capture ms", elapsed_ms(device, start))

            def recorded() raises {imm}:
                graph.replay()

            test(recorded)
        else:
            test(forward)


def main() raises:
    var args = argv()
    if len(args) != 3 or String(args[1]) not in ["cpu", "gpu", "replay"]:
        raise Error("usage: mnist-modes cpu|gpu|replay steps")
    var steps = Int(args[2])
    if steps < 1:
        raise Error("steps must be positive")
    var path = getenv("MNIST_DIR", getenv("HOME") + "/.cache/micromojo/mnist")
    var device = Device(gpu=args[1] != "cpu", cache_bytes=128 << 20)
    var replay = args[1] == "replay"
    print(device.name(), "replay" if replay else "eager")
    var rng = RNG(0)
    var model = LinearModel(device, rng)
    train(model, device, path, steps, replay)
    evaluate(model, device, path, replay)

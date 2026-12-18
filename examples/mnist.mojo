"""End-to-end MNIST: a linear classifier and a small CNN, on CPU or GPU.

    pixi run mnist -- [linear|cnn] [cpu|gpu] [steps] [max_norm]

Reads the four IDX files from `$MNIST_DIR` (default ~/.cache/micromojo/mnist).
"""

from std.os import getenv
from std.sys import argv
from std.sys.defines import is_defined
from std.time import perf_counter_ns

from micromojo import AdamW, Conv2d, Device, Linear, RNG, Tensor, clip_grad_norm, cross_entropy, max_pool2d

comptime F32 = Tensor[DType.float32]
comptime COMPUTE = DType.bfloat16 if is_defined["BF16"]() else DType.float32


trait Model:
    def __call__(self, x: F32) raises -> F32:
        ...

    def parameters(self) -> List[F32]:
        ...


struct LinearModel(Model):
    var fc: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.fc = Linear(784, 10, device, rng)

    def __call__(self, x: F32) raises -> F32:
        return self.fc[COMPUTE](x.flatten())

    def parameters(self) -> List[F32]:
        return self.fc.parameters()


struct CNN(Model):
    var c1: Conv2d
    var c2: Conv2d
    var fc: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.c1 = Conv2d(1, 16, 3, device, rng)
        self.c2 = Conv2d(16, 32, 3, device, rng)
        self.fc = Linear(32 * 5 * 5, 10, device, rng)

    def __call__(self, x: F32) raises -> F32:
        var features = self.c1[COMPUTE, combine=F32.add_relu, nhwc_output=True](x)
        var h = max_pool2d[nhwc_input=True](features)
        h = max_pool2d(self.c2[COMPUTE, combine=F32.add_relu](h))
        return self.fc[COMPUTE](h.flatten())

    def parameters(self) -> List[F32]:
        var p = self.c1.parameters()
        p.extend(self.c2.parameters())
        p.extend(self.fc.parameters())
        return p^


def read_idx(path: String, header: Int) raises -> List[UInt8]:
    with open(path, "r") as f:
        var data = f.read_bytes()
        return List[UInt8](data[header:])


def batch(
    images: List[UInt8], labels: List[UInt8], rows: Span[Int, _], device: Device
) raises -> Tuple[F32, Tensor[DType.int32]]:
    var x = List[Float32](capacity=len(rows) * 784)
    var y = List[Int32](capacity=len(rows))
    for r in rows:
        for j in range(784):
            x.append(Float32(images[r * 784 + j]) / 255)
        y.append(Int32(labels[r]))
    return (F32(x, [len(rows), 1, 28, 28], device), Tensor[DType.int32](y, [len(rows)], device))


def train[M: Model](
    model: M, device: Device, steps: Int, dir: String, max_norm: Optional[Float32] = None
) raises:
    var train_x = read_idx(dir + "/train-images-idx3-ubyte", 16)
    var train_y = read_idx(dir + "/train-labels-idx1-ubyte", 8)
    var test_x = read_idx(dir + "/t10k-images-idx3-ubyte", 16)
    var test_y = read_idx(dir + "/t10k-labels-idx1-ubyte", 8)
    var rng = RNG(1)
    var opt = AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    comptime B = 128
    var order = rng.permutation(len(train_y))
    var start = perf_counter_ns()
    for step in range(steps):
        var offset = (step * B) % (len(order) - B)
        var xy = batch(train_x, train_y, order[offset : offset + B], device)
        var loss = cross_entropy(model(xy[0]), xy[1])
        opt.zero_grad()
        loss.backward()
        if case .Some(limit) = max_norm:
            _ = clip_grad_norm(opt.params, limit)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            print("step", step, "loss", loss.item())
    device.synchronize()
    var seconds = Float64(perf_counter_ns() - start) / 1e9
    var correct = 0
    comptime N = 2000
    with device.no_grad():
        for s in range(0, N, 500):
            var xy = batch(test_x, test_y, [i for i in range(s, s + 500)], device)
            var prediction = model(xy[0])
            if prediction.requires_grad():
                raise Error("evaluation retained a graph")
            var logits = prediction.values()
            for r in range(500):
                var best = 0
                for c in range(10):
                    if logits[r * 10 + c] > logits[r * 10 + best]:
                        best = c
                correct += Int(best == Int(test_y[s + r]))
    print("test accuracy", Float64(correct) / N, "train", steps, "steps in", seconds, "s")


def main() raises:
    var args = argv()
    var kind = String(args[1]) if len(args) > 1 else "linear"
    var backend = String(args[2]) if len(args) > 2 else "cpu"
    if kind not in ["linear", "cnn"] or backend not in ["cpu", "gpu"] or len(args) > 5:
        raise Error("usage: mnist [linear|cnn] [cpu|gpu] [steps] [max_norm]")
    var device = Device(gpu=backend == "gpu", cache_bytes=128 << 20)
    var steps = Int(args[3]) if len(args) > 3 else 300
    var max_norm: Optional[Float32] = None
    if len(args) > 4:
        max_norm = Float32(Float64(args[4]))
    var dir = getenv("MNIST_DIR", getenv("HOME") + "/.cache/micromojo/mnist")
    var rng = RNG(0)
    print(kind, "on", device.name(), "compute", COMPUTE)
    if kind == "cnn":
        train(CNN(device, rng), device, steps, dir, max_norm)
    else:
        train(LinearModel(device, rng), device, steps, dir, max_norm)

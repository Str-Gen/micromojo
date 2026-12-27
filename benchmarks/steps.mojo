"""Resident FP32 training and inference windows. See steps.md for the workload definitions."""

from std.math import isfinite
from std.sys import argv, size_of
from std.sys.defines import is_defined
from std.time import perf_counter_ns

from micromojo import AdamW, LAMB, Conv2d, Device, RNG, Tensor, cross_entropy, max_pool2d
from micromojo import Dual, fused
from micromojo.nn import gelu, mse_loss, rms_norm, scaled_dot_product_attention, swiglu

comptime F = Tensor[.float32]
comptime I = Tensor[.int32]
comptime COMPUTE = DType.bfloat16 if is_defined["BF16"]() else DType.float32


def residual_error[dt: DType, w: Int](z: Dual[dt, w], x: Dual[dt, w]) -> Dual[dt, w]:
    var diff = (z + x).relu() - x
    return diff * diff


struct Workload(Movable):
    var name: String
    var x: F
    var y: I
    var mask: F
    var weights: List[F]

    def __init__(out self, name: String, batch: Int, device: Device, train: Bool) raises:
        self.name = name.copy()
        var rng = RNG(42)
        var shape: List[Int] = [batch, 1024]
        var shapes: List[List[Int]] = [[1024, 1024]]
        var classes = 1
        self.mask = F.full([], 0, device)
        if name == "mlp" or name == "ragged":
            var odd = name == "ragged"
            var inputs = 255 if odd else 256
            var hidden = 513 if odd else 512
            classes = 257 if odd else 256
            shape = [batch, inputs]
            shapes = [[inputs, hidden], [hidden], [hidden, classes], [classes]]
        elif name == "cnn":
            classes = 10
            shape = [batch, 3, 16, 16]
            shapes = [[16, 3, 3, 3], [16], [16, classes], [classes]]
        elif name == "decoder":
            shape = [batch, 64, 128]
            shapes = [[128, 128], [128, 128], [128, 128], [128, 128], [128, 256], [128, 256], [256, 128]]
            comptime if is_defined["BASELINE"]():
                var mask = [Float32(0) if j <= i else Float32(-1e9) for i in range(64) for j in range(64)]
                self.mask = F(mask, [1, 64, 64], device)
        elif name != "block":
            raise Error("unknown workload")
        self.x = rng.uniform(shape^, -1, 1, device, requires_grad=False)
        self.y = I([Int32((i * 3 + 1) % classes) for i in range(batch)], [batch], device)
        self.weights = []
        for s in shapes:
            self.weights.append(rng.uniform(s.copy(), -0.02, 0.02, device, requires_grad=train))

    def scores(self) raises -> F:
        ref x = self.x
        ref w = self.weights
        if self.name == "block":
            return x.matmul[COMPUTE](w[0])
        if self.name == "cnn":
            var conv = Conv2d(w[0].copy(), w[1].copy(), 1, 1, 1)
            var h = max_pool2d[nhwc_input=True](conv[combine=F.add_relu, nhwc_output=True](x)).flatten(2).mean(-1)
            return h.matmul[COMPUTE](w[2], bias=w[3].copy())
        if self.name != "decoder":
            return gelu(x.matmul[COMPUTE](w[0]), bias=w[1].copy()).matmul[COMPUTE](w[2], bias=w[3].copy())

        var batch = x.shape()[0]
        var rows = rms_norm(x).reshape([-1, 128])

        var h: F
        comptime if is_defined["BASELINE"]():
            def split(weight: F) raises {imm} -> F:
                return (rows @ weight).reshape([batch, 64, 4, 32]).permute([0, 2, 1, 3]).reshape([-1, 64, 32])

            var context = scaled_dot_product_attention(split(w[0]), split(w[1]), split(w[2]), mask=self.mask.copy())
            h = context.reshape([batch, 4, 64, 32]).permute([0, 2, 1, 3]).reshape([-1, 128])
        else:
            def project(weight: F) raises {imm} -> F:
                return rows.matmul[COMPUTE](weight).reshape([batch, 64, 128])

            h = scaled_dot_product_attention(
                project(w[0]), project(w[1]), project(w[2]), causal=True, heads=4,
            ).reshape([-1, 128])

        def project_add(v: F, weight: F, var skip: F) raises -> F:
            # The original package only accepted a column bias.
            comptime if is_defined["FUSE_RESIDUAL"]():
                return v.matmul[COMPUTE](weight, bias=skip^)
            return skip + v.matmul[COMPUTE](weight)

        var residual = project_add(h, w[3], x.reshape([-1, 128]))
        var z = rms_norm(residual)
        var up = z.matmul[COMPUTE](w[4])
        var gate = z.matmul[COMPUTE](w[5])
        return project_add(swiglu(up, gate), w[6], residual^).reshape(x.shape())

    def prediction(self, scores: F) raises -> F:
        return scores.add_relu(self.x) if self.name == "block" else scores.copy()

    def forward(self) raises -> F:
        return self.prediction(self.scores())

    def objective(self, scores: F) raises -> F:
        if self.name == "block":
            return fused[residual_error, mean=True](scores, self.x)
        return self.loss(scores)

    def loss(self, prediction: F) raises -> F:
        if self.name == "block" or self.name == "decoder":
            return mse_loss(prediction, self.x)
        return cross_entropy(prediction, self.y)


def save(path: String, tensors: List[F]) raises:
    with open(path, "w") as file:
        for t in tensors:
            var data = t.values()
            # SAFETY: write exactly the initialized contiguous FP32 representation.
            file.write_bytes(Span(unsafe_ptr=data.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(data) * size_of[Float32]()))


def save_update(output: String, model: Workload, scores: F, loss: F, opt: LAMB, step: Int) raises:
    var tensors: List[F] = [model.prediction(scores.detach()), loss.detach()]
    for i in range(len(model.weights)):
        tensors.extend([model.weights[i].grad(), opt.m[i].copy(), opt.v[i].copy(), model.weights[i].detach()])
    save(String(t"{output}/{model.name}-{step}.bin"), tensors)


def windows[Step: def() raises](device: Device, label: String, reps: Int, step: Step, setup: Int = 0) raises:
    for window in range(8):
        device.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps if window else 4):
            step()
        device.synchronize()
        var ns = perf_counter_ns() - start
        if window:
            print(label, window, Float64(ns) / Float64(reps) / 1e6, sep=",")
        else:
            print(label, "warm_ms", Float64(ns + setup) / 1e6, sep=",")


def report(label: String, model: Workload, pred: F) raises:
    var value = model.loss(pred).item()
    if not isfinite(value):
        raise Error("nonfinite final loss")
    print(label, "loss", value, sep=",")


def measure(device: Device, name: String, batch: Int, train: Bool, reps: Int, output: String) raises:
    var model = Workload(name, batch, device, train)
    var mode = "train" if train else "infer"
    var label = String(t"{name},{batch},{mode}")
    if train:
        var opt = AdamW(model.weights, lr=1e-4)
        if output:
            for i in range(1, 3):
                opt.zero_grad()
                var scores = model.scores()
                if not scores.requires_grad() or scores.device() != device:
                    raise Error("wrong tracking or device")
                var loss = model.objective(scores)
                loss.backward()
                opt.step()
                save_update(output, model, scores, loss, opt, i)
            return

        def update() raises {mut opt, imm}:
            opt.zero_grad()
            model.objective(model.scores()).backward()
            opt.step()

        windows(device, label, reps, update)
    else:
        if output:
            var y = model.forward()
            if y.requires_grad() or y.device() != device or len(y.node[].parents):
                raise Error("wrong tracking or device")
            save(String(t"{output}/{name}-infer-{batch}.bin"), [y^])
            return

        def predict() raises {imm}:
            _ = model.forward()

        windows(device, label, reps, predict)
    report(label, model, model.forward())


def sweep[run: def(Device, String, Int, Bool, Int, String) thin raises](device: Device, start: Int) raises:
    var args = argv()
    var reps = Int(args[start]) if len(args) > start else 2
    var selected = String(args[start + 1]) if len(args) > start + 1 else "all"
    var output = String(args[start + 2]) if len(args) > start + 2 else ""
    var cases = ["block", "mlp", "ragged", "cnn", "decoder"]
    var batches = [1024, 1024, 127, 16, 4]
    if reps <= 0 or (selected != "all" and selected not in cases) or len(args) > start + 3:
        raise Error("invalid repetition count or workload")
    for i in range(len(cases)):
        if selected == "all" or selected == cases[i]:
            run(device, cases[i], 1, False, reps, output)
            run(device, cases[i], batches[i], False, reps, output)
            run(device, cases[i], batches[i], True, reps, output)


def main() raises:
    var args = argv()
    if len(args) < 2 or (args[1] != "cpu" and args[1] != "gpu"):
        raise Error("usage: steps cpu|gpu [reps] [all|block|mlp|ragged|cnn|decoder] [verification directory]")
    sweep[measure](Device(gpu=args[1] == "gpu", cache_bytes=128 << 20), 2)

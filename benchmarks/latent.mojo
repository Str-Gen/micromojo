"""Compare compressed attention and recurrent state with their respective oracles."""

from std.math import ceil, sqrt

from std.sys import argv
from std.time import perf_counter_ns
from micromojo import Device, RNG
from ramp_common import F32
from ramp_compressed import CompressedAttention
from ramp_latent import LatentAttention
from ramp_scan import selective_scan
from ramp_sequence import affine_scan, close


def measure[Run: def(Bool) raises -> F32](
    d: Device, length: Int, name: String, train: Bool,
    var params: List[F32], x: F32, mut rng: RNG, run: Run,
) raises:
    params.append(x.copy())
    var reference = "tree" if name == "scan" else "expanded"
    var seed = rng.uniform([length, x.shape()[2]], -1, 1, d, requires_grad=False)
    var expected = List[F32]()
    for window in range(8):
        for j in range(2):
            var dense = (j + window) % 2 == 0
            d.synchronize()
            var start = perf_counter_ns()
            if train:
                for p in params:
                    p.zero_grad()
            var y = run(dense)
            if train:
                y.backward(seed)
            d.synchronize()
            var ms = Float64(perf_counter_ns() - start) / 1e6
            if window:
                print(reference if dense else name, length, "vjp" if train else "infer", window, ms, sep=",")
            else:
                var tensors: List[F32] = [y.detach()]
                if train:
                    tensors.extend([p.grad() for p in params])
                if dense:
                    expected = tensors^
                else:
                    for i in range(len(tensors)):
                        close(tensors[i], expected[i])
                    expected.clear()
            _ = y^


def compare(d: Device, length: Int, train: Bool, method: String) raises:
    var rng = RNG(38)
    if method == "scan":
        var decay = rng.uniform([1, length, 2048], 0.25, 0.95, d, requires_grad=train)
        var data = rng.uniform(decay.shape(), -1, 1, d, requires_grad=train)

        def run_scan(tree: Bool) raises {imm} -> F32:
            var y = affine_scan(decay, data) if tree else selective_scan(decay, data)
            return y.reshape([length, 2048])

        measure(d, length, "scan", train, [decay.copy()], data, rng, run_scan)
    elif method == "compressed":
        var r = Int(ceil(sqrt(Float64(length))))
        var model = CompressedAttention(d, rng, width=64, block=r, classes=64, train=train)
        var x = rng.uniform([1, length, 64], -1, 1, d, requires_grad=train)
        var masks = model.masks(length)

        def run_compressed(dense: Bool) raises {imm} -> F32:
            return model.attend(x, masks) if dense else model(x)

        measure(d, length, "compressed", train, model.parameters(), x, rng, run_compressed)
    else:
        var model = LatentAttention(d, rng, width=128, length=length, heads=4, rank=28, classes=128, train=train)
        var x = rng.uniform([1, length, 128], -1, 1, d, requires_grad=train)
        var mask = F32(
            [Float32(0) if j <= i else Float32(-1e9) for i in range(length) for j in range(length)],
            [1, length, length], d,
        )

        def run_latent(dense: Bool) raises {imm} -> F32:
            return model.attend(x, model.cache(x), dense_mask=mask.copy()) if dense else model(x)

        measure(d, length, "latent", train, model.parameters(), x, rng, run_latent)


def main() raises:
    var args = argv()
    if len(args) not in [2, 3] or (args[1] != "cpu" and args[1] != "gpu") or (
        len(args) == 3 and args[2] != "compressed" and args[2] != "scan"
    ):
        raise Error("usage: latent cpu|gpu [compressed|scan]")
    var d = Device(gpu=args[1] == "gpu", cache_bytes=128 << 20)
    var method = String(args[2]) if len(args) == 3 else "latent"
    for length in [128, 512, 2048] if method == "compressed" else [64, 256, 1024]:
        compare(d, length, False, method)
        compare(d, length, True, method)

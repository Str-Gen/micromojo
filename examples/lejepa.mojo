"""A teacher-free LeJEPA example. Compare augmented views of the same images."""

from std.math import exp
from micromojo import Device, Dual, Linear, RNG, fused
from micromojo.nn import gelu, l2_norm
from jepa import PatchEncoder, PatchGrid
from ramp_common import F32, Model


def _sine[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x.sin()


def _cosine[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x.cos()


def _directions(width: Int, sketches: Int, d: Device, mut rng: RNG) raises -> F32:
    """Independent Gaussian columns normalized to the unit sphere."""
    if min(width, sketches) < 1:
        raise Error("need a positive feature width and projection count")
    # Preserve the pair boundary between columns when width is odd.
    var rows = rng.normal([sketches, width + width % 2], d, requires_grad=False)
    if width % 2:
        rows = rows.narrow(1, 0, width)
    return l2_norm(rows, eps=0).transpose()


struct SIGReg(Copyable):
    """Sketched isotropic Gaussian regularization over the batch of each view."""

    var directions: F32
    var frequency: F32
    var gaussian: F32
    var weights: F32

    def __init__(out self, width: Int, sketches: Int, d: Device, mut rng: RNG) raises:
        self.directions = _directions(width, sketches, d, rng)
        # Trapezoidal quadrature on [-3, 3]. The integrand is even.
        comptime knots = 17
        comptime dt = 3.0 / (knots - 1)
        var t = [Float32(i) * dt for i in range(knots)]
        var phi = [exp(-x * x / 2) for x in t]
        var w = [phi[i] * dt * Float32(1 if i == 0 or i == knots - 1 else 2) for i in range(knots)]
        self.frequency = F32(t, [knots], d)
        self.gaussian = F32(phi, [knots], d)
        self.weights = F32(w, [knots, 1], d)

    def resample(self, mut rng: RNG) raises:
        """Draw once per update. Keep the same tensor storage across captures."""
        var s = self.directions.shape()
        self.directions.assign(_directions(s[0], s[1], self.directions.device(), rng))

    def moments(self, z: F32) raises -> Tuple[F32, F32]:
        """Real and imaginary means across samples, before squaring."""
        var s = z.shape()
        if len(s) != 3 or min(s[0], s[1]) < 1 or s[2] != self.directions.shape()[0]:
            raise Error("expected nonempty [views, batch, features] matching the sketch")
        var scores = (z @ self.directions).reshape([s[0], s[1], -1, 1])
        var angle = scores * self.frequency
        return fused[_cosine](angle).mean(1), fused[_sine](angle).mean(1)

    def penalty(self, real: F32, imag: F32, batch: Int) raises -> F32:
        var error = (real - self.gaussian).square() + imag.square()
        return (error @ self.weights).mean() * Float64(batch)

    def __call__(self, z: F32) raises -> F32:
        var real, imag = self.moments(z)
        return self.penalty(real, imag, z.shape()[1])


def consistency(z: F32) raises -> F32:
    return (z - z.mean(0, keepdim=True)).square().mean()


struct LeJEPA(Model):
    """Shared patch encoder and projector. Both views receive gradients."""

    var encoder: PatchEncoder
    var up: Linear
    var down: Linear
    var regularizer: SIGReg

    def __init__(
        out self, grid: PatchGrid, inputs: Int, width: Int, features: Int, sketches: Int,
        d: Device, mut rng: RNG,
    ) raises:
        self.encoder = PatchEncoder(grid, inputs, width, 2, d, rng)
        self.up = Linear(width, 2 * width, d, rng)
        self.down = Linear(2 * width, features, d, rng)
        self.regularizer = SIGReg(features, sketches, d, rng)

    def project(self, views: F32) raises -> F32:
        var s = views.shape()
        if len(s) != 4 or s[0] < 2 or s[1] < 1:
            raise Error("expected at least two views of a batch of patch sequences")
        var x = self.encoder(views.reshape([s[0] * s[1], s[2], s[3]])).mean(1)
        return self.down(gelu(self.up(x))).reshape([s[0], s[1], -1])

    def __call__(self, views: F32) raises -> F32:
        var z = self.project(views)
        return F32.stack([consistency(z), self.regularizer(z)])

    def parameters(self) -> List[F32]:
        return self.encoder.parameters() + self.up.parameters() + self.down.parameters()

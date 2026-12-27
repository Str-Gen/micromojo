"""A teacher-free LeJEPA example. Compare augmented views of the same images."""

from std.math import exp
from fourier import fourier_mean
from micromojo import Device, Linear, RNG
from micromojo.nn import gelu, l2_norm
from jepa import PatchEncoder, PatchGrid, patchify
from ramp_common import F32, Model


def local_crops(images: F32, patch: Int) raises -> F32:
    """Three overlapping half-width crops from each half of a batch of images."""
    var s = images.shape()
    if len(s) != 4 or s[1] % 2 or s[2] % 4:
        raise Error("need channels-last images with even height and width divisible by four")
    var h, w = s[1] // 2, s[2] // 2
    var crops = List[F32]()
    for r in [0, h]:
        for c in [0, w // 2, w]:
            crops.append(patchify(images.narrow(1, r, h).narrow(2, c, w), patch))
    return F32.stack(crops)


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
        # Stack real and imaginary targets in the same order as fourier_mean.
        self.gaussian = F32(phi + List[Float32](length=knots, fill=0), [2, 1, 1, knots], d)
        self.weights = F32(w, [knots, 1], d)

    def resample(self, mut rng: RNG) raises:
        """Draw once per update. Keep the same tensor storage across captures."""
        var s = self.directions.shape()
        self.directions.assign(_directions(s[0], s[1], self.directions.device(), rng))

    def moments(self, z: F32) raises -> F32:
        """Real and imaginary means across samples, before squaring."""
        var s = z.shape()
        if len(s) != 3 or min(s[0], s[1]) < 1 or s[2] != self.directions.shape()[0]:
            raise Error("expected nonempty [views, batch, features] matching the sketch")
        return fourier_mean(z @ self.directions, self.frequency)

    def penalty(self, moments: F32, batch: Int) raises -> F32:
        # Cancel the factor of two from averaging over real and imaginary parts.
        var error = (moments - self.gaussian).square()
        return (error @ self.weights).mean() * (2 * Float64(batch))

    def __call__(self, z: F32) raises -> F32:
        return self.penalty(self.moments(z), z.shape()[1])


def consistency(z: F32, global_views: Int = 0) raises -> F32:
    """Predict the per-image mean of the leading global views from every view.

    With no local crops all views contribute to the mean. Differentiate
    through the mean as well as through the individual predictions.
    """
    if z.ndim() != 3 or not z.numel() or not 0 <= global_views <= z.shape()[0]:
        raise Error("need [views, batch, features] and a valid global view count")
    var anchors = z.narrow(0, 0, global_views) if 0 < global_views < z.shape()[0] else z.copy()
    return (z - anchors.mean(0, keepdim=True)).square().mean()


def _pool(encoder: PatchEncoder, views: F32) raises -> F32:
    var s = views.shape()
    return encoder(views.reshape([s[0] * s[1], s[2], s[3]])).mean(1)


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
        return self._project(_pool(self.encoder, views), s[1])

    def project_crops(self, views: F32, crops: F32, positions: F32) raises -> F32:
        """Encode each resolution once, then project all pooled features together."""
        var a, b = views.shape(), crops.shape()
        if (len(a) != 4 or len(b) != 4 or not views.numel() or not crops.numel()
            or a[1] != b[1] or a[3] != b[3] or positions.requires_grad()
            or positions.shape() != [b[2], self.encoder.position.shape()[1]]):
            raise Error("need matched view batches and fixed local patch positions")
        var local = self.encoder.copy()
        local.position = positions.copy()
        var x = F32.cat([_pool(self.encoder, views), _pool(local, crops)], axis=0)
        return self._project(x, a[1])

    def _project(self, x: F32, batch: Int) raises -> F32:
        return self.down(gelu(self.up(x))).reshape([x.shape()[0] // batch, batch, -1])

    def loss(self, z: F32, global_views: Int = 0) raises -> F32:
        return F32.stack([consistency(z, global_views), self.regularizer(z)])

    def __call__(self, views: F32) raises -> F32:
        return self.loss(self.project(views))

    def parameters(self) -> List[F32]:
        return self.encoder.parameters() + self.up.parameters() + self.down.parameters()

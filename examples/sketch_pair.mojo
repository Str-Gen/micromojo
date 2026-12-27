"""Split LeJEPA across two streams without changing the global SIGReg loss."""

from std.memory import ArcPointer
from flywheel import DeviceLink
from micromojo import RNG
from lejepa import SIGReg, consistency
from ramp_common import F32


struct SketchShard(Movable):
    """Prepare both shards, exchange their messages, then run both backwards.

    Use the same directions on both replicas. Keep incoming values detached.
    Each backward differentiates the global penalty only through local samples.
    GradientPair.average must use the same sample counts as these shards.
    """

    var sketch: SIGReg
    var samples: Int
    var other: Int
    var first: Bool
    var moments: Bool
    var global_views: Int
    var _shape: List[Int]
    var _receive: F32
    var _seed: F32
    var _buffers: ArcPointer[List[F32]]

    def __init__(
        out self, sketch: SIGReg, samples: Int, other: Int,
        *, first: Bool, moments: Bool = True, views: Int = 2, global_views: Int = 0,
    ) raises:
        var d = sketch.directions.device()
        if not d.is_gpu or min(samples, other) < 1 or views < 2 or samples > Int.max - other:
            raise Error("need two nonempty GPU shards with at least two views")
        if not 0 <= global_views <= views:
            raise Error("global views must be a prefix of each sample's views")
        var s = sketch.directions.shape()
        self.sketch = sketch.copy()
        self.samples = samples
        self.other = other
        self.first = first
        self.moments = moments
        self.global_views = global_views if global_views else views
        self._shape = [views, samples, s[0]]
        var incoming: List[Int] = [views, other, s[0]]
        if moments:
            incoming = [2, views, s[1], sketch.frequency.numel()]
        self._receive = F32.full(incoming^, 0, d)
        # GradientPair weights each local mean by samples / total. Cancel
        # this factor only for the already global penalty's derivative.
        var ratio = Float64(samples + other) / Float64(samples)
        self._seed = F32([0.95, Float32(0.05 * ratio)], [2], d)
        self._buffers = ArcPointer(List[F32]())

    def prepare(self, z: F32) raises:
        """Record the local graph through the message sent to the other GPU."""
        if z.shape() != self._shape or z.device() != self._receive.device() or not z.requires_grad():
            raise Error("expected tracked local features on the shard stream")
        self._buffers[].clear()
        self._buffers[].append(consistency(z, self.global_views))
        if self.moments:
            self._buffers[].append(self.sketch.moments(z))
        else:
            self._buffers[].append(z.copy())

    def _penalty(self) raises -> F32:
        ref message = self._buffers[][1]
        var a, b = (message.copy(), self._receive.copy()) if self.first else (self._receive.copy(), message.copy())
        if not self.moments:
            return self.sketch(F32.cat([a^, b^], axis=1))
        var total = self.samples + self.other
        var n = self.samples if self.first else self.other
        # Both GPUs combine in the same order, including for uneven splits.
        var mean = a * (Float64(n) / Float64(total)) + b * (Float64(total - n) / Float64(total))
        return self.sketch.penalty(mean, total)

    def backward(self) raises:
        """Record after prepare. Replay only after the exchange completes."""
        if len(self._buffers[]) != 2:
            raise Error("prepare the shard before backward")
        var terms = F32.stack([self._buffers[][0].copy(), self._penalty()])
        self._buffers[].append(terms.detach())
        terms.backward(self._seed)

    def terms(self) raises -> F32:
        """Return the local consistency and the unscaled global penalty."""
        if len(self._buffers[]) != 3:
            raise Error("run backward before reading the terms")
        return self._buffers[][2].copy()


def resample(left: SketchShard, right: SketchShard, mut rng: RNG) raises:
    """Advance the common sequence once and draw it on both devices."""
    var other = RNG()
    other.state = rng.state
    left.sketch.resample(rng)
    right.sketch.resample(other)


def exchange(mut link: DeviceLink[.float32], left: SketchShard, right: SketchShard) raises:
    """Send only projections or their characteristic function means."""
    if (
        not left.first or right.first or left.moments != right.moments
        or left.global_views != right.global_views
        or left.samples != right.other or right.samples != left.other
        or left._shape[0] != right._shape[0]
        or left.sketch.directions.shape() != right.sketch.directions.shape()
        or len(left._buffers[]) < 2 or len(right._buffers[]) < 2
    ):
        raise Error("expected two matching, prepared shards in rank order")
    link.exchange(
        left._buffers[][1].node[].buf[], right._buffers[][1].node[].buf[],
        left._receive.node[].buf[], right._receive.node[].buf[],
    )

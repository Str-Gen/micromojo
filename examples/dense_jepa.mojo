"""Dense and multi-level video prediction inspired by V-JEPA 2.1."""

from std.math import sqrt
from micromojo import Device, Dual, RNG, fused
from micromojo.nn import gelu, l1_loss, layer_norm
from jepa import BlockMask, PatchEncoder, PatchGrid, VisionBlock, weight
from ramp_common import F32, Model


def _distance_pass(cost: List[Int], width: Int, stride: Int) -> List[Int]:
    """One separable squared Euclidean distance transform, linear in grid size."""
    var result = List[Int](length=len(cost), fill=Int.max)
    var sites = List[Int](capacity=width)
    var starts = List[Int](capacity=width)
    for base in range(0, len(cost), width * stride):
        for offset in range(stride):
            sites.clear()
            starts.clear()
            var first = base + offset
            # Lower envelope of cost[q] + (x - q)². Keep the first
            # integer x at which each new site improves the minimum.
            for q in range(width):
                var value = cost[first + q * stride]
                if value == Int.max:
                    continue
                var start = 0
                while sites:
                    var p = sites[len(sites) - 1]
                    var diff = value + q * q - (cost[first + p * stride] + p * p)
                    start = diff // (2 * (q - p)) + 1
                    if start > starts[len(starts) - 1]:
                        break
                    _ = sites.pop()
                    _ = starts.pop()
                sites.append(q)
                starts.append(start if len(sites) > 1 else 0)
            if sites:
                var active = 0
                for x in range(width):
                    if active + 1 < len(starts) and starts[active + 1] <= x:
                        active += 1
                    var q = sites[active]
                    result[first + x * stride] = cost[first + q * stride] + (x - q) * (x - q)
    return result^


def _weights(grid: PatchGrid, hidden: List[List[Int]], d: Device) raises -> F32:
    # BlockMask already validated the indices. Its visible rows are in
    # raster order. Distances are in tubelet coordinates, including time.
    var data = List[Float32]()
    for row in hidden:
        var dist = List[Int](length=grid.size(), fill=Int.max)
        for q in row:
            dist[q] = 0
        dist = _distance_pass(dist, grid.cols, 1)
        dist = _distance_pass(dist, grid.rows, grid.cols)
        dist = _distance_pass(dist, grid.frames, grid.rows * grid.cols)
        for v in dist:
            if v:
                data.append(Float32(1 / sqrt(sqrt(Float64(v)))))
    return F32(data, [len(hidden), grid.size() - len(hidden[0]), 1], d)


@fieldwise_init
struct VideoEncoder(Copyable):
    var stem: PatchEncoder
    var extra: List[VisionBlock]
    var multi: Bool

    def frozen(self) raises -> Self:
        return Self(self.stem.frozen(), [block.frozen() for block in self.extra], self.multi)

    def features(self, patches: F32, mask: Optional[BlockMask] = None) raises -> F32:
        var z = self.stem._visible_input(patches, mask.value()) if mask else self.stem._project(patches)
        z = self.stem.block(z, z)
        var levels = List[F32]()
        for block in self.extra:
            if self.multi:
                levels.append(layer_norm(z))
            z = block(z, z)
        if not levels:
            return layer_norm(z)
        levels.append(layer_norm(z))
        return F32.cat(levels, axis=2)

    def parameters(self) -> List[F32]:
        var params = self.stem.parameters()
        for block in self.extra:
            params.extend(block.parameters())
        return params^


def _absolute[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x.relu() + (-x).relu()


struct DenseVideo(Model):
    """Predict all patches in context-first order, at one or every encoder depth."""

    var encoder: VideoEncoder
    var teacher: VideoEncoder
    var mask: BlockMask
    var weights: F32
    var positions: F32
    var mix: F32
    var project: F32
    var token: F32
    var predictor: VisionBlock
    var head: F32

    def __init__(
        out self, grid: PatchGrid, hidden: List[List[Int]], inputs: Int, width: Int, inner: Int,
        d: Device, mut rng: RNG, *, depth: Int = 1, multi: Bool = False,
    ) raises:
        if depth < 1:
            raise Error("expected a positive encoder depth")
        self.positions = grid.positions(inner, d)
        self.mask = BlockMask(d, grid.size(), hidden)
        self.weights = _weights(grid, hidden, d)
        var stem = PatchEncoder(grid, inputs, width, 2, d, rng)
        var extra = [VisionBlock(width, 2, d, rng) for _ in range(depth - 1)]
        self.encoder = VideoEncoder(stem^, extra^, multi)
        self.teacher = self.encoder.frozen()
        var channels = depth * width if multi else width
        self.mix = weight(channels, inner, d, rng)
        self.project = weight(inner, inner, d, rng)
        self.token = rng.uniform([inner], -0.02, 0.02, d)
        self.predictor = VisionBlock(inner, 2, d, rng)
        self.head = weight(inner, channels, d, rng)

    def predict(self, patches: F32) raises -> F32:
        var z = self.encoder.features(patches, self.mask.copy())
        var ctx = gelu(z @ self.mix).matmul(self.project, bias=self.positions.gather(self.mask.context_pos))
        var query = self.positions.gather(self.mask.target_pos) + self.token
        var tokens = F32.cat([ctx^, query^], axis=1)
        return layer_norm(self.predictor(tokens, tokens)) @ self.head

    def targets(self, patches: F32) raises -> F32:
        var result = patches.copy()
        with patches.device().no_grad():
            var y = self.teacher.features(patches)
            result = F32.cat([self.mask.select(y, visible=True), self.mask.select(y)], axis=1)
        return result^

    def terms(self, pred: F32, target: F32) raises -> F32:
        # Each mean has its own token count. The context mean is over
        # visible patches, without renormalizing by the sum of weights.
        var n = self.weights.shape()[1]
        var m = self.mask.tokens - n
        var masked = l1_loss(pred.narrow(1, n, m), target.narrow(1, n, m))
        var visible = (pred.narrow(1, 0, n) - target.narrow(1, 0, n)) * self.weights
        return F32.stack([masked^, fused[_absolute, mean=True](visible)])

    def __call__(self, patches: F32) raises -> F32:
        return self.terms(self.predict(patches), self.targets(patches))

    def parameters(self) -> List[F32]:
        var params = self.encoder.parameters()
        params.extend([self.mix.copy(), self.project.copy(), self.token.copy(), self.head.copy()])
        params.extend(self.predictor.parameters())
        return params^

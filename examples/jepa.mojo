"""A small joint-embedding predictor for image patches and video tubelets.

Images and clips share the same model once patchified. All indices and
positional features are resident tensors during training and inference.
The optional compute dtype only changes the matrix projections. Attention,
normalization, residuals, training state and output features stay FP32.
"""

from layout import Coord
from std.math import cos, exp, log, sin, sqrt
from micromojo import Device, RNG
from micromojo.nn import gelu, layer_norm, scaled_dot_product_attention
from ramp_common import F32, I32, Model


def patchify(x: F32, patch: Int, tube: Int = 1) raises -> F32:
    """[B,H,W,C] or [B,T,H,W,C] to [B, tokens, tube * patch² * C]."""
    var shape = x.shape()
    if len(shape) == 4:
        shape.insert(1, 1)
    if len(shape) != 5 or min(patch, tube) < 1:
        raise Error("expected channels-last images or clips and positive patch sizes")
    var b, t, h, w, c = shape[0], shape[1], shape[2], shape[3], shape[4]
    if min(b, t, h, w, c) < 1 or t % tube or h % patch or w % patch:
        raise Error("patches must tile a nonempty clip exactly")
    var rows, cols = h // patch, w // patch
    var tiles = x.reshape([b * t, rows, patch, cols, patch, c]).permute([0, 1, 3, 2, 4, 5])
    if tube > 1:
        tiles = tiles.reshape([b, t // tube, tube, rows * cols, patch * patch * c]).permute([0, 1, 3, 2, 4])
    return tiles.reshape([b, t // tube * rows * cols, tube * patch * patch * c])


@fieldwise_init
struct PatchGrid(TrivialRegisterPassable):
    var frames: Int
    var rows: Int
    var cols: Int

    def size(self) -> Int:
        return self.frames * self.rows * self.cols

    def positions(self, width: Int, device: Device) raises -> F32:
        """Fixed sine/cosine pairs interleaved over spatial and temporal axes."""
        var axes = 3 if self.frames > 1 else 2
        if min(self.frames, self.rows, self.cols) < 1 or width < 2 * axes or width % 2:
            raise Error("need a positive grid and at least one pair of features per axis")
        var data = List[Float32]()
        for t in range(self.frames):
            for r in range(self.rows):
                for c in range(self.cols):
                    var coordinates = [r, c, t]
                    for i in range(width // 2):
                        var band, axis = divmod(i, axes)
                        var frequency = exp(-log(Float64(10000)) * Float64(2 * axes * band) / Float64(width))
                        var angle = Float64(coordinates[axis]) * frequency
                        data.append(Float32(sin(angle)))
                        data.append(Float32(cos(angle)))
        return F32(data, [self.size(), width], device)

    def quadrant(self, index: Int) raises -> List[Int]:
        """One spatial rectangle extended through the clip."""
        if min(self.rows, self.cols, self.frames) < 1 or self.rows % 2 or self.cols % 2 or not 0 <= index < 4:
            raise Error("quadrants require even grid extents and an index in [0, 4)")
        var h, w = self.rows // 2, self.cols // 2
        var start = index // 2 * h * self.cols + index % 2 * w
        return [
            start + (t * self.rows + r) * self.cols + c
            for t in range(self.frames) for r in range(h) for c in range(w)
        ]


struct BlockMask(Copyable):
    """Per-sample disjoint targets. Context is their ordered complement.

    The flattened indices include the sample offset. Positional embeddings
    instead use the local IDs, shared across every sample in the batch.
    """

    var context: I32
    var target: I32
    var context_pos: I32
    var target_pos: I32
    var blocks: Int
    var tokens: Int

    def __init__(out self, device: Device, tokens: Int, hidden: List[List[Int]], blocks: Int = 1) raises:
        var batch = len(hidden)
        if not batch or blocks < 1 or tokens < 2 or tokens > Int(Int32.max) // batch:
            raise Error("expected a nonempty batch of masks with Int32 token IDs")
        var n = len(hidden[0])
        if n < 1 or n >= tokens or n % blocks:
            raise Error("need equal, nonempty target blocks and at least one context token")
        var visible = List[Int32]()
        var targets = List[Int32]()
        var local = List[Int32]()
        var positions = List[Int32]()
        for b in range(batch):
            if len(hidden[b]) != n:
                raise Error("target counts differ across samples")
            var used = List[Bool](length=tokens, fill=False)
            for i in hidden[b]:
                if i < 0 or i >= tokens or used[i]:
                    raise Error("target IDs must be unique and in range within each sample")
                used[i] = True
                targets.append(Int32(b * tokens + i))
                positions.append(Int32(i))
            for i in range(tokens):
                if not used[i]:
                    visible.append(Int32(b * tokens + i))
                    local.append(Int32(i))
        self.context = I32(visible, [batch, tokens - n], device)
        self.target = I32(targets, [batch, n], device)
        self.context_pos = I32(local, [batch, tokens - n], device)
        self.target_pos = I32(positions, [batch * blocks, n // blocks], device)
        self.blocks = blocks
        self.tokens = tokens

    def resample_tubes(self, grid: PatchGrid, height: Int, mut rng: RNG) raises:
        """Redraw one full-duration rectangle per horizontal band, in place.

        Equal bands keep the blocks disjoint. Width follows from the existing
        target count. Call between steps, before replay and outside capture.
        Every copy of this mask refers to the same four index buffers.
        """
        var frames, rows, cols = grid.frames, grid.rows, grid.cols
        var k, n = self.blocks, self.tokens
        if min(frames, rows, cols, height) < 1 or rows % k or height > rows // k:
            raise Error("need equal horizontal bands that fit the target height")
        if rows > n // frames or cols > n // frames // rows or grid.size() != n:
            raise Error("grid does not match the mask")
        var width, extra = divmod(self.target_pos.shape()[1], frames * height)
        if extra or not 1 <= width <= cols:
            raise Error("the target count must fit full-duration rectangles")
        var band = rows // k
        var size, area = band * cols, height * width
        var visible = size - area
        var targets, positions = self.target.unsafe_ptr(), self.target_pos.unsafe_ptr()
        var context, local = self.context.unsafe_ptr(), self.context_pos.unsafe_ptr()
        var seed = rng.state

        def draw[w: Int, al: Int = 1](start: Coord) {var}:
            for lane in range(w):
                var part, j = divmod(Int(start[0]) + lane, size)
                var sample, block = divmod(part, k)
                var b, frame = divmod(sample, frames)
                var group = b * k + block
                var u = RNG.at[2](seed, 2 * group)
                var top = Int(u[0] % UInt64(band - height + 1))
                var left = Int(u[1] % UInt64(cols - width + 1))
                var base = (frame * k + block) * size
                if j < area:
                    var i = (group * frames + frame) * area + j
                    var id = base + (top + j // width) * cols + left + j % width
                    targets[unsafe_offset=i] = Int32(b * n + id)
                    positions[unsafe_offset=i] = Int32(id)
                else:
                    # Invert the raster rank. Skip one hole for each
                    # completed masked row and possibly one in this row.
                    var rank = j - area
                    var holes = 0
                    if rank >= top * cols + height * (cols - width):
                        holes = height
                    elif rank >= top * cols:
                        var r, c = divmod(rank - top * cols, cols - width)
                        holes = r + Int(c >= left)
                    var id = base + rank + holes * width
                    var i = part * visible + rank
                    context[unsafe_offset=i] = Int32(b * n + id)
                    local[unsafe_offset=i] = Int32(id)

        self.target.device().launch[.int32](self.target.numel() + self.context.numel(), draw, cost=16)
        rng.state += UInt64(2 * self.target.shape()[0] * k) * RNG.STEP

    def select(self, x: F32, *, visible: Bool = False) raises -> F32:
        """Gather rows without crossing sample boundaries."""
        var shape = x.shape()
        if len(shape) != 3 or shape[0] != self.context.shape()[0] or shape[1] != self.tokens:
            raise Error("mask must match batch size and patch count")
        var rows = x.reshape([-1, shape[2]])
        return rows.gather(self.context) if visible else rows.gather(self.target)

    def split_targets(self, x: F32) raises -> F32:
        var s = x.shape()
        if len(s) != 3 or s[0] != self.target.shape()[0] or s[1] != self.target.shape()[1]:
            raise Error("expected gathered targets in batch order")
        var shape = self.target_pos.shape()
        return x.reshape([shape[0], shape[1], s[2]])


def weight(inputs: Int, outputs: Int, device: Device, mut rng: RNG) raises -> F32:
    if min(inputs, outputs) < 1:
        raise Error("projection widths must be positive")
    var bound = 1 / sqrt(Float64(inputs))
    return rng.uniform([inputs, outputs], -bound, bound, device)


@fieldwise_init
struct VisionBlock(Copyable):
    """Pre-norm Transformer with a row-local feed-forward sublayer."""

    var q: F32
    var k: F32
    var v: F32
    var out_proj: F32
    var up: F32
    var down: F32
    var heads: Int

    def __init__(out self, width: Int, heads: Int, device: Device, mut rng: RNG) raises:
        if heads < 1 or width < 1 or width % heads:
            raise Error("head count must divide the feature width")
        self.q = weight(width, width, device, rng)
        self.k = weight(width, width, device, rng)
        self.v = weight(width, width, device, rng)
        self.out_proj = weight(width, width, device, rng)
        self.up = weight(width, 2 * width, device, rng)
        self.down = weight(2 * width, width, device, rng)
        self.heads = heads

    def frozen(self) raises -> Self:
        # Even a same-dtype cast creates independent, untracked storage.
        return Self(
            self.q.cast[.float32](), self.k.cast[.float32](), self.v.cast[.float32](),
            self.out_proj.cast[.float32](), self.up.cast[.float32](), self.down.cast[.float32](), self.heads,
        )

    def __call__[compute: DType = .float32](self, x: F32, queries: F32, *, causal_block: Int = 0) raises -> F32:
        # Only the last layer may skip output rows. Every key and value
        # still participates, and the residual follows the query order.
        var h = layer_norm(x)
        var q = h.copy() if queries.is_same(x) else layer_norm(queries)
        return self.attend[compute](
            queries, q.matmul[compute](self.q), h.matmul[compute](self.k), h.matmul[compute](self.v),
            causal_block=causal_block,
        )

    def attend[compute: DType = .float32](
        self, residual: F32, q: F32, k: F32, v: F32, *, causal_block: Int = 0,
    ) raises -> F32:
        """Finish a block from projected heads, including any earlier keys and values."""
        var context = scaled_dot_product_attention(
            q, k, v, heads=self.heads,
            causal=causal_block > 0, causal_block_size=max(causal_block, 1),
        )
        return self.finish[compute](residual, context)

    def finish[compute: DType = .float32](self, residual: F32, context: F32) raises -> F32:
        var z = context.matmul[compute](self.out_proj, bias=residual.copy())
        return gelu(layer_norm(z).matmul[compute](self.up)).matmul[compute](self.down, bias=z.copy())

    def parameters(self) -> List[F32]:
        return [self.q.copy(), self.k.copy(), self.v.copy(), self.out_proj.copy(), self.up.copy(), self.down.copy()]


@fieldwise_init
struct PatchEncoder(Copyable):
    var projection: F32
    var position: F32
    var block: VisionBlock

    def __init__(
        out self, grid: PatchGrid, inputs: Int, width: Int, heads: Int, device: Device, mut rng: RNG,
    ) raises:
        self.projection = weight(inputs, width, device, rng)
        self.position = grid.positions(width, device)
        self.block = VisionBlock(width, heads, device, rng)

    def frozen(self) raises -> Self:
        return Self(self.projection.cast[.float32](), self.position.copy(), self.block.frozen())

    def _project[compute: DType = .float32](self, patches: F32) raises -> F32:
        var shape = patches.shape()
        if len(shape) != 3 or shape[1] != self.position.shape()[0]:
            raise Error("expected one patch per grid position")
        return patches.matmul[compute](self.projection) + self.position

    def __call__[compute: DType = .float32](self, patches: F32) raises -> F32:
        """Full-image features for evaluation, without a mask or predictor."""
        var z = self._project[compute](patches)
        return layer_norm(self.block[compute](z, z))

    def _visible_input[compute: DType = .float32](self, patches: F32, mask: BlockMask) raises -> F32:
        if mask.tokens != self.position.shape()[0]:
            raise Error("mask must match the encoder grid")
        var x = mask.select(patches, visible=True)
        return x.matmul[compute](self.projection, bias=self.position.gather(mask.context_pos))

    def visible[compute: DType = .float32](self, patches: F32, mask: BlockMask) raises -> F32:
        var z = self._visible_input[compute](patches, mask)
        return layer_norm(self.block[compute](z, z))

    def targets[compute: DType = .float32](self, patches: F32, mask: BlockMask, *, full: Bool = False) raises -> F32:
        """Encode with full context and stop gradients into both input and teacher."""
        var features = patches.copy()
        with patches.device().no_grad():
            if full:
                features = mask.select(self[compute](patches))
            else:
                var z = self._project[compute](patches)
                features = layer_norm(self.block[compute](z, mask.select(z)))
        return mask.split_targets(features)

    def parameters(self) -> List[F32]:
        var params: List[F32] = [self.projection.copy()]
        params.extend(self.block.parameters())
        return params^


def _blocks[back: Bool](data: F32, shape: List[Int]) raises -> F32:
    """[B,C+K*T,D] to [B*K,C+T,D], or its adjoint in one pass."""
    var compact = shape.copy() if back else data.shape()
    var expanded = data.shape() if back else shape.copy()
    if len(compact) != 3 or len(expanded) != 3 or compact[0] < 1 or compact[2] != expanded[2]:
        raise Error("expected batched projections of equal width")
    var groups, rem = divmod(expanded[0], compact[0])
    if rem or groups < 2:
        raise Error("each sample must have the same number of target blocks")
    var tokens, extra = divmod(compact[1] - expanded[1], groups - 1)
    if extra or not (0 < tokens < expanded[1]):
        raise Error("each block needs a common prefix and a private suffix")
    var long, short = compact[1] * shape[2], expanded[1] * shape[2]
    var tail = tokens * shape[2]
    var common = short - tail
    var result = F32.unsafe_empty(data.device(), shape.copy())
    var src, dest = data.unsafe_ptr(), result.unsafe_ptr()

    def move[width: Int]() raises {imm}:
        var suffix, prefix = tail // width, common // width
        var short_step, long_step = short // width, long // width

        def transfer[w: Int, al: Int = 1](start: Coord) {var}:
            comptime for j in range(w):
                var i = Int(start[0]) + j
                var idx: Int
                var copies = 1
                comptime if back:
                    # A unique writer sums the K context gradients in order.
                    # Each target gradient skips one prefix per earlier block.
                    var b, z = divmod(i, long_step)
                    idx = b * groups * short_step + z
                    if z < prefix:
                        copies = groups
                    else:
                        idx += ((z - prefix) // suffix) * prefix
                else:
                    var batch_group, z = divmod(i, short_step)
                    var b, g = divmod(batch_group, groups)
                    idx = b * long_step + z + (g * suffix if z >= prefix else 0)
                var value = src.unsafe_offset(idx * width).unsafe_load[width=width]()
                comptime if back:
                    for part in range(1, copies):
                        value += src.unsafe_offset((idx + part * short_step) * width).unsafe_load[width=width]()
                dest.unsafe_offset(i * width).unsafe_store(value)

        data.device().launch(result.numel() // width, transfer)
    if shape[2] % 4 == 0:
        move[4]()
    else:
        move[1]()
    return result^


def _merge(y: F32, dy: F32, inputs: List[F32]) raises -> List[Optional[F32]]:
    return [_blocks[True](dy, inputs[0].shape())]


struct MaskedPrediction(Model):
    """Encode visible patches once, then predict each target block independently."""

    var encoder: PatchEncoder
    var mask: BlockMask
    var project: F32
    var position: F32
    var mask_token: F32
    var predictor: VisionBlock
    var head: F32

    def __init__(
        out self, grid: PatchGrid, mask: BlockMask, inputs: Int, width: Int, hidden: Int,
        device: Device, mut rng: RNG, *, pixels: Bool = False, heads: Int = 2,
    ) raises:
        if grid.size() != mask.tokens or mask.context.device() != device or inputs < 1:
            raise Error("incompatible mask, grid, input width or device")
        self.encoder = PatchEncoder(grid, inputs, width, heads, device, rng)
        self.mask = mask.copy()
        self.project = weight(width, hidden, device, rng)
        self.position = grid.positions(hidden, device)
        self.mask_token = rng.uniform([hidden], -0.02, 0.02, device)
        self.predictor = VisionBlock(hidden, heads, device, rng)
        self.head = weight(hidden, inputs if pixels else width, device, rng)

    def __call__(self, patches: F32) raises -> F32:
        return self.predict(patches)

    def predict[compute: DType = .float32](self, patches: F32, *, full: Bool = False) raises -> F32:
        var context = self.encoder.visible[compute](patches, self.mask).matmul[compute](
            self.project, bias=self.position.gather(self.mask.context_pos)
        )
        var shape = context.shape()
        var b, c, d = shape[0], shape[1], shape[2]
        var k = self.mask.blocks
        var queries = self.position.gather(self.mask.target_pos) + self.mask_token
        # Sharing K,V pays for the separate gathers on larger block counts.
        # In BF16, summing before the product would change where gradients round.
        if compute == DType.float32 and k > 2 and not full:
            var q = layer_norm(queries)
            var h = F32.cat([layer_norm(context), q.reshape([b, -1, d])], axis=1)
            var n = c + queries.shape()[1]

            def project(w: F32) raises {imm} -> F32:
                var kv = h.matmul[compute](w)
                var repeated = _blocks[False](kv, [b * k, n, d])
                return repeated.with_vjp([kv^], _merge)

            var y = self.predictor.attend[compute](
                queries, q.matmul[compute](self.predictor.q),
                project(self.predictor.k), project(self.predictor.v),
            )
            return layer_norm(y).matmul[compute](self.head)
        if k > 1:
            context = context.reshape([b, 1, c, d]).expand([b, k, c, d]).reshape([b * k, c, d])
        var tokens = F32.cat([context^, queries.copy()], axis=1)
        if full:
            var output = self.predictor[compute](tokens, tokens)
            return layer_norm(output.narrow(1, c, queries.shape()[1])).matmul[compute](self.head)
        return layer_norm(self.predictor[compute](tokens, queries)).matmul[compute](self.head)

    def parameters(self) -> List[F32]:
        var params = self.encoder.parameters()
        params.extend([self.project.copy(), self.mask_token.copy()])
        params.extend(self.predictor.parameters())
        params.append(self.head.copy())
        return params^

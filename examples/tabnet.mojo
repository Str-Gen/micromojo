"""Supervised TabNet for numeric tables, using only Mojo and micromojo.

    pixi run --locked mojo run -I . examples/tabnet.mojo cpu 200
    pixi run --locked mojo run -I . examples/tabnet.mojo gpu 200

Reference architecture: https://github.com/dreamquark-ai/tabnet/releases/tag/v4.1.0
This example trains from scratch on a stream of labeled rows. Replace batch()
and group_matrix() together to change the table. No external files required.
"""

from std.math import cos, log, sqrt
from std.sys import argv
from micromojo import Adam, BatchNorm, Device, RNG, Tensor, clip_grad_norm, cross_entropy
from micromojo.nn import sigmoid

comptime F = Tensor[DType.float32]
comptime I = Tensor[DType.int32]
comptime FEATURES = 8
comptime GROUPS = 6
comptime WIDTH = 8  # n_d = n_a. Each transformer emits both halves.
comptime STEPS = 3  # Decisions per row, independent of the number of updates.
comptime BATCH = 256
comptime GHOST = 128
comptime GAMMA = 1.3
comptime LAMBDA_SPARSE = 0.001


def batch(mut rng: RNG, device: Device) raises -> Tuple[F, I]:
    # Column 0 selects which pair determines the label. The last three
    # columns are independent distractors. Fresh samples on every update.
    var data = [Float32(2 * rng.random() - 1) for _ in range(BATCH * FEATURES)]
    var labels = List[Int32](capacity=BATCH)
    for r in range(BATCH):
        var start = r * FEATURES
        var j = start + (1 if data[start] > 0 else 3)
        labels.append(Int32(data[j] + data[j + 1] > 0))
    return (F(data, [BATCH, FEATURES], device), I(labels, [BATCH], device))


def group_matrix(device: Device) raises -> F:
    # Each row distributes one group's attention mass across its columns.
    # Groups are {0}, {1,2}, {3,4}, {5}, {6}, {7}. For independent columns
    # set GROUPS = FEATURES and use an identity matrix instead.
    var groups = [0, 1, 1, 2, 2, 3, 4, 5]
    var values = List[Float32](capacity=GROUPS * FEATURES)
    for group in range(GROUPS):
        var count = 0
        for g in groups:
            count += Int(g == group)
        for g in groups:
            values.append(Float32(Int(g == group)) / Float32(count))
    return F(values, [GROUPS, FEATURES], device)


def sparsemax(z: F) raises -> F:
    # Project each row onto the probability simplex: p = relu(z - tau).
    # Starting with all columns, discard scores below the current threshold.
    # The threshold only increases. Each non-final pass drops at least one
    # column, so this bounded loop is exact for small groups, without sorting.
    var scores = z.detach()
    var active = F.full(z.shape(), 1, z.device())
    for _ in range(z.shape()[1] - 1):
        var tau = ((scores * active).sum(1, keepdim=True) - 1) / active.sum(1, keepdim=True)
        active = scores.gt(tau)
    # Only the support search is detached. Differentiating this last mean
    # subtracts the mean gradient on the support, the sparsemax Jacobian.
    var threshold = ((z * active).sum(1, keepdim=True) - 1) / active.sum(1, keepdim=True)
    return (z - threshold).relu()


def weight(
    fan_in: Int, fan_out: Int, device: Device, mut rng: RNG, *, glu: Bool = False
) raises -> F:
    # Bias-free projections. TabNet's Xavier gains simplify to these
    # variances. Box-Muller turns the library's uniform draws into normals.
    var stddev = sqrt((2.0 if glu else 1.0) / sqrt(Float64(fan_in)))
    var values = List[Float32](capacity=fan_in * fan_out)
    for _ in range(fan_in * fan_out):
        var radius = sqrt(-2.0 * log(1.0 - rng.random()))
        values.append(Float32(stddev * radius * cos(6.283185307179586 * rng.random())))
    return F(values, [fan_in, fan_out], device, requires_grad=True)


def ghost_bn(bn: BatchNorm, x: F) raises -> F:
    # Normalize virtual minibatches separately with the same affine weights.
    # Each chunk updates the same running statistics in sequence.
    var chunks = x.split(GHOST, 0)
    var outputs = List[F]()
    for chunk in chunks:
        outputs.append(bn(chunk, momentum=0.02))
    return F.cat(outputs, 0)


struct Transformer:
    var weights: List[F]
    var norms: List[BatchNorm]

    def __init__(out self, shared: List[F], device: Device, mut rng: RNG) raises:
        # Tensor copies share storage and gradients. Only the first two
        # projections are tied across steps. All four norms are local.
        self.weights = shared.copy()
        for _ in range(2):
            self.weights.append(weight(2 * WIDTH, 4 * WIDTH, device, rng, glu=True))
        self.norms = [BatchNorm(4 * WIDTH, device) for _ in range(4)]

    def __call__(self, x: F) raises -> F:
        var h = x.copy()
        for i in range(4):
            var projected = ghost_bn(self.norms[i], h @ self.weights[i])
            var halves = projected.split(2 * WIDTH, 1)
            var gated = halves[0] * sigmoid(halves[1])
            # Only the first GLU changes the input width.
            h = gated^ if i == 0 else (h + gated) * 0.7071067811865476
        return h^


struct TabNet:
    var groups: F
    var input_bn: BatchNorm
    var blocks: List[Transformer]
    var attention: List[F]
    var norms: List[BatchNorm]
    var head: F

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.groups = group_matrix(device)
        self.input_bn = BatchNorm(FEATURES, device)
        var shared: List[F] = [
            weight(FEATURES, 4 * WIDTH, device, rng, glu=True),
            weight(2 * WIDTH, 4 * WIDTH, device, rng, glu=True),
        ]
        # Block zero initializes attention before the first decision.
        self.blocks = [Transformer(shared, device, rng) for _ in range(STEPS + 1)]
        self.attention = [weight(WIDTH, GROUPS, device, rng) for _ in range(STEPS)]
        self.norms = [BatchNorm(GROUPS, device) for _ in range(STEPS)]
        self.head = weight(WIDTH, 2, device, rng)

    def parameters(self) -> List[F]:
        var params = self.input_bn.parameters()
        for i in range(len(self.blocks)):
            ref block = self.blocks[i]
            for j in range(4):
                # Register shared projections once so Adam updates them once.
                if i == 0 or j >= 2:
                    params.append(block.weights[j].copy())
                params.extend(block.norms[j].parameters())
        for i in range(STEPS):
            params.append(self.attention[i].copy())
            params.extend(self.norms[i].parameters())
        params.append(self.head.copy())
        return params^

    def __call__(self, rows: F) raises -> Tuple[F, F]:
        var x = self.input_bn(rows, momentum=0.01)
        var state = self.blocks[0](x).narrow(1, WIDTH, WIDTH)
        var prior = F.full([rows.shape()[0], GROUPS], 1, rows.device())
        var decisions = F.full([rows.shape()[0], WIDTH], 0, rows.device())
        var entropy = F.full([], 0, rows.device())
        for i in range(STEPS):
            var scores = ghost_bn(self.norms[i], state @ self.attention[i])
            var mask = sparsemax(prior * scores)
            # Penalize high entropy. Gamma controls reuse of selected groups.
            entropy = entropy - (mask * (mask + 1e-15).log()).sum(1).mean()
            prior = prior * (GAMMA - mask)
            var selected = x * (mask @ self.groups)
            var features = self.blocks[i + 1](selected)
            decisions = decisions + features.narrow(1, 0, WIDTH).relu()
            state = features.narrow(1, WIDTH, WIDTH)
        return (decisions @ self.head, entropy / Float64(STEPS))


def main() raises:
    var args = argv()
    var backend = String(args[1]) if len(args) > 1 else "cpu"
    var updates = Int(args[2]) if len(args) > 2 else 200
    if backend not in ["cpu", "gpu"] or updates < 1 or len(args) > 3:
        raise Error("usage: tabnet [cpu|gpu] [updates]")
    var device = Device(gpu=backend == "gpu", cache_bytes=128 << 20)
    var init_rng = RNG(42)
    var data_rng = RNG(7)
    var model = TabNet(device, init_rng)
    var opt = Adam(model.parameters(), lr=0.02)
    print("TabNet on", device.name(), "batch", BATCH, "virtual batch", GHOST)
    for step in range(1, updates + 1):
        var xy = batch(data_rng, device)
        opt.zero_grad()
        var result = model(xy[0])
        ref logits = result[0]
        ref entropy = result[1]
        var ce = cross_entropy(logits, xy[1])
        var loss = ce + LAMBDA_SPARSE * entropy
        loss.backward()
        _ = clip_grad_norm(opt.params, 1.0)
        opt.step()
        if step == 1 or step % 25 == 0 or step == updates:
            # These are training metrics from the forward pass before Adam.
            var pred = logits.detach()
            var positive = pred.narrow(1, 1, 1).gt(pred.narrow(1, 0, 1))
            var accuracy = positive.reshape([-1]).eq(xy[1].cast[DType.float32]()).mean()
            print("step", step, "loss", loss.item(), "entropy", entropy.item(), "accuracy", accuracy.item())

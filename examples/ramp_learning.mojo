"""Regression, activation, representation-learning, and diffusion probes."""

from std.math import cos, sin, sqrt, log
from micromojo import Device, Linear, Conv2d, RNG
from ramp_common import BATCH, WIDTH, VOCAB, F32, I32, Model, absolute, sigmoid, tanh, softplus


# Activation ids are local to the example, not additions to the library API.
def activation(x: F32, kind: Int, alpha: F32) raises -> F32:
    if kind == 0:
        return x.copy()
    elif kind == 1:
        return x.relu()
    elif kind == 2:
        return x.relu() - (-x).relu() * 0.1
    elif kind == 3:
        return x.relu() - (-x).relu() * alpha
    elif kind == 4:
        return sigmoid(x)
    elif kind == 5:
        return tanh(x)
    elif kind == 6:
        return x.relu() + (x - x.relu()).exp() - 1
    elif kind == 7:
        return (x.relu() + ((x - x.relu()).exp() - 1) * 1.6732632423543772) * 1.0507009873554805
    elif kind == 8:
        return softplus(x)
    elif kind == 9:
        return x * sigmoid(x)
    elif kind == 10:
        return x * 0.5 * (1 + tanh((x + x * x * x * 0.044715) * 0.7978845608028654))
    elif kind == 11:
        return x * tanh(softplus(x))
    else:
        return x / (1 + absolute(x))


struct Regression(Model):
    var linear: Linear
    var quadratic: F32
    var polynomial: Bool

    def __init__(out self, device: Device, mut rng: RNG, outputs: Int = 1, polynomial: Bool = False) raises:
        self.linear = Linear(WIDTH, outputs, device, rng)
        self.quadratic = rng.uniform([WIDTH, outputs], -0.2, 0.2, device, requires_grad=polynomial)
        self.polynomial = polynomial

    def __call__(self, x: F32) raises -> F32:
        var y = self.linear(x)
        if self.polynomial:
            y = y + x.square() @ self.quadratic
        return y^

    def parameters(self) -> List[F32]:
        var p = self.linear.parameters()
        if self.polynomial:
            p.append(self.quadratic.copy())
        return p^


struct DNN(Model):
    var layers: List[Linear]
    var kind: Int
    var alpha: F32

    def __init__(out self, device: Device, mut rng: RNG, kind: Int) raises:
        self.layers = [Linear(WIDTH, 11, device, rng), Linear(11, 9, device, rng), Linear(9, 3, device, rng)]
        self.kind = kind
        self.alpha = F32.full([], 0.2, device, requires_grad=kind == 3)

    def __call__(self, x: F32) raises -> F32:
        var y = x.copy()
        for i in range(len(self.layers)):
            y = self.layers[i](y)
            if i + 1 < len(self.layers):
                y = activation(y, self.kind, self.alpha)
        return y^

    def parameters(self) -> List[F32]:
        var p = List[F32]()
        for layer in self.layers:
            p.extend(layer.parameters())
        if self.kind == 3:
            p.append(self.alpha.copy())
        return p^


struct Autoencoder(Model):
    var encoder: Linear
    var decoder: Linear
    var tied: Bool

    def __init__(out self, device: Device, mut rng: RNG, tied: Bool = False) raises:
        self.encoder = Linear(WIDTH, 3, device, rng)
        self.decoder = Linear(3, WIDTH, device, rng)
        self.tied = tied

    def __call__(self, x: F32) raises -> F32:
        var z = tanh(self.encoder(x))
        if self.tied:
            return z @ self.encoder.weight + self.decoder.bias
        return self.decoder(z)

    def parameters(self) -> List[F32]:
        var p = self.encoder.parameters()
        if self.tied:
            p.append(self.decoder.bias.copy())
        else:
            p.extend(self.decoder.parameters())
        return p^


struct Embedding(Model):
    var table: F32
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.table = rng.uniform([VOCAB, WIDTH], -0.3, 0.3, device)
        self.head = Linear(WIDTH, 3, device, rng)

    def __call__(self, x: F32) raises -> F32:
        var embedded = (x.reshape([-1, VOCAB]) @ self.table).reshape([BATCH, 5, WIDTH])
        return self.head(embedded.mean(1))

    def parameters(self) -> List[F32]:
        var p: List[F32] = [self.table.copy()]
        p.extend(self.head.parameters())
        return p^


struct Siamese(Model):
    var encoder: Linear
    var projection: Linear
    var first: F32
    var second: F32

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.encoder = Linear(WIDTH, 7, device, rng)
        self.projection = Linear(7, 4, device, rng)
        self.first = I32([0], [1], device).one_hot(2).reshape([1, 2, 1])
        self.second = I32([1], [1], device).one_hot(2).reshape([1, 2, 1])

    def __call__(self, x: F32) raises -> F32:
        var z = self.projection(tanh(self.encoder(x.reshape([-1, WIDTH]))))
        z = z / (z.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        z = z.reshape([BATCH, 2, 4])
        var a = (z * self.first).sum(1)
        var b = (z * self.second).sum(1)
        return a.matmul(b, transpose_b=True) / 0.2

    def parameters(self) -> List[F32]:
        var p = self.encoder.parameters()
        p.extend(self.projection.parameters())
        return p^


struct DiffusionMLP(Model):
    var input: Linear
    var time: Linear
    var hidden: Linear
    var output: Linear
    var time_features: F32

    def __init__(out self, device: Device, mut rng: RNG, time_features: F32) raises:
        self.input = Linear(WIDTH, 13, device, rng)
        self.time = Linear(4, 13, device, rng)
        self.hidden = Linear(13, 13, device, rng)
        self.output = Linear(13, WIDTH, device, rng)
        self.time_features = time_features.copy()

    def __call__(self, x: F32) raises -> F32:
        var h = self.input(x) + self.time(self.time_features)
        h = h * sigmoid(h)
        h = self.hidden(h)
        return self.output(h * sigmoid(h))

    def parameters(self) -> List[F32]:
        var p = self.input.parameters()
        p.extend(self.time.parameters())
        p.extend(self.hidden.parameters())
        p.extend(self.output.parameters())
        return p^


struct DiffusionCNN(Model):
    """Tiny time-conditioned residual denoiser; deliberately not a full U-Net."""

    var input: Conv2d
    var hidden: Conv2d
    var output: Conv2d
    var time: Linear
    var time_features: F32

    def __init__(out self, device: Device, mut rng: RNG, time_features: F32) raises:
        self.input = Conv2d(1, 3, 3, device, rng, padding=1)
        self.hidden = Conv2d(3, 3, 3, device, rng, padding=1)
        self.output = Conv2d(3, 1, 3, device, rng, padding=1)
        self.time = Linear(4, 3, device, rng)
        self.time_features = time_features.copy()

    def __call__(self, x: F32) raises -> F32:
        var h = self.input(x) + self.time(self.time_features).reshape([BATCH, 3, 1, 1])
        h = h * sigmoid(h)
        var residual = self.hidden(h)
        return self.output(h + residual * sigmoid(residual))

    def parameters(self) -> List[F32]:
        var p = self.input.parameters()
        p.extend(self.hidden.parameters())
        p.extend(self.output.parameters())
        p.extend(self.time.parameters())
        return p^


def normal_noise(shape: List[Int], device: Device, mut rng: RNG) raises -> F32:
    # Box-Muller initialization only; denoising and its derivatives run on GPU.
    var n = 1
    for extent in shape:
        n *= extent
    var values = List[Float32]()
    for _ in range(n):
        var u = max(rng.random(), 1e-12)
        values.append(Float32(sqrt(-2 * log(u)) * cos(6.283185307179586 * rng.random())))
    return F32(values, shape.copy(), device)


def diffusion_batch(clean: F32, mut rng: RNG) raises -> Tuple[F32, F32, F32]:
    # Two distinct timesteps from the same 10-step linear beta schedule.
    var selected: List[Int] = [2, 7]
    var alphas = List[Float32]()
    var time = List[Float32]()
    for t in selected:
        var alpha: Float64 = 1
        for s in range(t + 1):
            alpha *= 1 - (0.001 + 0.019 * Float64(s) / 9)
        alphas.append(Float32(alpha))
        for frequency in [1.0, 0.01]:
            time.append(Float32(sin(Float64(t) * frequency)))
            time.append(Float32(cos(Float64(t) * frequency)))
    var shape = List[Int](length=clean.ndim(), fill=1)
    shape[0] = BATCH
    var alpha = F32(alphas, shape^, clean.device())
    var noise = normal_noise(clean.shape(), clean.device(), rng)
    var noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
    return (noisy^, noise^, F32(time, [BATCH, 4], clean.device()))

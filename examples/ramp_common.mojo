"""Shared step checks and differentiable compositions for the ramp."""

from std.math import sqrt, isfinite
from std.testing import assert_true, assert_equal
from micromojo import AdamW, Device, RNG, Tensor, cross_entropy

comptime F32 = Tensor[DType.float32]
comptime I32 = Tensor[DType.int32]
comptime BATCH = 2
comptime TOKENS = 5
comptime WIDTH = 8
comptime VOCAB = 11


trait Model(Movable):
    comptime dtype: DType = .float32

    def __call__(self, x: Tensor[Self.dtype]) raises -> F32:
        ...

    def parameters(self) -> List[F32]:
        ...


struct Objective[dt: DType](Movable):
    comptime Loss = def(F32, Tensor[Self.dt]) thin raises -> F32

    var target: Tensor[Self.dt]
    var loss: Self.Loss
    var classes: Int
    var l1: Float64
    var l2: Float64

    def __init__(
        out self, target: Tensor[Self.dt], loss: Self.Loss, *, classes: Int = 0, l1: Float64 = 0, l2: Float64 = 0
    ):
        self.target = target.copy()
        self.loss = loss
        self.classes = classes
        self.l1 = l1
        self.l2 = l2

    def __call__(self, prediction: F32, params: List[F32]) raises -> F32:
        var loss = self.loss(prediction, self.target)
        for p in params:
            if p.ndim() > 1:
                if self.l1 != 0:
                    loss = loss + (p.relu() + (-p).relu()).sum() * self.l1
                if self.l2 != 0:
                    loss = loss + p.square().sum() * self.l2
        return loss^


def finite(x: F32) raises:
    for value in x.values():
        assert_true(isfinite(value), "nonfinite tensor")


def check_gradients[M: Model](model: M, x: Tensor[M.dtype], objective: Objective[_], params: List[F32]) raises:
    """Central directional differences for each parameter tensor."""
    var rng = RNG(991)
    var max_error: Float64 = 0
    for i in range(len(params)):
        var p = params[i].copy()
        var original = p.detach() + 0.0
        var direction = rng.uniform(p.shape(), -1, 1, p.device(), requires_grad=False)
        var analytic = (p.grad() * direction).sum().item()
        var epsilon: Float64 = 1e-3
        var matched = False
        var error: Float64 = 0
        for _ in range(3):
            p.assign(original + direction * epsilon)
            var plus = objective(model(x), params).item()
            p.assign(original - direction * epsilon)
            var minus = objective(model(x), params).item()
            p.assign(original)
            var numeric = (Float64(plus) - Float64(minus)) / (2 * epsilon)
            assert_true(isfinite(numeric), "nonfinite finite-difference gradient")
            error = abs(Float64(analytic) - numeric)
            if error <= 2e-3 + 0.03 * abs(Float64(analytic)):
                matched = True
                break
            print(
                "  refining gradient check: parameter", i, "epsilon", epsilon, "analytic", analytic, "numeric", numeric
            )
            epsilon *= 0.25
        if not matched:
            raise Error("directional gradient check failed after refinement")
        max_error = max(max_error, error)
    print("  gradient checks", len(params), "max absolute error", max_error)


def run_probe[M: Model](name: String, model: M, x: Tensor[M.dtype], objective: Objective[_]) raises:
    def fixed_target(step: Int) raises:
        pass

    run_probe(name, model, x, objective, fixed_target)


def run_probe[M: Model, Update: def(Int) raises](
    name: String, model: M, x: Tensor[M.dtype], objective: Objective[_], after_step: Update,
) raises:
    """Keep the objective fixed through finite differences and update it only after AdamW."""
    print("RUN", name)
    var params = model.parameters()
    var opt = AdamW(params, lr=1e-3, weight_decay=0)
    var moments = List[F32]()
    var variances = List[F32]()
    var count = 0
    for p in params:
        assert_true(p.requires_grad())
        assert_true(p.device() == x.device())
        moments.append(F32.full(p.shape(), 0, p.device()))
        variances.append(F32.full(p.shape(), 0, p.device()))
        count += p.numel()
    var beta1: Float64 = 1
    var beta2: Float64 = 1
    for step in range(2):
        opt.zero_grad()
        var logits = model(x)
        assert_true(logits.device() == x.device())
        var expected_shape = objective.target.shape()
        if objective.classes:
            expected_shape.append(objective.classes)
        assert_equal(logits.shape(), expected_shape)
        finite(logits)
        var loss = objective(logits, params)
        assert_true(loss.device() == x.device())
        finite(loss)
        loss.backward()
        var grad_norm: Float64 = 0
        for p in params:
            assert_true(p.grad().device() == x.device())
            assert_equal(p.grad().shape(), p.shape())
            finite(p.grad())
            grad_norm += Float64(p.grad().square().sum().item())
        assert_true(grad_norm > 0, "all gradients are zero")
        if step == 0:
            check_gradients(model, x, objective, params)
        var before = List[List[Float32]]()
        var gradients = List[List[Float32]]()
        var prior_m = List[List[Float32]]()
        var prior_v = List[List[Float32]]()
        for i in range(len(params)):
            before.append(params[i].values())
            gradients.append(params[i].grad().values())
            prior_m.append(moments[i].values())
            prior_v.append(variances[i].values())
        opt.step()
        beta1 *= 0.9
        beta2 *= 0.999
        var changed = 0
        for i in range(len(params)):
            finite(params[i])
            var after = params[i].values()
            var next_m = List[Float32]()
            var next_v = List[Float32]()
            for j in range(len(after)):
                var g = Float64(gradients[i][j])
                var m = 0.9 * Float64(prior_m[i][j]) + 0.1 * g
                var v = 0.999 * Float64(prior_v[i][j]) + 0.001 * g * g
                var expected = Float64(before[i][j]) - 1e-3 * (m / (1 - beta1)) / (sqrt(v / (1 - beta2)) + 1e-8)
                assert_true(abs(Float64(after[j]) - expected) < 2e-6, "incorrect Adam update")
                changed += Int(after[j] != before[i][j])
                next_m.append(Float32(m))
                next_v.append(Float32(v))
            moments[i] = F32(next_m, params[i].shape(), x.device())
            variances[i] = F32(next_v, params[i].shape(), x.device())
        assert_true(changed > 0, "no weights changed")
        after_step(step)
        print("  step", step + 1, "loss", loss.item(), "grad_norm", sqrt(grad_norm), "changed", changed)
    print("PASS", name, "parameters", count, "tensors", len(params))


def probe[M: Model](name: String, model: M, x: Tensor[M.dtype], labels: I32, classes: Int) raises:
    run_probe(name, model, x, Objective(labels, cross_entropy[.int32], classes=classes))

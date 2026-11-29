"""A small supervised training loop on top of the eager autograd tensors.

The loop keeps a GPU step asynchronous: the loss is accumulated on the device
and only read back at logging and evaluation boundaries, gradient clipping
computes its coefficient on the device, and batches come from a device-resident
`DataLoader`.
"""

from std.collections import Dict
from std.math import cos, pi
from std.python import Python, PythonObject
from std.time import perf_counter_ns

from .checkpoint import load_checkpoint, save_checkpoint
from .data import DataLoader
from .losses import cross_entropy
from .optim import OptimizerGroup
from .random import RNG
from .safetensors import SafeArchive
from .state import StateDict, Stateful
from .storage import _Array, clip_global_norm
from .tensor import Tensor
from .tracking import RunLogger


trait Model(Stateful):
    """A stateful network mapping a batch of inputs to logits."""

    def forward(self, x: Tensor) raises -> Tensor:
        ...


@fieldwise_init
struct LRSchedule(Copyable):
    """Learning-rate multiplier: linear warmup then constant, cosine or linear.

    The multiplier scales each optimizer's own base learning rate, so groups
    with different rates keep their ratio.
    """

    var kind: String
    var warmup_steps: Int
    var total_steps: Int
    var min_ratio: Float64

    def __call__(self, step: Int) raises -> Float64:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return Float64(step + 1) / Float64(self.warmup_steps)
        if self.kind == "constant":
            return 1
        var span = max(self.total_steps - self.warmup_steps, 1)
        var progress = min(
            Float64(step - self.warmup_steps) / Float64(span), 1.0
        )
        var decay: Float64
        if self.kind == "cosine":
            decay = 0.5 * (1 + cos(pi * progress))
        elif self.kind == "linear":
            decay = 1 - progress
        else:
            raise Error(t"unknown learning-rate schedule {self.kind}")
        return self.min_ratio + (1 - self.min_ratio) * decay


@fieldwise_init
struct TrainConfig(Copyable):
    var epochs: Int
    var max_steps: Int  # <= 0 means epochs * len(train loader)
    var schedule: String
    var warmup_steps: Int
    var min_lr_ratio: Float64
    var grad_clip: Float32  # <= 0 disables clipping (the norm is still logged)
    var log_every: Int
    var eval_every: Int  # <= 0 evaluates once per epoch
    var checkpoint_every: Int  # <= 0 checkpoints only at evaluations
    var flops_per_sample: Float64  # forward+backward FLOPs; 0 skips TFLOPS
    var resume: String  # checkpoint path, or empty

    @staticmethod
    def defaults() -> Self:
        return Self(
            epochs=1,
            max_steps=0,
            schedule="cosine",
            warmup_steps=0,
            min_lr_ratio=0.0,
            grad_clip=1.0,
            log_every=50,
            eval_every=0,
            checkpoint_every=0,
            flops_per_sample=0,
            resume="",
        )

    def to_python(self) raises -> PythonObject:
        var config = Python.dict()
        config["epochs"] = self.epochs
        config["max_steps"] = self.max_steps
        config["lr_schedule"] = self.schedule
        config["warmup_steps"] = self.warmup_steps
        config["min_lr_ratio"] = self.min_lr_ratio
        config["grad_clip"] = Float64(self.grad_clip)
        config["log_every"] = self.log_every
        config["eval_every"] = self.eval_every
        config["checkpoint_every"] = self.checkpoint_every
        config["resume"] = self.resume
        return config


@fieldwise_init
struct EvalResult(Copyable, Writable):
    var loss: Float64
    var accuracy: Float64
    var samples: Int


@fieldwise_init
struct TrainResult(Copyable, Writable):
    var steps: Int
    var best_accuracy: Float64
    var final: EvalResult
    var samples_per_second: Float64


def _scalar_like(anchor: Tensor, value: Float32) raises -> Tensor:
    return Tensor(anchor._node[].data.filled(1, value), [], False)


def clip_grad_norm(params: List[Tensor], max_norm: Float32) raises -> Tensor:
    """Scale gradients in place so their global L2 norm is at most `max_norm`.

    Returns the pre-clipping norm as a device scalar. Nothing is read back to
    the host, so a GPU step stays asynchronous. `max_norm <= 0` only measures.
    """
    if not params:
        raise Error("clip_grad_norm requires parameters")
    var grads = List[_Array](capacity=len(params))
    var fused = True
    for p in params:
        var grad = p.grad_tensor()
        ref node = grad._node[]
        fused = fused and (
            node.layout.contiguous()
            and node.layout.offset == 0
            and node.layout.size == node.data.size()
        )
        grads.append(node.data.copy())
    if fused:
        return Tensor(clip_global_norm(grads, max_norm), [], False)
    return _clip_grad_norm_views(params, max_norm)


def _clip_grad_norm_views(
    params: List[Tensor], max_norm: Float32
) raises -> Tensor:
    var grads = List[Tensor](capacity=len(params))
    for p in params:
        grads.append(p.grad_tensor())
    var total = (grads[0] * grads[0]).sum()
    for i in range(1, len(grads)):
        total = total + (grads[i] * grads[i]).sum()
    var norm = total.sqrt()
    if max_norm > 0:
        # coefficient = min(1, max_norm / (norm + eps)), computed on device.
        var one = _scalar_like(norm, 1)
        var ratio = _scalar_like(norm, max_norm) / (
            norm + _scalar_like(norm, 1e-6)
        )
        var coefficient = one - (one - ratio).relu()
        for g in grads:
            g.assign(g * coefficient)
    return norm^


def evaluate[
    M: Model
](model: M, mut loader: DataLoader) raises -> EvalResult:
    """Mean cross entropy and top-1 accuracy over every sample in `loader`."""
    var total_loss: Float64 = 0
    var correct = 0
    var seen = 0
    for index in range(len(loader)):
        var batch = loader.batch(0, index)
        var logits = model.forward(batch[0]).detach()
        total_loss += Float64(
            cross_entropy(logits, batch[1], reduction="sum").item()
        )
        var scores = logits.values()
        var labels = batch[1].values()
        var classes = len(scores) // len(labels)
        for row in range(len(labels)):
            var best = 0
            for c in range(1, classes):
                if scores[row * classes + c] > scores[row * classes + best]:
                    best = c
            correct += Int(best == Int(labels[row]))
        seen += len(labels)
    return EvalResult(
        total_loss / Float64(seen), Float64(correct) / Float64(seen), seen
    )


struct Trainer[M: Model]:
    """Fit a classifier with cross entropy, scheduling, clipping and tracking.
    """

    var config: TrainConfig
    var _base_lrs: List[Float32]

    def __init__(out self, config: TrainConfig):
        self.config = config.copy()
        self._base_lrs = []

    def _state(
        self, model: Self.M, optimizer: OptimizerGroup
    ) raises -> StateDict:
        var state = StateDict()
        model.add_state(state, "model")
        optimizer.add_state(state, "optim")
        return state^

    def _save(
        self,
        path: String,
        model: Self.M,
        optimizer: OptimizerGroup,
        rng: RNG,
        step: Int,
        best: Float64,
    ) raises:
        var metadata = Dict[String, String]()
        metadata["step"] = String(step)
        metadata["best_accuracy"] = String(best)
        metadata["format"] = "mojograd.trainer.v1"
        # Base rates are restored with the optimizer; the schedule reapplies.
        for i in range(len(optimizer)):
            optimizer[i].set_learning_rate(self._base_lrs[i])
        save_checkpoint(path, self._state(model, optimizer), rng, metadata=metadata)

    def fit(
        mut self,
        model: Self.M,
        mut optimizer: OptimizerGroup,
        mut train: DataLoader,
        mut val: DataLoader,
        mut rng: RNG,
        mut logger: RunLogger,
    ) raises -> TrainResult:
        ref config = self.config
        var steps_per_epoch = len(train)
        var total_steps = (
            config.max_steps if config.max_steps
            > 0 else config.epochs * steps_per_epoch
        )
        var eval_every = (
            config.eval_every if config.eval_every > 0 else steps_per_epoch
        )
        var schedule = LRSchedule(
            config.schedule,
            config.warmup_steps,
            total_steps,
            config.min_lr_ratio,
        )
        self._base_lrs = []
        for i in range(len(optimizer)):
            self._base_lrs.append(optimizer[i].learning_rate())
        var params = optimizer.parameters()

        var step = 0
        var best: Float64 = -1
        if config.resume:
            var state = self._state(model, optimizer)
            load_checkpoint(config.resume, state, rng)
            var meta = SafeArchive(config.resume).metadata()
            step = Int(meta["step"])
            best = Float64(meta["best_accuracy"])
            for i in range(len(optimizer)):
                self._base_lrs[i] = optimizer[i].learning_rate()
            print(t"resumed from {config.resume} at step {step}")

        var checkpoints = logger.run_dir + "/checkpoints"
        var final = EvalResult(0, 0, 0)
        var loss_sum: Optional[Tensor] = None
        var norm_sum: Optional[Tensor] = None
        var window_steps = 0
        var window_samples = 0
        # [samples, nanoseconds] across logged windows (excludes evaluation).
        var totals: List[Int] = [0, 0]
        var window_start = perf_counter_ns()

        while step < total_steps:
            var epoch = step // steps_per_epoch
            var batch = train.batch(epoch, step % steps_per_epoch)
            var multiplier = schedule(step)
            for i in range(len(optimizer)):
                optimizer[i].set_learning_rate(
                    Float32(Float64(self._base_lrs[i]) * multiplier)
                )
            var loss = cross_entropy(model.forward(batch[0]), batch[1])
            loss.backward()
            var norm = clip_grad_norm(params, config.grad_clip)
            optimizer.step()
            optimizer.zero_grad()

            var detached = loss.detach()
            if case .Some(running) = loss_sum:
                loss_sum = running + detached
                norm_sum = norm_sum.value() + norm
            else:
                loss_sum = detached^
                norm_sum = norm^
            step += 1
            window_steps += 1
            window_samples += batch[1].numel()

            var evaluate_now = step % eval_every == 0 or step == total_steps
            if step % config.log_every == 0 or evaluate_now:
                # Reading the loss synchronizes the device: time stops here.
                var mean_loss = Float64(loss_sum.value().item()) / Float64(
                    window_steps
                )
                var mean_norm = Float64(norm_sum.value().item()) / Float64(
                    window_steps
                )
                var elapsed = Int(perf_counter_ns() - window_start)
                totals[0] += window_samples
                totals[1] += elapsed
                var seconds = Float64(elapsed) / 1e9
                var throughput = Float64(window_samples) / seconds
                var metrics: List[Tuple[String, Float64]] = [
                    ("train/loss", mean_loss),
                    ("train/grad_norm", mean_norm),
                    ("train/lr", Float64(optimizer[0].learning_rate())),
                    ("train/epoch", Float64(step) / Float64(steps_per_epoch)),
                    ("perf/samples_per_second", throughput),
                    (
                        "perf/step_ms",
                        Float64(elapsed) / 1e6 / Float64(window_steps),
                    ),
                ]
                if config.flops_per_sample > 0:
                    metrics.append(
                        (
                            "perf/tflops",
                            throughput * config.flops_per_sample / 1e12,
                        )
                    )
                logger.log(step, metrics)
                print(
                    t"step {step}/{total_steps} epoch {epoch} loss"
                    t" {mean_loss} lr {optimizer[0].learning_rate()}"
                    t" samples/s {Int(throughput)}"
                )
                loss_sum = None
                norm_sum = None
                window_steps = 0
                window_samples = 0
                window_start = perf_counter_ns()

            if evaluate_now:
                final = evaluate(model, val)
                logger.log(
                    step,
                    [
                        ("val/loss", final.loss),
                        ("val/accuracy", final.accuracy),
                    ],
                )
                print(
                    t"  eval loss {final.loss} accuracy"
                    t" {final.accuracy * 100}%"
                )
                var aliases: List[String] = ["latest"]
                if final.accuracy > best:
                    best = final.accuracy
                    aliases.append("best")
                var path = String(t"{checkpoints}/step_{step}.safetensors")
                self._save(path, model, optimizer, rng, step, best)
                var meta = Python.dict()
                meta["step"] = step
                meta["val_loss"] = final.loss
                meta["val_accuracy"] = final.accuracy
                logger.log_checkpoint(path, aliases, meta)
                window_start = perf_counter_ns()
            elif config.checkpoint_every > 0 and step % config.checkpoint_every == 0:
                self._save(
                    String(t"{checkpoints}/step_{step}.safetensors"),
                    model,
                    optimizer,
                    rng,
                    step,
                    best,
                )
                window_start = perf_counter_ns()

        var rate: Float64 = 0
        if totals[1] > 0:
            rate = Float64(totals[0]) * 1e9 / Float64(totals[1])
        logger.summary("best/val_accuracy", best)
        logger.summary("perf/mean_samples_per_second", rate)
        return TrainResult(step, best, final^, rate)

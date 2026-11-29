"""Train an MNIST classifier with the mojograd Trainer and track it in W&B.

    pixi run train-mnist -- --device gpu --epochs 5
    pixi run train-mnist -- --device cpu --model cnn --wandb offline

Flags (all optional):
  --device cpu|gpu          default gpu when available
  --model mlp|cnn           default mlp
  --hidden N                MLP width (default 1024)
  --epochs N --batch-size N --lr F --weight-decay F --warmup N
  --optimizer adamw|muon    muon = Muon on matrices + AdamW elsewhere
  --grad-clip F             <= 0 disables clipping
  --train-limit N           use the first N training images
  --seed N
  --wandb online|offline|disabled   default online
  --project NAME --group NAME --name NAME
  --resume PATH             continue from a trainer checkpoint
"""

from std.os import getenv
from std.sys import argv, has_accelerator, num_logical_cores
from std.python import Python

from mojograd import (
    AdamW,
    ArrayDataset,
    Conv2d,
    DataLoader,
    GPU,
    Linear,
    Model,
    Muon,
    Optimizer,
    OptimizerGroup,
    RNG,
    RunLogger,
    Tensor,
    TrainConfig,
    Trainer,
    get_parameters,
    mnist,
    timestamp,
)
from mojograd.state import StateDict, Stateful, _state_key

comptime MNIST_MEAN: Float32 = 0.1307
comptime MNIST_STD: Float32 = 0.3081


struct MLP(Model):
    var l1: Linear
    var l2: Linear
    var l3: Linear

    def __init__(
        out self, mut rng: RNG, hidden: Int, device: Optional[GPU]
    ) raises:
        self.l1 = Linear(rng, 784, hidden, device=device)
        self.l2 = Linear(rng, hidden, hidden, device=device)
        self.l3 = Linear(rng, hidden, 10, device=device)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.l1.add_state(state, _state_key(prefix, "l1"))
        self.l2.add_state(state, _state_key(prefix, "l2"))
        self.l3.add_state(state, _state_key(prefix, "l3"))

    def forward(self, x: Tensor) raises -> Tensor:
        return self.l3(self.l2(self.l1(x).relu()).relu())

    @staticmethod
    def flops_per_sample(hidden: Int) -> Float64:
        # Forward + backward is ~3x the forward multiply-adds, 2 FLOPs each.
        return 6.0 * Float64(784 * hidden + hidden * hidden + hidden * 10)


struct CNN(Model):
    var c1: Conv2d
    var c2: Conv2d
    var fc1: Linear
    var fc2: Linear

    def __init__(out self, mut rng: RNG, device: Optional[GPU]) raises:
        self.c1 = Conv2d(rng, 1, 32, [3, 3], device=device)
        self.c2 = Conv2d(rng, 32, 64, [3, 3], device=device)
        self.fc1 = Linear(rng, 64 * 5 * 5, 128, device=device)
        self.fc2 = Linear(rng, 128, 10, device=device)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.c1.add_state(state, _state_key(prefix, "c1"))
        self.c2.add_state(state, _state_key(prefix, "c2"))
        self.fc1.add_state(state, _state_key(prefix, "fc1"))
        self.fc2.add_state(state, _state_key(prefix, "fc2"))

    def forward(self, x: Tensor) raises -> Tensor:
        var h = self.c1(x).relu().max_pool2d([2, 2])  # 13x13
        h = self.c2(h).relu().max_pool2d([2, 2])  # 5x5
        var batch = h.shape()[0]
        return self.fc2(self.fc1(h.reshape([batch, 64 * 5 * 5])).relu())

    @staticmethod
    def flops_per_sample() -> Float64:
        var forward = (
            26 * 26 * 32 * 9
            + 11 * 11 * 64 * 32 * 9
            + 64 * 25 * 128
            + 128 * 10
        )
        return 6.0 * Float64(forward)


struct Args(Copyable):
    var values: Dict[String, String]

    def __init__(out self) raises:
        self.values = Dict[String, String]()
        var args = argv()
        var i = 1
        while i < len(args):
            var key = String(args[i])
            if key == "--":
                i += 1
                continue
            if not key.startswith("--") or i + 1 >= len(args):
                raise Error(t"expected --flag value pairs, got {key}")
            self.values[String(key[byte=2:])] = String(args[i + 1])
            i += 2

    def get(self, key: String, default: String) -> String:
        return self.values.get(key, default)

    def int(self, key: String, default: Int) raises -> Int:
        return Int(self.get(key, String(default)))

    def float(self, key: String, default: Float64) raises -> Float64:
        return Float64(self.get(key, String(default)))


def optimizer_for[
    M: Stateful
](model: M, kind: String, lr: Float32, weight_decay: Float32) raises -> OptimizerGroup:
    var params = get_parameters(model)
    if kind == "adamw":
        return OptimizerGroup(
            [AdamW(params, lr=lr, weight_decay=weight_decay).optimizer.copy()]
        )
    if kind == "muon":
        var matrices = List[Tensor]()
        var others = List[Tensor]()
        for p in params:
            if len(p.shape()) >= 2:
                matrices.append(p.copy())
            else:
                others.append(p.copy())
        var muon = Muon(matrices, lr=lr * 20, weight_decay=weight_decay)
        var adam = AdamW(others, lr=lr, weight_decay=0)
        return OptimizerGroup([muon.optimizer.copy(), adam.optimizer.copy()])
    raise Error(t"unknown optimizer {kind}")


def run[
    M: Model
](
    model: M,
    mut rng: RNG,
    args: Args,
    device: Optional[GPU],
    device_name: String,
    model_name: String,
    flops: Float64,
) raises:
    var data_dir = getenv(
        "MNIST_DIR", getenv("HOME") + "/.cache/mojograd/mnist"
    )
    var flatten = model_name == "mlp"
    var data = mnist(data_dir)
    var train_set = ArrayDataset.from_images(
        data[0],
        mean=MNIST_MEAN,
        std=MNIST_STD,
        limit=args.int("train-limit", -1),
        flatten=flatten,
        device=device,
    )
    var val_set = ArrayDataset.from_images(
        data[1], mean=MNIST_MEAN, std=MNIST_STD, flatten=flatten, device=device
    )
    var seed = args.int("seed", 0)
    var batch_size = args.int("batch-size", 256)
    var train = DataLoader(train_set, batch_size, shuffle=True, seed=seed)
    var val = DataLoader(
        val_set, 1000, shuffle=False, drop_last=False, seed=seed
    )

    var lr = Float32(args.float("lr", 1e-3))
    var weight_decay = Float32(args.float("weight-decay", 0.01))
    var optimizer_kind = args.get("optimizer", "adamw")
    var optimizer = optimizer_for(model, optimizer_kind, lr, weight_decay)

    var config = TrainConfig.defaults()
    config.epochs = args.int("epochs", 3)
    config.max_steps = args.int("max-steps", 0)
    config.warmup_steps = args.int("warmup", 100)
    config.grad_clip = Float32(args.float("grad-clip", 1.0))
    config.log_every = args.int("log-every", 50)
    config.eval_every = args.int("eval-every", 0)
    config.flops_per_sample = flops
    config.resume = args.get("resume", "")

    var parameters = 0
    for p in get_parameters(model):
        parameters += p.numel()
    var hyper = config.to_python()
    hyper["model"] = model_name
    hyper["hidden"] = args.int("hidden", 1024)
    hyper["parameters"] = parameters
    hyper["optimizer"] = optimizer_kind
    hyper["lr"] = Float64(lr)
    hyper["weight_decay"] = Float64(weight_decay)
    hyper["batch_size"] = batch_size
    hyper["seed"] = seed
    hyper["dataset"] = "mnist"
    hyper["train_samples"] = train_set.count
    hyper["val_samples"] = val_set.count
    hyper["device"] = device_name
    hyper["cpu_threads"] = num_logical_cores()
    hyper["framework"] = "mojograd"
    hyper["toolchain"] = "mojo 1.2.0 / max-core 26.7.0"

    var name = args.get(
        "name", String(t"{model_name}-{optimizer_kind}-{device_name}-{timestamp()}")
    )
    var tags: List[String] = [model_name, optimizer_kind, device_name, "mnist"]
    var logger = RunLogger(
        project=args.get("project", "mojograd"),
        name=name,
        config=hyper,
        group=args.get("group", "mnist-" + model_name),
        tags=tags,
        notes=args.get("notes", ""),
        mode=args.get("wandb", "online"),
    )
    if logger.wandb_enabled:
        print("W&B run:", logger.url())
    print(
        t"{model_name} with {parameters} parameters on {device_name},"
        t" {len(train)} steps/epoch"
    )
    var trainer = Trainer[M](config)
    var exit_code = 1
    try:
        var result = trainer.fit(model, optimizer, train, val, rng, logger)
        print(
            t"done: {result.steps} steps, best val accuracy"
            t" {result.best_accuracy * 100}%, {Int(result.samples_per_second)}"
            t" samples/s"
        )
        exit_code = 0
    finally:
        logger.finish(exit_code)


def main() raises:
    var args = Args()
    var want_gpu = args.get("device", "gpu" if has_accelerator() else "cpu")
    var device: Optional[GPU] = None
    var device_name = String("cpu")
    if want_gpu == "gpu":
        comptime if not has_accelerator():
            raise Error("no GPU was detected; use --device cpu")
        var gpu = GPU()
        device_name = gpu.name().replace(" ", "-").lower()
        device = gpu^
    var rng = RNG(args.int("seed", 0))
    var model_name = args.get("model", "mlp")
    if model_name == "mlp":
        var hidden = args.int("hidden", 1024)
        var model = MLP(rng, hidden, device)
        run(model, rng, args, device, device_name, "mlp", MLP.flops_per_sample(hidden))
    elif model_name == "cnn":
        var model = CNN(rng, device)
        run(model, rng, args, device, device_name, "cnn", CNN.flops_per_sample())
    else:
        raise Error(t"unknown model {model_name}")

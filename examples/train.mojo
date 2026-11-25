from std.sys import argv
from mojograd import AdamW, GPU, Muon, OptimizerGroup, Tensor


def train(x: Tensor, target: Tensor, weight: Tensor, bias: Tensor) raises:
    var weights = Muon(weight, lr=0.04, weight_decay=0.01)
    var biases = AdamW(bias, lr=0.02)
    var optimizer = OptimizerGroup(
        [weights.optimizer.copy(), biases.optimizer.copy()]
    )
    for epoch in range(51):
        var prediction = (x @ weight + bias).relu()
        var error = prediction - target
        var loss = (error * error).mean()
        if epoch % 10 == 0:
            print("epoch", epoch, "loss", loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print("weight", weight.values())
    print("bias", bias.values())


def main() raises:
    var inputs: List[Float32] = [0, 0, 0, 1, 1, 0, 1, 1]
    var targets: List[Float32] = [0, 0, 1, 2, 2, 0, 3, 1]
    var weights: List[Float32] = [0.5, -0.25, 0.5, 0.5]
    var biases: List[Float32] = [0.25, 0.125]
    if len(argv()) > 1 and argv()[1] == "gpu":
        var device = GPU()
        train(
            Tensor.on_gpu(device, inputs, [4, 2]),
            Tensor.on_gpu(device, targets, [4, 2]),
            Tensor.on_gpu(device, weights, [2, 2], requires_grad=True),
            Tensor.on_gpu(device, biases, [2], requires_grad=True),
        )
    else:
        train(
            Tensor(inputs^, [4, 2]),
            Tensor(targets^, [4, 2]),
            Tensor(weights^, [2, 2], requires_grad=True),
            Tensor(biases^, [2], requires_grad=True),
        )

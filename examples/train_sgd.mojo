from mojograd import Tensor


def main() raises:
    # Fit y = ReLU(2x - 1) on four examples.
    var x = Tensor([0, 1, 2, 3], [4, 1])
    var target = Tensor([0, 1, 3, 5], [4, 1])
    var weight = Tensor([0.5], [1, 1], requires_grad=True)
    var bias = Tensor([0.25], [1], requires_grad=True)
    for epoch in range(101):
        var prediction = (x @ weight + bias).relu()
        var error = prediction - target
        var loss = (error * error).mean()
        if epoch % 25 == 0:
            print("epoch", epoch, "loss", loss.item())
        loss.backward()
        weight = weight.sgd(0.1)
        bias = bias.sgd(0.1)
    print("weight", weight.item(), "bias", bias.item())

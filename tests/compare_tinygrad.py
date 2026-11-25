# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Compare the Mojo training example to the same training loop in tinygrad."""

import argparse
import json
import math
import subprocess
from importlib.metadata import version
from pathlib import Path

from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parents[1]


def tensor_result(tensor):
    return {
        "shape": list(tensor.shape),
        "dtype": "float32" if tensor.dtype == dtypes.float32 else tensor.dtype.name,
        "device": tensor.device,
        "values": tensor.flatten().tolist(),
    }


def expected_error(action, error_type):
    try:
        action()
    except error_type as error:
        return {"type": type(error).__name__, "message": str(error)}
    raise AssertionError(f"expected {error_type.__name__}")


def layer_relu_backward():
    x = Tensor([[1., -2., 3.], [-2., 3., 1.]], device="CPU")
    weight = Tensor([[1., 2.], [-1., 3.], [1., -1.]], device="CPU")
    bias = Tensor([0.5, 0.25], device="CPU")
    loss = (x @ weight + bias).relu().square().mean()
    dx, dw, db = loss.gradient(x, weight, bias)
    return {"loss": tensor_result(loss), "dx": tensor_result(dx),
            "dw": tensor_result(dw), "db": tensor_result(db)}


def axis_sum():
    x = Tensor([[1., 2., 3.], [4., 5., 6.]], device="CPU")
    y = x.sum(axis=-1, keepdim=True)
    seed = Tensor([[2.], [-3.]], device="CPU")
    dx, = y.gradient(x, gradient=seed)
    return {"output": tensor_result(y), "dx": tensor_result(dx),
            "invalid_axis": expected_error(lambda: x.sum(axis=2), IndexError)}


def empty_view():
    x = Tensor.empty(3, 2, 0, device="CPU", dtype=dtypes.float32)
    y = x.reshape(7, 0)
    return {"input": tensor_result(x), "output": tensor_result(y),
            "invalid_reshape": expected_error(lambda: x.reshape(()), ValueError)}


def stored_parameter():
    weight = Tensor([0.5, -1.], device="CPU").realize()
    layer = {"weight": weight}
    optimizer = nn.optim.AdamW([weight], lr=0.02)
    before = tensor_result(layer["weight"])
    gradient = Tensor([1., -2.], device="CPU")
    with Context(TRAINING=1):
        (weight * gradient).sum().backward()
        optimizer.step()
    return {"before": before, "stored": tensor_result(layer["weight"]),
            "registered": tensor_result(optimizer.params[0]),
            "same_handle": layer["weight"] is optimizer.params[0]}


REFERENCE_CASES = {
    "layer_relu_backward": layer_relu_backward,
    "axis_sum": axis_sum,
    "empty_view": empty_view,
    "stored_parameter": stored_parameter,
}


def reference():
    x = Tensor([[0.0], [1.0], [2.0], [3.0]], device="CPU")
    target = Tensor([[0.0], [1.0], [3.0], [5.0]], device="CPU")
    weight = Tensor([[0.5]], device="CPU")
    bias = Tensor([0.25], device="CPU")
    checkpoints = {}
    for epoch in range(101):
        error = (x @ weight + bias).relu() - target
        loss = (error * error).mean()
        if epoch % 25 == 0:
            checkpoints[epoch] = loss.item()
        dw, db = loss.gradient(weight, bias)
        weight = (weight - 0.1 * dw).detach().realize()
        bias = (bias - 0.1 * db).detach().realize()
    return checkpoints, weight.item(), bias.item()


def check_sgd():
    output = subprocess.check_output(["pixi", "run", "train-sgd"], cwd=ROOT, text=True)
    losses, weight, bias = reference()
    expected = [*losses.values(), weight, bias]
    lines = output.strip().splitlines()
    observed = []
    for epoch, line in zip(losses, lines[:-1], strict=True):
        prefix, step, label, loss = line.split()
        assert (prefix, int(step), label) == ("epoch", epoch, "loss")
        observed.append(float(loss))
    w_label, w_value, b_label, b_value = lines[-1].split()
    assert (w_label, b_label) == ("weight", "bias")
    observed.extend([float(w_value), float(b_value)])
    for actual, ref in zip(observed, expected, strict=True):
        assert math.isclose(actual, ref, rel_tol=1e-5, abs_tol=1e-6), (actual, ref)
    print("All five loss checkpoints and both final parameters match tinygrad.")


def reference_training():
    x = Tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device="CPU")
    target = Tensor([[0., 0.], [1., 2.], [2., 0.], [3., 1.]], device="CPU")
    weight = Tensor([[0.5, -0.25], [0.5, 0.5]], device="CPU")
    bias = Tensor([0.25, 0.125], device="CPU")
    weights = nn.optim.Muon([weight], lr=0.04, weight_decay=0.01)
    biases = nn.optim.AdamW([bias], lr=0.02)
    losses = {}
    with Context(TRAINING=1):
        for epoch in range(51):
            loss = ((x @ weight + bias).relu() - target).square().mean()
            if epoch % 10 == 0:
                losses[epoch] = loss.item()
            weight.grad, bias.grad = loss.gradient(weight, bias)
            # Both derivatives must refer to the same forward-pass weights.
            Tensor.realize(weight.grad, bias.grad)
            weights.step()
            biases.step()
    return losses, weight.flatten().tolist(), bias.tolist()


def check_training(task, reference):
    losses, weight, bias = reference
    output = subprocess.check_output(["pixi", "run", task], cwd=ROOT, text=True)
    lines = output.strip().splitlines()
    for (epoch, expected), line in zip(losses.items(), lines[:-2], strict=True):
        prefix, step, label, value = line.split()
        assert (prefix, int(step), label) == ("epoch", epoch, "loss")
        assert math.isclose(float(value), expected, abs_tol=2e-6), (epoch, value, expected)
    for label, line, values in zip(("weight", "bias"), lines[-2:], (weight, bias), strict=True):
        name, array = line.split(" ", 1)
        assert label == name
        for actual, expected in zip(json.loads(array), values, strict=True):
            assert math.isclose(actual, expected, abs_tol=1e-5), (label, actual, expected)
    print(f"{task} matches tinygrad at six checkpoints and on all final parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="also compare the Mojo GPU run")
    mode.add_argument("--reference-cases", action="store_true", help="emit the named CPU oracle results as JSON")
    args = parser.parse_args()
    if version("tinygrad") != "0.14.0":
        parser.exit(1, "the oracle requires tinygrad 0.14.0\n")
    if args.reference_cases:
        print(json.dumps({name: case() for name, case in REFERENCE_CASES.items()}, allow_nan=False, indent=2))
    else:
        check_sgd()
        training = reference_training()
        check_training("train", training)
        if args.gpu:
            check_training("train-gpu", training)

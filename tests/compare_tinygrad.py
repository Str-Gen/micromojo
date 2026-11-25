# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Compare the Mojo training example to the same training loop in tinygrad."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from tinygrad import Tensor, nn
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument("--gpu", action="store_true", help="also compare the Mojo GPU run")
    args = parser.parse_args()
    check_sgd()
    reference = reference_training()
    check_training("train", reference)
    if args.gpu:
        check_training("train-gpu", reference)

# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Compare named native Mojo fixtures against the pinned tinygrad CPU oracle."""

import argparse
import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, pvariance
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tinygrad import GlobalCounters, Tensor, TinyJit, UOp, Variable, dtypes, nn
from tinygrad.device import Device
from tinygrad.dtype import least_upper_dtype, strong_dtype
from tinygrad.engine.realize import run_linear
from tinygrad.helpers import Context, Target, cpu_profile
from tinygrad.renderer.ptx import PTXRenderer
from tinygrad.uop.ops import AxisType, KernelInfo

from replay_support import check_gpu_placement

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "tests/fixtures/tinygrad.tsv"


def read_inputs(path):
    inputs = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        name, dims, data = line.split("\t")
        if name in inputs:
            raise ValueError(f"duplicate fixture input {name}")
        shape = [] if dims == "-" else [int(dim) for dim in dims.split(",")]
        tokens = [] if data == "-" else data.split(",")
        values = [float(token) for token in tokens]
        if (any(dim < 0 for dim in shape) or math.prod(shape) != len(values)
                or any(not math.isfinite(value) and token not in {"inf", "-inf", "nan"}
                       for value, token in zip(values, tokens, strict=True))):
            raise ValueError(f"invalid fixture tensor {name}")
        inputs[name] = shape, values
    return inputs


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


def layer_relu_backward(tensor):
    x, weight, bias = (tensor(name) for name in ("x", "weight", "bias"))
    loss = (x @ weight + bias).relu().square().mean()
    dx, dw, db = loss.gradient(x, weight, bias)
    return {"loss": tensor_result(loss), "dx": tensor_result(dx),
            "dw": tensor_result(dw), "db": tensor_result(db)}


def axis_sum(tensor):
    x = tensor("x")
    y = x.sum(axis=-1, keepdim=True)
    dx, = y.gradient(x, gradient=tensor("seed"))
    expected_error(lambda: x.sum(axis=2), IndexError)
    return {"output": tensor_result(y), "dx": tensor_result(dx),
            "other_axis": tensor_result(x.sum(axis=0, keepdim=True)),
            "invalid_axis": "axis_out_of_range"}


def axis_reductions(tensor):
    def view(x):
        return x[:, ::-1].permute(1, 0, 2)

    x = tensor("x")
    peak = view(x).max(axis=(-1, 0), keepdim=False).unsqueeze(-1)
    dx, = peak.gradient(x, gradient=tensor("seed"))
    variance_source = tensor("x")
    variance = view(variance_source).var(axis=(-1, 0), correction=1)
    dvariance, = variance.unsqueeze(-1).gradient(variance_source, gradient=tensor("seed"))
    x = view(tensor("x"))
    empty = tensor("empty")
    expected_error(lambda: x.sum(axis=(0, -3)), RuntimeError)
    results = {
        "sum": x.sum(axis=(-1, 0), keepdim=True),
        "none": x.sum(axis=()),
        "mean": x.mean(axis=(-1, 0)),
        "min": x.min(axis=(-1, 0)),
        "variance": variance,
        "dvariance": dvariance,
        "std": x.std(axis=(-1, 0), keepdim=True, correction=0),
        "max": peak,
        "dx": dx,
        "empty_sum": empty.sum(axis=1),
        "empty_mean": empty.mean(axis=1),
        "empty_min": empty.min(axis=1),
        "empty_max": empty.max(axis=1),
        "empty_output": empty.sum(axis=0, keepdim=True),
        "empty_variance": empty.var(axis=1),
        "singleton_variance": x[:, :1].var(axis=1),
        "scalar_sum": Tensor(7., dtype=dtypes.float32, device="CPU").sum(axis=-1),
    }
    return {field: typed_tensor_result(value) for field, value in results.items()} | {
        "duplicate_axis": "duplicate_axis",
    }


def reduction_backward(tensor):
    x = tensor("x")
    product = x.prod(-1)
    dproduct, = product.gradient(x, gradient=tensor("seed"))
    x = tensor("x")
    scan = x[:, ::-1].T.cumsum(0)
    dscan, = scan.gradient(x, gradient=tensor("scan_seed"))
    return {field: typed_tensor_result(value) for field, value in {
        "prod": product, "dprod": dproduct, "scan": scan, "dscan": dscan,
        "empty_prod": x[:, :0].prod(-1),
    }.items()}


def stable_normalization(tensor):
    x = tensor("x")
    seed = tensor("seed")
    probabilities = x.softmax(-1)
    dx, = probabilities.gradient(x, gradient=seed)
    special = tensor("special")
    empty = tensor("empty")
    results = {
        "softmax": probabilities,
        "log_softmax": tensor("x").log_softmax(-1),
        "logsumexp": tensor("x").logsumexp(axis=(-1, 0), keepdim=True),
        "dx": dx,
        "special_softmax": special.softmax(-1),
        "special_log_softmax": special.log_softmax(-1),
        "special_logsumexp": special.logsumexp(-1),
        "empty_softmax": empty.softmax(1),
        "empty_logsumexp": empty.logsumexp(1),
    }
    return {field: typed_tensor_result(value) for field, value in results.items()}


def typed_reductions(tensor):
    signed = tensor("x").cast(dtypes.int8)
    unsigned = tensor("x").abs().cast(dtypes.uint8)
    flags = signed > 0
    empty = tensor("empty").cast(dtypes.bool)
    half = tensor("half").cast(dtypes.float16)
    results = {
        "signed_sum": signed.sum(-1, keepdim=True),
        "unsigned_sum": unsigned.sum(-1),
        "signed_prod": signed.prod(-1),
        "wide_prod": signed.prod(-1, dtype=dtypes.int32),
        "explicit_sum": signed.sum(-1, dtype=dtypes.int16),
        "bool_sum": flags.sum(0),
        "bool_prod": flags.prod(0),
        "any": signed.any(0),
        "all": flags.all(-1, keepdim=True),
        "empty_any": empty.any(-1),
        "empty_all": empty.all(-1),
        "empty_prod": empty.prod(-1),
        "half_sum": half.sum(-1),
        "half_mean": half.mean(-1),
        "integer_mean": signed.mean(-1),
    }
    return {field: typed_tensor_result(value) for field, value in results.items()}


def scans_ordering(tensor):
    x = tensor("x").cast(dtypes.int8).T
    empty = tensor("empty")
    low, low_idx = x.cummin(0)
    high, high_idx = x.cummax(-2)
    ascending, ascending_idx = x.sort(dim=0)
    top, top_idx = x.topk(3, dim=0)
    bottom, bottom_idx = x.topk(3, dim=0, largest=False)
    zero, zero_idx = x.topk(0, dim=0)
    expected_error(lambda: x.topk(6, dim=0), ValueError)
    expected_error(lambda: x.topk(1, sorted_=False), NotImplementedError)
    results = {
        "cumsum": x.cumsum(-2),
        "cumprod": x.cumprod(-2),
        "low": low, "low_idx": low_idx,
        "high": high, "high_idx": high_idx,
        "ascending": ascending, "ascending_idx": ascending_idx,
        "descending_idx": x.argsort(0, descending=True),
        "top": top, "top_idx": top_idx,
        "bottom": bottom, "bottom_idx": bottom_idx,
        "zero": zero, "zero_idx": zero_idx,
        "argmax": x.argmax(0, keepdim=True),
        "argmin": x.argmin(0),
        "flat_argmin": x.argmin(),
        "empty_argmax": empty.argmax(1),
        "empty_scan": empty.cumsum(1),
    }
    return {field: typed_tensor_result(value) for field, value in results.items()} | {
        "invalid_count": "out_of_range", "unsorted": "unsupported",
    }


def empty_view(tensor):
    x = tensor("x")
    y = x.reshape(7, 0)
    error = expected_error(lambda: x.reshape(()), ValueError)
    if "size mismatch" not in error["message"]:
        raise AssertionError(f"unexpected reshape error: {error}")
    return {"input": tensor_result(x), "output": tensor_result(y),
            "restored": tensor_result(y.reshape(x.shape)), "invalid_reshape": "size_mismatch"}


def scalar_roundtrip(tensor):
    x = tensor("x").realize()
    singleton = x.reshape(1, 1)
    restored = singleton.reshape(()).realize()
    return {"input": tensor_result(x), "singleton": tensor_result(singleton),
            "output": tensor_result(restored), "shared_storage": restored.uop.base is x.uop.base}


def tensor_metadata(tensor):
    scalar = tensor("x")
    empty = scalar.unsqueeze(0).expand(2, 0, 1)
    view = scalar.expand(2, 1, 3).permute(2, 1, 0)
    typed = view.cast(dtypes.int16)

    def summary(x):
        return [x.ndim, x.numel(), x.nbytes()]

    expected_error(lambda: scalar.size(0), IndexError)
    expected_error(lambda: view.size(-4), IndexError)
    expected_error(lambda: typed.size(3), IndexError)
    return {
        "scalar": summary(scalar),
        "empty": summary(empty),
        "shape": list(view.size()),
        "view": summary(view) + [view.size(0), view.size(-1)],
        "typed": summary(typed) + [typed.size(0), typed.size(-1)],
        "bad_scalar_axis": "error",
        "bad_negative_axis": "error",
        "bad_positive_axis": "error",
    }


def tensor_creation(_):
    outputs = {
        "ascending": Tensor.linspace(5, 10, 30),
        "descending": Tensor.linspace(5.5, -5.5, 10),
        "integer": Tensor.linspace(5, -5, 20, dtype=dtypes.int32),
        "half": Tensor.linspace(-2, 2, 5, dtype=dtypes.float16),
        "empty": Tensor.linspace(1, 9, 0),
        "singleton": Tensor.linspace(1.0000000001, 9, 1, dtype=dtypes.float64),
        "square_eye": Tensor.eye(3),
        "wide_eye": Tensor.eye(2, 5, dtype=dtypes.bool),
        "tall_eye": Tensor.eye(3, 2, dtype=dtypes.int16),
        "empty_eye": Tensor.eye(3, 0, dtype=dtypes.int32),
    }
    expected_error(lambda: Tensor.linspace(0, 1, -1), ValueError)
    expected_error(lambda: Tensor.linspace(0, 1, 0, dtype=dtypes.bool), ValueError)
    expected_error(lambda: Tensor.eye(0, -1), ValueError)
    return {name: typed_tensor_result(x) for name, x in outputs.items()} | {
        "bad_steps": "error", "bad_dtype": "error", "bad_eye": "error",
    }


def _tree_digest(data):
    chunk_size = 1 << 20

    def hash_chunk(chunk):
        padded = chunk.ljust(chunk_size, b"\x00")
        digests = b"".join(hashlib.shake_128(padded[i:i + 4096]).digest(16)
                           for i in range(0, chunk_size, 4096))
        return hashlib.shake_128(digests).digest(16)

    while len(data) > chunk_size:
        data = b"".join(hash_chunk(data[i:i + chunk_size])
                        for i in range(0, len(data), chunk_size))
    return hash_chunk(data)


def tensor_hashing(_):
    def record(values, *shape):
        return {"shape": list(shape), "dtype": "uint8", "device": "CPU", "values": list(values)}

    abc = Tensor(b"abc")
    outputs = {
        "abc": typed_tensor_result(abc.keccak()),
        "custom": typed_tensor_result(abc.keccak((136, 1))),
        "empty": record(hashlib.sha3_256(b"").digest() * 2, 2, 32),
        "empty_batch": record([], 0, 32),
        "tree_empty": record(_tree_digest(b""), 16),
        "tree_words": record(_tree_digest(struct.pack("<ii", -1, 0x11223344)), 16),
        "tree_two_chunks": record(_tree_digest(bytes(range(256)) * 4096 + bytes(range(17))), 16),
    }
    assert outputs["abc"]["values"] == list(hashlib.sha3_256(b"abc").digest())
    for mode, rate in (("sha3_224", 144), ("sha3_256", 136), ("shake_128", 168)):
        for width in (rate - 1, rate, rate + 1):
            rows = [bytes((i * 13 + row) % 256 for i in range(row * width, (row + 1) * width))[::-1]
                    for row in range(2)]
            digests = [getattr(hashlib, mode)(row).digest(16) if mode == "shake_128"
                       else getattr(hashlib, mode)(row).digest() for row in rows]
            outputs[f"{mode}_{width}"] = record(b"".join(digests), 2, len(digests[0]))
    expected_error(lambda: abc.keccak("unknown"), KeyError)
    expected_error(lambda: abc.keccak((0, 6)), ZeroDivisionError)
    expected_error(lambda: Tensor([1], dtype=dtypes.int32).keccak(), ValueError)
    expected_error(lambda: Tensor(1, dtype=dtypes.uint8).keccak(), IndexError)
    return outputs | {"bad_arguments": "error"}


def transposed_offset_view(tensor):
    x = tensor("x").realize()
    view = x[:, 1:].T.realize()
    results = {"input": tensor_result(x), "view": tensor_result(view),
               "shared_storage": view.uop.base is x.uop.base}
    view[1, 0].assign(13.).realize()
    results["base_after_view_write"] = tensor_result(x)
    x[1, 1].assign(-7.).realize()
    results["view_after_base_write"] = tensor_result(view)
    return results


def chain_views(x):
    cut = x[:, 1:3]
    permuted = cut.permute(-1, -2)
    expanded = permuted.expand(2, -1, -1)
    return cut, permuted, expanded, expanded.reshape(4, -1)


def movement_chain(tensor):
    x = tensor("x").realize()
    cut, permuted, expanded, shaped = chain_views(x)
    shaped.realize()
    dense = shaped.contiguous().realize()
    reordered = x.permute(1, 0).permute(1, 0).contiguous().realize()
    results = {name: tensor_result(view) for name, view in (
        ("slice", cut), ("permuted", permuted), ("expanded", expanded),
        ("reshaped", shaped), ("contiguous", dense),
    )}
    # Tinygrad realization can replace a differentiable expression's UOp
    # with storage. Differentiate a fresh expression before that rewrite.
    tracked = tensor("x").realize()
    output = chain_views(tracked)[-1].contiguous()
    results["gradient"] = tensor_result((output * tensor("weights")).sum().gradient(tracked)[0])

    shaped[2, 1].assign(19.).realize()
    results["base_after_view_write"] = tensor_result(x)
    results["view_after_view_write"] = tensor_result(shaped)
    results["dense_after_view_write"] = tensor_result(dense)
    x[2, 2].assign(-5.).realize()
    results["view_after_base_write"] = tensor_result(shaped)
    results["reordered_after_base_write"] = tensor_result(reordered)
    dense[0, 0].assign(23.).realize()
    results["base_after_dense_write"] = tensor_result(x)
    results["view_after_dense_write"] = tensor_result(shaped)
    results["dense_after_dense_write"] = tensor_result(dense)
    return results


def padding_views(x):
    reversed_step = x[:, ::-2]
    padded = reversed_step.pad(((1, 0), (2, 0)))
    shifted = reversed_step.pad(((-1, 2), (1, 1)), value=-3.)
    return reversed_step, padded, shifted


def movement_padding(tensor):
    x = tensor("x").realize()
    reversed_step, padded, shifted = padding_views(x)
    padded.realize()
    shifted.realize()
    tracked = tensor("x").realize()
    _, zero, constant = padding_views(tracked)
    loss = ((zero.contiguous() + constant) * tensor("weights")).sum()
    results = {"stepped": tensor_result(reversed_step), "zero": tensor_result(padded),
               "constant": tensor_result(shifted), "gradient": tensor_result(loss.gradient(tracked)[0])}
    x[1, 3].assign(21.).realize()
    results["zero_after_base_write"] = tensor_result(padded)
    results["constant_after_base_write"] = tensor_result(shifted)
    return results


def stored_parameter(tensor):
    weight = tensor("weight").realize()
    layer = {"weight": weight}
    optimizer = nn.optim.AdamW([weight], lr=0.02)
    before = tensor_result(layer["weight"])
    with Context(TRAINING=1):
        (weight * tensor("gradient")).sum().backward()
        optimizer.step()
    return {"before": before, "stored": tensor_result(layer["weight"]),
            "registered": tensor_result(optimizer.params[0]),
            "same_handle": layer["weight"] is optimizer.params[0]}


def gradient_seeds(tensor):
    x = tensor("x").realize()
    unused = tensor("unused")
    square = x.square()
    expected_error(lambda: square.gradient(x), AssertionError)
    dx, missing, duplicate = square.gradient(x, unused, x, gradient=tensor("seed"))
    # An unused target produces a deviceless constant in tinygrad.
    missing = missing.clone(device=unused.device)
    custom, = square.sum().gradient(x, gradient=tensor("scalar_seed"))
    return {key: tensor_result(value) for key, value in {
        "seeded": dx, "unused": missing, "duplicate": duplicate, "scalar_seeded": custom,
    }.items()} | {"seed_error": "scalar_seed_required", "functional_is_pure": x.grad is None}


def gradient_repeated(tensor):
    x = tensor("x").realize()
    shared = x.square()
    loss = (shared.square() + shared).sum()
    loss.backward()
    first = x.grad
    first_shared = shared.grad
    result = {"first_leaf": tensor_result(first), "first_shared": tensor_result(first_shared)}
    loss.backward()
    result.update({"second_leaf": tensor_result(first), "second_shared": tensor_result(first_shared),
                   "second_output": tensor_result(loss.grad), "same_leaf_grad": first is x.grad,
                   "same_shared_grad": first_shared is shared.grad})
    x.grad = None
    loss.backward()
    return result | {"reset_leaf": tensor_result(x.grad), "old_grad": tensor_result(first),
                     "third_shared": tensor_result(first_shared), "reset_identity": x.grad is not first}


def gradient_higher(tensor):
    scalar = tensor("scalar").realize()
    cubic, = (scalar ** 3).sum().gradient(scalar)
    cubic_second, = cubic.sum().gradient(scalar)
    x, seed = (tensor(name).realize() for name in ("matrix", "seed"))
    first, = (x @ x).square().gradient(x, gradient=seed)
    second, seed_grad = first.sum().gradient(x, seed)
    values = tensor("product").realize()
    dproduct, = values.prod(1).gradient(values, gradient=tensor("product_seed"))
    ddproduct, = dproduct.sum().gradient(values)

    signal = tensor("signal").realize()
    # Reversal, padding, scan, and repeated reads contribute to both derivatives.
    view = signal[::-1].pad((1, 0)).cumsum()
    indexed = view[tensor("indices").int()]
    dsignal, = indexed.square().sum().gradient(signal)
    ddsignal, = dsignal.sum().gradient(signal)
    return {key: tensor_result(value) for key, value in {
        "cubic": cubic, "cubic_second": cubic_second,
        "first": first, "second": second, "seed_grad": seed_grad, "dproduct": dproduct,
        "ddproduct": ddproduct, "dsignal": dsignal, "ddsignal": ddsignal,
    }.items()}


def detach_assign(tensor):
    x = tensor("x").realize()
    detached = x.detach()
    cloned = x.clone()
    dx, dclone = (x * detached + cloned).sum().gradient(x, cloned)
    dclone = dclone.clone(device=cloned.device)
    Tensor.realize(dx, dclone, cloned)
    result = {"dx": tensor_result(dx), "dclone": tensor_result(dclone),
              "distinct_handle": detached is not x, "shared_storage": detached.uop.base is x.uop.base}
    detached[:, 1:].assign(tensor("update")).realize()
    result.update({"view_write": tensor_result(x), "clone_after_write": tensor_result(cloned),
                   "self_assign": x.assign(x) is x})
    x.assign(tensor("row")).realize()
    return result | {"broadcast_write": tensor_result(x), "detached_after_write": tensor_result(detached)}


def tied_parameter(tensor):
    x, weight, target = (tensor(name).realize() for name in ("x", "weight", "target"))
    optimizer = nn.optim.AdamW([weight], lr=0.02)
    result = {"same_handle": weight is optimizer.params[0]}
    with Context(TRAINING=1):
        for step in range(3):
            optimizer.zero_grad()
            x.grad = None
            output = x @ weight + weight @ x
            loss = (output - target).square().sum()
            loss.backward()
            # Freeze the eager forward and its gradients before mutating the parameter.
            Tensor.realize(output, loss, x.grad, weight.grad)
            old_grad = weight.grad
            expected_dx, expected_dw = tensor_result(x.grad), tensor_result(weight.grad)
            optimizer.step()
            result[f"retained_grad_{step}"] = weight.grad is old_grad
            result[f"retained_weight_{step}"] = weight is optimizer.params[0]
            result[f"replay_dx_{step}"] = expected_dx
            result[f"replay_dw_{step}"] = expected_dw
            for name, value in {"output": output, "loss": loss, "dx": x.grad,
                                "dw": weight.grad, "weight": weight}.items():
                result[f"{name}_{step}"] = tensor_result(value)
    return result


def elementwise_backward(tensor):
    x, y, weights = (tensor(name) for name in ("x", "y", "weights"))
    view = x[:, ::-1].permute(1, 0)
    numerator = (view.sin() + view.cos() + view.exp() + view.exp2() + view.log() + view.log2()
                 + view.sqrt() + view.tan() + view.rsqrt() + (-view).square())
    output = numerator / y
    loss = (output * weights).sum()
    dx, dy = loss.gradient(x, y)
    return {name: tensor_result(value) for name, value in
            (("output", output), ("loss", loss), ("dx", dx), ("dy", dy))}


def train_sgd(tensor):
    x, target, weight, bias = (tensor(name) for name in ("x", "target", "weight", "bias"))
    results = {}
    for epoch in range(101):
        loss = ((x @ weight + bias).relu() - target).square().mean()
        if epoch % 25 == 0:
            results[f"loss_{epoch}"] = tensor_result(loss)
        dw, db = loss.gradient(weight, bias)
        weight = (weight - 0.1 * dw).detach().realize()
        bias = (bias - 0.1 * db).detach().realize()
    return results | {"weight": tensor_result(weight), "bias": tensor_result(bias)}


def train_muon_adamw(tensor):
    x, target, weight, bias = (tensor(name) for name in ("x", "target", "weight", "bias"))
    weights = nn.optim.Muon([weight], lr=0.04, weight_decay=0.01)
    biases = nn.optim.AdamW([bias], lr=0.02)
    results = {}
    with Context(TRAINING=1):
        for epoch in range(51):
            loss = ((x @ weight + bias).relu() - target).square().mean()
            if epoch % 10 == 0:
                results[f"loss_{epoch}"] = tensor_result(loss)
            weight.grad, bias.grad = loss.gradient(weight, bias)
            # Both derivatives must refer to the same forward-pass weights.
            Tensor.realize(weight.grad, bias.grad)
            weights.step()
            biases.step()
    return results | {"weight": tensor_result(weight), "bias": tensor_result(bias)}


def optimizer_groups(tensor):
    names = ("classic", "popular", "lars", "lamb", "adam", "adamw")
    params = [tensor("initial").contiguous().realize() for _ in names]
    other = tensor("auxiliary").contiguous().realize()
    buffer = tensor("initial").contiguous().realize().is_param_(False)
    opt = nn.optim
    adaptive = dict(lr=0.125, b1=0.5, b2=0.75)
    group = opt.OptimizerGroup(
        opt.SGD([params[0], other], lr=0.125, momentum=0.5, weight_decay=0.2,
                nesterov=True, classic=True),
        opt.SGD([params[1]], lr=0.125, momentum=0.5, weight_decay=0.2, nesterov=True),
        opt.LARS([params[2]], lr=0.125, momentum=0.5, weight_decay=0.2, tcoef=0.4),
        opt.LAMB([params[3]], weight_decay=0.2, **adaptive),
        opt.Adam([params[4]], **adaptive),
        opt.AdamW([params[5], other, buffer, params[5], buffer], weight_decay=0.2, **adaptive),
    )
    order = [params[0], other, *params[1:], other]
    result = {
        "membership": len(group.params) == len(order) and all(
            a is b for a, b in zip(group.params, order, strict=True)),
        "buffer_membership": len(group.buffers) == 1 and group.buffers[0] is buffer,
    }
    first_moment = group[5].m[0]
    with Context(TRAINING=1):
        params[0].sum().backward()
        expected_error(group.step, AssertionError)
        result["missing_gradient"] = "missing_gradient"
        result["after_missing_parameter"] = typed_tensor_result(params[0])
        result["after_missing_velocity"] = typed_tensor_result(group[0].b[0])
        for step in range(3):
            group.zero_grad()
            assert all(param.grad is None for param in order)
            if step == 2:
                for index in (0, 1):
                    group[index].lr.assign(Tensor([0.25], device="CPU"))
            seed = tensor(f"grad{step}")
            for param in params:
                (param * seed).sum().backward()
            (other * (0 if step == 1 else -0.5)).sum().backward()
            if step == 0:
                with Context(TRAINING=0):
                    expected_error(group.step, RuntimeError)
                result["eval_step"] = "training_required"
            group.step()
            for i, (name, param) in enumerate(zip(names, params, strict=True)):
                result[f"{name}_{step}"] = typed_tensor_result(param)
                if i < 3:
                    result[f"velocity_{name}_{step}"] = typed_tensor_result(group[i].b[0])
                else:
                    result[f"first_{name}_{step}"] = typed_tensor_result(group[i].m[0])
                    result[f"second_{name}_{step}"] = typed_tensor_result(group[i].v[0])
            state = dict(auxiliary=other, auxiliary_velocity=group[0].b[1],
                         auxiliary_first=group[5].m[1], auxiliary_second=group[5].v[1],
                         retained_gradient=params[0].grad,
                         beta1=group[5].b1_t, beta2=group[5].b2_t)
            result.update({f"{key}_{step}": typed_tensor_result(value) for key, value in state.items()})
    result["stable_state_handle"] = first_moment is group[5].m[0]
    result["buffer"] = typed_tensor_result(buffer)
    return result


def optimizer_fused(tensor):
    a, b, c, d = (tensor(name).contiguous().realize() for name in ("a", "b", "a", "b"))
    lars = nn.optim.LARS([a, b], lr=0.125, momentum=0.5, classic=False,
                        weight_decay=0.25, tcoef=0.5, fused=True)
    lamb = nn.optim.LAMB([c, d], lr=0.125, b1=0.5, b2=0.75, weight_decay=0.25, fused=True)
    group = nn.optim.OptimizerGroup(lars, lamb)
    result = {}
    with Context(TRAINING=1):
        for step in range(3):
            group.zero_grad()
            seed = tensor(f"grad{step}")
            ((a * seed.sum()).sum() + (b * seed).sum()).backward()
            ((c * seed.sum()).sum() + (d * seed).sum()).backward()
            group.step()
            state = dict(lars_a=a, lars_b=b, lamb_a=c, lamb_b=d,
                         velocity=lars.b[0], first=lamb.m[0], second=lamb.v[0])
            result.update({f"{key}_{step}": typed_tensor_result(value) for key, value in state.items()})
    result["one_buffer_per_state"] = len(lars.b) == len(lamb.m) == len(lamb.v) == 1
    result["original_params"] = lars.params[0] is a and lars.params[1] is b
    return result


def optimizer_muon(tensor):
    vector, kernel, empty, scalar, unprojected, zero_steps_weight = (
        tensor(name).contiguous().realize() for name in ("vector", "kernel", "empty", "scalar", "unprojected", "kernel"))
    opt = nn.optim.Muon
    weights = opt([vector, kernel, empty], lr=0.125, weight_decay=0.2, momentum=0.5,
                  ns_steps=2, nesterov=False, ns_coefficients=(1.75, -1.25, 0.75, -0.25))
    no_orthogonalization = opt([unprojected], lr=0.125, weight_decay=0.2, momentum=0, ns_coefficients=())
    zero_steps = opt([zero_steps_weight], lr=0.125, weight_decay=0, momentum=0, ns_steps=0)
    result = {}
    with Context(TRAINING=1):
        invalid = opt([scalar])
        scalar.sum().backward()
        expected_error(invalid.step, IndexError)
        result["scalar_with_polynomial"] = "invalid_shape"
        expected_error(lambda: opt([vector], fused=True), AssertionError)
        result["fused_muon"] = "fused_unsupported"
        for step in range(3):
            for optimizer in (weights, no_orthogonalization, zero_steps):
                optimizer.zero_grad()
            seed = tensor(f"grad{step}")
            (vector * seed.reshape(6)).sum().backward()
            (kernel * seed).sum().backward()
            empty.sum().backward()
            (unprojected * -0.25).sum().backward()
            (zero_steps_weight * seed).sum().backward()
            for optimizer in (weights, no_orthogonalization, zero_steps):
                optimizer.step()
            state = dict(vector=vector, kernel=kernel, empty=empty, unprojected=unprojected, zero_steps=zero_steps_weight,
                         vector_velocity=weights.b[0], kernel_velocity=weights.b[1], empty_velocity=weights.b[2])
            result.update({f"{key}_{step}": typed_tensor_result(value) for key, value in state.items()})
    result["momentum_disabled"] = not no_orthogonalization.b
    return result


def indexed_reads(tensor):
    x = tensor("x")
    view = x[:, :, ::-1].permute(1, 0, 2)
    rows, cols = tensor("rows").cast(dtypes.int32), tensor("cols").cast(dtypes.int32)
    output = view[rows, :, cols]
    dx, dview = output.gradient(x, view, gradient=tensor("seed"))
    observed = {"separated": output, "dx": dx, "dview": dview,
                "adjacent": view[:, rows, cols],
                "separated_after_prefix": view.unsqueeze(0)[:, rows, :, cols],
                "empty": view[rows[:0]]}
    return {name: tensor_result(value) for name, value in observed.items()}


def gather_mask(tensor):
    x = tensor("x")
    view = x[:, ::-1]
    index = tensor("index").cast(dtypes.int64)
    mask = tensor("mask").cast(dtypes.bool)
    gather = view.gather(-1, index)
    dgather, = gather.gradient(x, gradient=tensor("seed"))
    masked = view.masked_select(mask, size=6, fill_value=-9)
    dmask, = masked.gradient(x, gradient=tensor("seed").flatten()[:6])
    expected_error(lambda: view.gather(-1, tensor("index")), RuntimeError)
    expected_error(lambda: view.masked_select(index), RuntimeError)
    observed = {"gather": gather, "dgather": dgather, "masked_fixed": masked,
                "dmask": dmask, "masked": view.masked_select(mask),
                "masked_truncated": view.masked_select(mask, size=2),
                "masked_zero_length": view.masked_select(mask, size=0),
                "masked_none_true": view.masked_select(mask.logical_not() & mask)}
    return {name: tensor_result(value) for name, value in observed.items()} | {
        "invalid_index_dtype": "non_integer_index", "invalid_mask_dtype": "non_bool_mask"}


def indexed_writes(tensor):
    x = tensor("x").realize()
    index = tensor("index").cast(dtypes.int32)
    snapshot = x[index].realize()
    x[:, 1:] = x[:, :-1]
    after_overlap = tensor_result(x)
    alias = x.T
    alias[:, index] = tensor("values")
    after_duplicates = tensor_result(x)
    alias_after = tensor_result(alias)
    expected_error(lambda: x.__setitem__(slice(None), tensor("values").reshape(4, 1)), ValueError)
    return {"after_overlap": after_overlap, "after_duplicates": after_duplicates,
            "view_after_duplicates": alias_after, "read_snapshot": tensor_result(snapshot),
            "invalid_write": "incompatible_shape", "after_invalid": tensor_result(x)}


def scatter_updates(tensor):
    base, source = tensor("base"), tensor("source")
    index, seed = tensor("index").cast(dtypes.int32), tensor("seed")
    overwrite = base.scatter(-1, index, source)
    dbase_overwrite, dsource_overwrite = overwrite.gradient(base, source, gradient=seed)
    summed = base.scatter_reduce(-1, index, source, "sum", include_self=False)
    dbase_sum, dsource_sum = summed.gradient(base, source, gradient=seed)
    typed_sum = base.cast(dtypes.int8).scatter_reduce(
        -1, index, (source.cast(dtypes.int8) * 10).realize(), "sum")
    observed = {"overwrite": overwrite, "dbase_overwrite": dbase_overwrite,
                "dsource_overwrite": dsource_overwrite, "sum": summed,
                "dbase_sum": dbase_sum, "dsource_sum": dsource_sum,
                "sum_with_base": base.scatter_reduce(-1, index, source, "sum")}
    return {name: tensor_result(value) for name, value in observed.items()} | {
        "typed_sum": typed_tensor_result(typed_sum)}


def concat_split(tensor):
    left, right = tensor("left"), tensor("right")
    output = left[:, ::-1].cat(right, dim=-1)
    parts = output.split([2, 0, 3], dim=-1)
    joined = parts[2].cat(parts[0], dim=-1)
    dleft, dright = joined.gradient(left, right, gradient=tensor("seed"))
    alias = tensor("left").cast(dtypes.int32).realize()
    typed = alias.cat(tensor("right").cast(dtypes.int16), dim=-1).realize()
    slices = typed.split(2, dim=-1)
    result = {"cat": tensor_result(output), "empty": tensor_result(parts[1]),
              "rejoined": tensor_result(joined), "dleft": tensor_result(dleft),
              "dright": tensor_result(dright), "typed_cat": typed_tensor_result(typed),
              "remainder": typed_tensor_result(slices[2])}
    slices[0][0, 0] = 31
    return result | {"after_view_write": typed_tensor_result(typed),
                     "cat_source_after": typed_tensor_result(alias)}


def matmul_vectors(tensor):
    a, b = tensor("a"), tensor("b")
    dot = a.dot(b)
    da, db = dot.gradient(a, b)
    matrix, vector = tensor("batch"), tensor("b")
    rows = matrix @ vector
    drows_matrix, drows_vector = rows.gradient(matrix, vector, gradient=tensor("seed"))
    matrix, vector = tensor("batch"), tensor("a")
    columns = vector @ matrix
    dcolumns_matrix, dcolumns_vector = columns.gradient(matrix, vector, gradient=tensor("seed"))
    expected_error(lambda: dot @ a, RuntimeError)
    return {key: tensor_result(value) for key, value in {
        "dot": dot, "da": da, "db": db, "rows": rows, "drows_matrix": drows_matrix,
        "drows_vector": drows_vector, "columns": columns, "dcolumns_matrix": dcolumns_matrix,
        "dcolumns_vector": dcolumns_vector,
    }.items()} | {"scalar_error": "invalid_rank"}


def matmul_broadcast(tensor):
    a, b = tensor("a"), tensor("b")
    left = a[:, :, ::-1].permute(0, 1, 3, 2)
    output = left @ b
    da, db = output.gradient(a, b, gradient=tensor("seed"))
    expected_error(lambda: left @ b.reshape(3, 1, 5, 3), IndexError)
    expected_error(lambda: b @ b, RuntimeError)
    return {"output": tensor_result(output), "da": tensor_result(da), "db": tensor_result(db),
            "batch_error": "incompatible_batch", "inner_error": "incompatible_inner"}


def matmul_empty(tensor):
    a, b = tensor("a"), tensor("b")
    zero_inner = a @ b
    da, db = zero_inner.sum().gradient(a, b)
    empty, singleton = tensor("no_batches"), tensor("singleton")
    empty_batches = empty @ singleton
    dempty, dsingleton = empty_batches.sum().gradient(empty, singleton)
    matrix = tensor("matrix")
    empty_columns = matrix @ tensor("zero_cols")
    dmatrix, = empty_columns.sum().gradient(matrix)
    return {key: tensor_result(value) for key, value in {
        "zero_inner": zero_inner, "da": da, "db": db, "empty_batches": empty_batches,
        "dempty": dempty, "dsingleton": dsingleton, "empty_columns": empty_columns, "dmatrix": dmatrix,
    }.items()}


def einsum(tensor):
    a, b = tensor("a"), tensor("b")
    output = Tensor.einsum("...ik,kj,...lj->...il", a, b, a)
    da, db = output.gradient(a, b, gradient=tensor("seed"))
    square, scale = tensor("square"), tensor("scale")
    trace = Tensor.einsum(" ...ii , -> ", square, scale)
    dsquare, dscale = trace.gradient(square, scale)
    expected_error(lambda: Tensor.einsum("...ij,ij", a, b), RuntimeError)
    return {key: tensor_result(value) for key, value in {
        "output": output, "da": da, "db": db, "trace": trace, "dsquare": dsquare,
        "dscale": dscale, "implicit": Tensor.einsum("...ji", square),
        "diagonal": Tensor.einsum("...ii->i...", square),
    }.items()} | {"label_error": "incompatible_label"}


def qr(tensor):
    a = tensor("a")[:, ::-1]
    q, r = a.qr()
    return {"input": tensor_result(a), "q": tensor_result(q), "r": tensor_result(r)}


def svd(tensor):
    a = tensor("a").permute(0, 2, 1)
    output = {"input": tensor_result(a)}
    for prefix, full in (("", True), ("thin_", False)):
        for name, factor in zip(("u", "s", "vt"), a.svd(full_matrices=full), strict=True):
            output[prefix + name] = tensor_result(factor)
    return output


def random_streams(_, *, float64=True):
    Tensor.manual_seed(1337)
    output = {
        "first": typed_tensor_result(Tensor.rand(20)),
        "second": typed_tensor_result(Tensor.rand(20)),
    }
    Tensor.manual_seed(1337)
    output["reseeded"] = typed_tensor_result(Tensor.rand(20))
    output["empty"] = typed_tensor_result(Tensor.rand(2, 0, 3))
    output["scalar"] = typed_tensor_result(Tensor.rand())
    for name in (("float16", "bfloat16", "float64") if float64 else ("float16", "bfloat16")):
        output[name] = typed_tensor_result(Tensor.rand(3, dtype=name))
    base = Tensor.ones(3, 2).permute(1, 0)
    output["like"] = typed_tensor_result(base.rand_like())
    Tensor.manual_seed(-1)
    output["negative_seed"] = typed_tensor_result(Tensor.rand(5))
    Tensor.manual_seed(-1)
    for name, device in (("first_device", "CPU:1"), ("second_device", "CPU")):
        output[name] = typed_tensor_result(Tensor.rand(3, device=device).realize().to("CPU"))
    output["primary_next"] = typed_tensor_result(Tensor.rand(3, device="CPU"))
    output["other_next"] = typed_tensor_result(Tensor.rand(3, device="CPU:1").realize().to("CPU"))

    Tensor.manual_seed(1337)
    Tensor.rand(0).realize()
    counter = Tensor._device_rng_counters["CPU"]
    counter.assign(Tensor([0xFFFFFFFE, 7], dtype=dtypes.uint32, device="CPU")).realize()
    output["before_carry"] = typed_tensor_result(Tensor.rand(3))
    output["after_carry"] = typed_tensor_result(Tensor.rand(2))
    return output


def random_initializers(_):
    Tensor.manual_seed(42)
    output = {
        "uniform": Tensor.uniform(2, 3, low=-2.5, high=7),
        "scaled": Tensor.scaled_uniform(2, 3),
        "glorot": Tensor.glorot_uniform(2, 3, 2),
        "kaiming_uniform": Tensor.kaiming_uniform(3, 2, 2, a=0.25),
        "kaiming_normal": Tensor.kaiming_normal(3, 2, 2, a=0.25),
        "normal": Tensor.normal(3, 4, mean=2.5, std=1.25),
        "half_normal": Tensor.randn(5, dtype=dtypes.float16),
        "normal_like": Tensor.ones(3, 2, dtype=dtypes.float32).permute(1, 0).randn_like(),
        "constant_normal": Tensor.normal(2, mean=3, std=0),
        "int32": Tensor.randint(3, 5, low=-3, high=4),
        "singleton": Tensor.randint(3, low=-7, high=-6),
        "permutation": Tensor.randperm(21),
        "empty_permutation": Tensor.randperm(0),
        "after": Tensor.rand(5),
    }
    return {name: typed_tensor_result(result) for name, result in output.items()}


def random_sampling(tensor):
    Tensor.manual_seed(95)
    weights = tensor("weights").permute(1, 0)
    row = weights[0]
    return {
        name: typed_tensor_result(result)
        for name, result in {
            "replacement": weights.multinomial(11, replacement=True),
            "unique": weights.multinomial(3),
            "single": row.multinomial(),
            "all": row.multinomial(4),
            "after": Tensor.rand(7),
        }.items()
    }


def random_dropout(tensor):
    Tensor.manual_seed(1337)
    x = tensor("x")
    seed = tensor("seed")
    with Context(TRAINING=0):
        evaluation = x.dropout(1)
    with Context(TRAINING=1):
        passthrough = x.dropout(0)
        zero = x.dropout(1)
        view = x.permute(1, 0)
        first = view.dropout(0.25)
        second = view.dropout(0.5)
        invalid = expected_error(lambda: x.dropout(float("nan")), ValueError)
        high_rate = Tensor.ones(1000).dropout(0.97)
    df = first.gradient(x, gradient=seed)[0]
    ds = second.gradient(x, gradient=seed)[0]
    return {
        "eval_identity": evaluation is x,
        "zero_prob_identity": passthrough is x,
        "all_dropped": typed_tensor_result(zero),
        "first": tensor_result(first),
        "second": tensor_result(second),
        "high_rate": tensor_result(high_rate),
        "dfirst": tensor_result(df),
        "dsecond": tensor_result(ds),
        "invalid": "dropout probability" if "out of range" in invalid["message"] else invalid,
        "after": tensor_result(Tensor.rand(5)),
    }


def random_distributions(_):
    Tensor.manual_seed(2026)
    with Context(TRAINING=1):
        dropout = Tensor.ones(16384).dropout(0.25)
    return {
        name: typed_tensor_result(result)
        for name, result in {
            "dropout": dropout,
            "uniform": Tensor.rand(16384),
            "normal": Tensor.normal(16384, mean=3, std=2),
            "integers": Tensor.randint(16384, low=-2, high=3),
            "categorical": Tensor([1., 0., 3.]).multinomial(16384, replacement=True),
        }.items()
    }


def spatial_convolution(tensor):
    x, w, bias = (tensor(name).realize() for name in ("x", "weight", "bias"))
    out = x[..., ::-1].conv2d(w, bias, groups=2, stride=(2, 1),
                               dilation=(2, 2), padding=(2, -1, 1, 0))
    dx, dw, db = out.gradient(x, w, bias, gradient=tensor("seed"))
    expected_error(lambda: x.conv2d(w, groups=3), AssertionError)
    return {name: tensor_result(value) for name, value in
            dict(output=out, dx=dx, dw=dw, db=db).items()} | {"bad_groups": "error"}


def spatial_transposed(tensor):
    x, w, bias = (tensor(name) for name in ("x", "weight", "bias"))
    out = x.conv_transpose2d(w, bias, groups=2, stride=(2, 3), dilation=(2, 1),
                             padding=(1, 2, 0, 1), output_padding=(1, 2))
    dx, dw, db = out.gradient(x, w, bias, gradient=tensor("seed"))
    return {name: tensor_result(value) for name, value in
            dict(output=out, dx=dx, dw=dw, db=db).items()}


def spatial_rank(tensor):
    x, w = tensor("x"), tensor("weight")
    out = x.conv2d(w, padding=(0, 1, 0))
    dx, dw = out.gradient(x, w, gradient=tensor("seed"))
    line, filt = tensor("line"), tensor("filter")
    one_d = line.conv2d(filt, stride=2, padding=(1, 0))
    mixed = one_d.sum().gradient(filt)[0].sum().gradient(line)[0]
    return {name: typed_tensor_result(value) for name, value in
            dict(volume=out, dx=dx, dw=dw, line=one_d, mixed=mixed).items()}


def spatial_pooling(tensor):
    x = tensor("x")
    opts = dict(stride=(2, 2), padding=(1, 0, 0, 0), ceil_mode=True)
    maximum, indices = x.max_pool2d((2, 3), return_indices=True, **opts)
    outputs = dict(maximum=maximum, indices=indices)
    outputs["dmaximum"] = maximum.gradient(x, gradient=tensor("seed"))[0]
    for name, include in (("include", True), ("exclude", False)):
        mean = x.avg_pool2d((2, 3), count_include_pad=include, **opts)
        outputs[name] = mean
        outputs["d" + name] = mean.gradient(x, gradient=tensor("seed"))[0]
    outputs["unpool"] = maximum.max_unpool2d(indices, output_size=x.shape)
    outputs["dunpool"] = outputs["unpool"].gradient(maximum, gradient=tensor("x"))[0]
    outputs["unpool_inferred"] = maximum.max_unpool2d(indices)
    outputs["dilated"] = x.max_pool2d((2, 2), stride=(2, 2), dilation=(2, 2),
                                      padding=(0, 3, 0, 1), ceil_mode=True)
    edge = tensor("edge")
    outputs["all_pad"], outputs["all_pad_idx"] = edge.max_pool2d((1,), padding=2, return_indices=True)
    outputs["empty_count"] = edge.avg_pool2d((1,), padding=2, count_include_pad=False)
    outputs["partial"] = edge.avg_pool2d((3,), stride=2, ceil_mode=True)
    results = {name: typed_tensor_result(value) for name, value in outputs.items()}
    expected_error(lambda: edge.max_pool2d((3,)), AssertionError)
    results["oversize"] = "error"
    return results


def spatial_interpolation(tensor):
    x = tensor("x")
    view = x.transpose(-1, -2)
    outputs = {}
    for mode in ("linear", "nearest", "nearest-exact"):
        value = view.interpolate((3, 5), mode=mode)
        outputs[mode] = value
        outputs["d" + mode] = value.gradient(x, gradient=tensor("seed"))[0]
    corners = view.interpolate((3, 5), align_corners=True)
    outputs["corners"] = corners
    outputs["dcorners"] = corners.gradient(x, gradient=tensor("seed"))[0]
    outputs["single"] = view.interpolate((1,))
    outputs["singleton_corner"] = view.interpolate((1,), align_corners=True)
    outputs["empty"] = view.interpolate((0,))
    results = {name: typed_tensor_result(value) for name, value in outputs.items()}
    expected_error(lambda: x.interpolate((2,), mode="cubic"), AssertionError)
    expected_error(lambda: x.interpolate((2,), mode="nearest", align_corners=True), AssertionError)
    return results | {"bad_mode": "error", "bad_align": "error"}


def offline_classifier(tensor):
    Tensor.manual_seed(349)
    conv = nn.Conv2d(1, 2, 2)
    norm = nn.BatchNorm(2, momentum=0.3)
    head = nn.Linear(2, 3)
    parameters = dict(conv_weight=conv.weight, head_weight=head.weight, conv_bias=conv.bias,
                      norm_weight=norm.weight, norm_bias=norm.bias, head_bias=head.bias)
    images = tensor("pixels").cast(dtypes.uint8)
    labels = tensor("labels").cast(dtypes.uint8)
    x = images.float() / 16
    outputs = dict(images=images, labels=labels)

    def classify():
        return head(norm(conv(x)).relu().avg_pool2d((3, 3)).reshape(3, 2))

    with Context(TRAINING=1):
        optim = nn.optim.SGD(list(parameters.values()), lr=0.125)
        for step in range(2):
            optim.zero_grad()
            logits = classify()
            loss = logits.cross_entropy(labels)
            loss.backward()
            outputs[f"logits_{step}"] = logits.realize()
            outputs[f"loss_{step}"] = loss.realize()
            outputs[f"running_mean_{step}"] = norm.running_mean.clone().realize()
            outputs[f"running_var_{step}"] = norm.running_var.clone().realize()
            outputs.update({f"d_{name}_{step}": param.grad.realize() for name, param in parameters.items()})
            optim.step()
    outputs.update({f"final_{name}": param for name, param in parameters.items()})
    with Context(TRAINING=0):
        outputs["eval_logits"] = classify()
        outputs["eval_loss"] = outputs["eval_logits"].cross_entropy(labels)
        outputs["eval_running_mean"] = norm.running_mean
        outputs["eval_running_var"] = norm.running_var
        outputs["batches"] = norm.num_batches_tracked
    return {name: typed_tensor_result(value) for name, value in outputs.items()}


def normalization_layers(tensor):
    x, seed = tensor("x"), tensor("seed")
    layer, group, rms = nn.LayerNorm((2, 3)), nn.GroupNorm(2, 2), nn.RMSNorm(3)
    batch = nn.BatchNorm(2, affine=False, track_running_stats=False)
    outputs = {}
    with Context(TRAINING=0):
        for name, module in dict(layer=layer, group=group, rms=rms, batch=batch).items():
            y = module(x)
            outputs[name] = y
            outputs[f"d_{name}"] = y.gradient(x, gradient=seed)[0]
    expected_error(lambda: nn.LayerNorm((3, 2))(x), AssertionError)
    return {name: typed_tensor_result(value) for name, value in outputs.items()} | {"bad_shape": "error"}


def spatial_layers(tensor):
    Tensor.manual_seed(341)
    x = tensor("x")
    forward = nn.Conv2d(2, 4, (2, 2), dilation=(1, 2), groups=2, padding="same", bias=False)
    transpose = nn.ConvTranspose2d(4, 2, (2, 2), stride=(2, 1), groups=2, output_padding=(1, 0))
    latent = forward(x)
    upsampled = transpose(latent)
    output = nn.LayerNorm2d(2)(upsampled) + nn.InstanceNorm(2, affine=False)(upsampled)
    dx, dw, dt = (output * tensor("seed")).sum().gradient(x, forward.weight, transpose.weight)
    expected_error(lambda: nn.Conv2d(2, 4, (2, 2), stride=2, padding="same"), ValueError)
    return {name: typed_tensor_result(value) for name, value in
            dict(latent=latent, upsampled=upsampled, output=output, dx=dx, d_forward=dw,
                 d_transpose=dt).items()} | {"bad_stride": "error"}


def sequence_layers(tensor):
    Tensor.manual_seed(117)
    embed, cell = nn.Embedding(4, 3), nn.LSTMCell(3, 2)
    # The reference comparison uses its portable gather-by-mask lowering.
    with Context(USE_ATOMICS=0):
        lookup = embed(tensor("indices").cast(dtypes.int32))
        initial_hidden, initial_cell = cell(lookup[:, 0])
        h, c = cell(lookup[:, 1], (initial_hidden, initial_cell))
        loss = (h * tensor("seed")).sum() + c.sum()
        targets = dict(d_embedding=embed.weight, d_weight_ih=cell.weight_ih, d_weight_hh=cell.weight_hh,
                       d_bias_ih=cell.bias_ih, d_bias_hh=cell.bias_hh)
        outputs = dict(embedding=lookup, initial_hidden=initial_hidden, hidden=h, cell=c)
        outputs.update(zip(targets, loss.gradient(*targets.values()), strict=True))
        return {name: typed_tensor_result(value) for name, value in outputs.items()}


def attention_layer(tensor):
    Tensor.manual_seed(913)
    q, k, v = (tensor(name) for name in ("q", "k", "v"))
    causal = q.scaled_dot_product_attention(k, v, is_causal=True, enable_gqa=True)
    with Context(TRAINING=1):
        masked = q.scaled_dot_product_attention(k, v, tensor("mask").cast(dtypes.bool),
                                                enable_gqa=True, dropout_p=0.25)
    additive = q.scaled_dot_product_attention(k, v, tensor("additive"), enable_gqa=True)
    dq, dk, dv = (causal + masked + additive).gradient(q, k, v, gradient=tensor("seed"))
    expected_error(lambda: q.scaled_dot_product_attention(k, v, tensor("additive"),
                                                           is_causal=True, enable_gqa=True), RuntimeError)
    return {name: typed_tensor_result(value) for name, value in
            dict(causal=causal, masked=masked, additive=additive, dq=dq, dk=dk, dv=dv).items()} | {"two_masks": "error"}


def categorical_losses(tensor):
    x, dense = tensor("logits"), tensor("dense")
    labels = tensor("labels").cast(dtypes.int32)
    integer = x.cross_entropy(labels, reduction="none", label_smoothing=0.2)
    soft = x.cross_entropy(dense, reduction="sum", label_smoothing=0.1)
    sparse = x.transpose(1, 2).sparse_categorical_crossentropy(labels, label_smoothing=0.25, ignore_index=2)
    dx, dtarget = (integer.mean() + soft + sparse).gradient(x, dense)
    probabilities = tensor("probabilities")
    binary = probabilities.binary_crossentropy(tensor("binary"))
    dbinary, = binary.gradient(probabilities)
    raw_logits = tensor("binary_logits")
    weighted = raw_logits.binary_crossentropy_logits(tensor("binary"), pos_weight=tensor("positive_weight"))
    dweighted, = weighted.gradient(raw_logits)
    weights = tensor("class_weight")
    nll = x.log_softmax(1).nll_loss(labels, weight=weights, ignore_index=2)
    dnll, dweights = nll.gradient(x, weights)
    expected_error(lambda: x.cross_entropy(labels, label_smoothing=1.5), AssertionError)
    return {name: typed_tensor_result(value) for name, value in
            dict(integer=integer, dense=soft, sparse=sparse, dx=dx, dtarget=dtarget,
                 binary=binary, d_binary=dbinary, weighted_binary=weighted, d_weighted_binary=dweighted,
                 nll=nll, d_nll=dnll, d_class_weight=dweights).items()} | {"bad_smoothing": "error"}


def offline_records(_):
    # Exercise the packaged dataset slicing without fetching the archive.
    records = Tensor([byte for record in range(2) for byte in
                      [8 - record, *((i + 11 * record + (i // 1024) * 3) % 256 for i in range(3072))]],
                     dtype=dtypes.uint8)
    names = ["test_batch.bin", *(f"data_batch_{i}.bin" for i in range(1, 6))]
    archive = {f"cifar-10-batches-bin/{name}": records for name in names}
    with patch.object(Tensor, "from_url"), patch.object(nn.datasets, "tar_extract", return_value=archive):
        _, _, images, labels = nn.datasets.cifar()
    return dict(cifar_images=typed_tensor_result(images), cifar_labels=typed_tensor_result(labels),
                truncated_cifar="error", truncated_idx="error")


def deferred_realization(tensor):
    x, weight, bias = (tensor(name).realize() for name in ("x", "weight", "bias"))
    shared = (x[:, ::-1] @ weight + bias).relu()
    left = (shared + shared).sum(axis=-1)
    right = (shared * shared).sum(axis=0, keepdim=True)
    left.realize()
    right.realize()
    return {name: tensor_result(value) for name, value in
            dict(left=left, right=right, shared=shared.realize(), repeated=shared.realize()).items()}


def deferred_assignment(tensor):
    x, y, one, two = (tensor(name).realize() for name in ("x", "y", "one", "two"))
    before = x + one
    x.assign(x * two)
    intermediate = x + one
    x.assign(x + two)
    # Schedule the newest version first with both older reads still live.
    Tensor.realize(x, intermediate, before)
    after = tensor_result(x)
    a_new = (x + y).contiguous()
    b_new = (x * y).contiguous()
    x.assign(a_new)
    y.assign(b_new)
    Tensor.realize(y, x)
    return {name: tensor_result(value) for name, value in
            dict(before=before, intermediate=intermediate, cross_x=x, cross_y=y,
                 repeat_x=x.realize()).items()} | {"after": after}


def deferred_views(tensor):
    x, update = (tensor(name).realize() for name in ("x", "update"))
    target, source = x[:, 1:3].T, x[:, 2:4].T
    old_view = target.contiguous().realize()
    target.assign(source)
    overlap = tensor_result(x.realize())
    column = x[:, :1]
    column.assign(update.reshape(2, 1))
    x.realize()
    empty = (x - x)[:0]
    return {name: typed_tensor_result(value) for name, value in
            dict(old_view=old_view, base=x, view=target, expanded=column.expand(2, 3),
                 empty=empty, scalar=empty.sum()).items()} | {"overlap": overlap}


def deferred_fusion(tensor):
    x, y = tensor("x"), tensor("y")
    shared = x * y
    return {name: tensor_result(value) for name, value in
            dict(output=(y - shared).relu(), left=(x - shared).relu(), right=(shared - y).relu()).items()}


def deferred_training(tensor):
    x, w, b, target = (tensor(name).realize() for name in ("input", "weight", "bias", "target"))
    optimizer = nn.optim.SGD([w, b], lr=0.0625)
    logits = (x @ w + b).relu()
    residual = logits - target
    loss = (residual * residual).sum()
    loss.backward()
    results = {name: tensor_result(value) for name, value in
               dict(logits=logits, loss=loss, dw=w.grad, db=b.grad).items()}
    with Context(TRAINING=1):
        optimizer.step()
    return results | dict(weight=tensor_result(w), bias=tensor_result(b))


def deferred_adjoint(tensor):
    x, matrices, seed = (tensor(name) for name in ("vector", "matrices", "seed"))
    unused = tensor("vector")
    output = (x[::-1] @ matrices).reciprocal()
    dx, dm, zero = output.gradient(x, matrices, unused, gradient=seed)
    return {name: typed_tensor_result(value) for name, value in
            dict(output=output, dx=dx, dm=dm, unused=zero).items()}


def jit_replay(tensor):
    jit = TinyJit(lambda x, scale: (x * scale - x).relu())
    results = {}
    for label, source in (("first", "first"), ("fresh", "second"), ("view", "second")):
        x = tensor(source)
        if label == "view":
            x = x[::-1].contiguous()
        results[label] = tensor_result(jit(x.realize(), tensor("scale").realize()))
    jit.reset()
    results["reset"] = tensor_result(jit(tensor("first").realize(), tensor("scale").realize()))
    return results


def jit_symbolic(tensor):
    left, right = tensor("left").realize(), tensor("right").realize()
    inner = Variable("inner", 1, 4)
    multiply = TinyJit(lambda a, b: a @ b)
    results = {}
    for label, extent in (("size_2", 2), ("size_4", 4), ("size_3", 3), ("size_2_again", 2)):
        bound = inner.bind(extent)
        results[label] = tensor_result(multiply(left[:, :bound], right[:bound]))
    return results


def jit_training(tensor):
    @TinyJit
    def step(x, target, weight):
        loss = ((x @ weight - target) ** 2).sum()
        gradient, = loss.gradient(weight)
        loss.realize(gradient)
        weight.assign(weight - gradient * 0.125).realize()
        return loss, gradient, weight

    weight, target = tensor("weight").realize(), tensor("target").realize()
    results = {"initial": tensor_result(weight)}
    for label in ("first", "second", "third"):
        loss, gradient, updated = step(tensor(label).realize(), target, weight)
        for field, value in (("loss", loss), ("grad", gradient), ("weight", updated)):
            results[f"{label}_{field}"] = tensor_result(value)
    fresh_weight = tensor("weight").realize()
    step(tensor("first").realize(), target, fresh_weight)
    results["fresh_weight"] = tensor_result(fresh_weight)
    return results


def _custom_gemm(out, left, right):
    rows, columns = out.shape
    i, j = UOp.range(rows, 0), UOp.range(columns, 1)
    k = UOp.range(left.shape[1], 2, axis_type=AxisType.REDUCE)
    acc = out[i, j].set(0.0)
    acc = acc[i, j].set(acc.after(k)[i, j] + left[i, k] * right[k, j], end=k)
    return acc.end(i, j).sink(arg=KernelInfo(name="custom_gemm", opts_to_apply=()))


def _custom_gemm_grad(gradient, kernel):
    _, left, right = kernel.src[1:]
    return None, (Tensor(gradient) @ Tensor(right).T).uop, (Tensor(left).T @ Tensor(gradient)).uop


def custom_gemm(tensor):
    def step(left, right, seed):
        dest = Tensor.empty(left.shape[0], right.shape[1])
        out = dest.custom_kernel(left, right, fxn=_custom_gemm, grad_fxn=_custom_gemm_grad)[0]
        dx, dw = out.gradient(left, right, gradient=seed)
        out.realize(dx, dw)
        return out, dx, dw

    def args(name):
        left = tensor("left" if name == "captured" else "fresh")
        if name == "view":
            left = left.flip(0).contiguous()
        return left.realize(), tensor("right").realize(), tensor("seed").realize()

    eager, dx, dw = step(*args("captured"))
    results = dict(eager=eager, eager_dx=dx, eager_dw=dw)
    captured = TinyJit(step)
    for name in ("captured", "fresh", "view"):
        out, dx, dw = captured(*args(name))
        results[name] = tensor_result(out)
        results[name + "_dw"] = tensor_result(dw)
        if name == "captured":
            results[name + "_dx"] = tensor_result(dx)
    return {name: tensor_result(value) if isinstance(value, Tensor) else value for name, value in results.items()}


def custom_inspection(tensor):
    def add_one(inputs, name):
        def kernel(dest, src):
            dest, src = dest.flatten(), src.flatten()
            i = UOp.range(dest.numel(), 0)
            return dest[i].store(src[i] + 1).end(i).sink(arg=KernelInfo(name=name))
        return Tensor.empty_like(inputs).custom_kernel(inputs, fxn=kernel)[0]

    first = add_one(tensor("x").contiguous().realize(), "add_one_first")
    second = add_one(first.reshape(2, 6), "add_one_second").reshape(3, 4)
    pending = not first.uop.is_realized and not second.uop.is_realized
    linear = second.schedule_linear()
    names = [call.src[0].arg.name for call in linear.src]
    assert names == ["add_one_first", "add_one_second"]
    GlobalCounters.reset()
    ranges = []
    # The pinned CPU runtime has no device profile events. Measure its
    # scheduled calls with the same host range API as test_cpu_profile.
    for name, call in zip(names, linear.src, strict=True):
        with cpu_profile(name, "CPU") as event:
            run_linear(linear.replace(src=(call,)))
        assert event.en >= event.st
        ranges.append(event.name)
    executed = GlobalCounters.kernel_count
    output = tensor_result(second)
    GlobalCounters.reset()
    second.realize()
    return dict(pending=pending, scheduled=len(linear.src), executed=executed,
                ranges=ranges, output=output, reused=GlobalCounters.kernel_count)


def variable_binding(tensor):
    variable = Variable("scale", -4, 10, multiple_of=2)
    positive, negative = variable.bind(2), variable.bind(-4)
    unbound, value = positive.unbind()
    assert unbound is variable and value == 2
    assert "not in range" in expected_error(lambda: variable.bind(12), AssertionError)["message"]
    assert "not divisible" in expected_error(lambda: variable.bind(3), AssertionError)["message"]
    wide = Tensor(Variable("wide", 0, 1 << 40, dtype=dtypes.int64).bind(1 << 35))
    scale = TinyJit(lambda x, v: (x * v).realize())
    results = dict(name=unbound.expr, invalid_bounds="rejected", invalid_multiple="rejected",
                   wide=typed_tensor_result(wide),
                   scalar=typed_tensor_result(Tensor(positive, dtype=dtypes.float32)))
    x = tensor("x").realize()
    for name, binding in (("positive", positive), ("negative", negative), ("positive_again", positive)):
        results[name] = tensor_result(scale(x, Tensor(binding, dtype=dtypes.float32).clone("CPU").realize()))
    return results


def device_transfer(tensor):
    x = tensor("x").realize()
    pending = x + x
    view = pending.permute(1, 0).flip(0)
    moved = view.to("CPU:1")
    restored = moved.to("CPU")
    dx, = restored.square().sum().gradient(x)
    wide = Tensor([2**40, -2**42, 2**50], dtype=dtypes.int64, device="CPU").realize()
    return dict(roundtrip=tensor_result(restored), dx=tensor_result(dx),
                same_placement=x.to("CPU") is x,
                wide=typed_tensor_result(wide.flip(0).to("CPU:1").to("CPU")),
                empty=tensor_result(tensor("empty").to("CPU:1").to("CPU")),
                scalar=tensor_result(tensor("scalar").to("CPU:1").to("CPU")))


def deferred_multi_device(tensor):
    x, bias = tensor("x").realize(), tensor("bias").to("CPU:1").realize()
    remote = (x + x).to("CPU:1")
    output = (remote + bias) * remote
    loss = output.to("CPU").sum()
    unused = tensor("x").realize()
    dx, db, zero = loss.gradient(x, bias, unused)
    return {name: typed_tensor_result(value.to("CPU")) for name, value in dict(
        local=loss, remote=output, dx=dx, db=db, zero=zero,
    ).items()}


def sharded_collectives(tensor):
    devices = ("CPU", "CPU:1")
    x = tensor("x").realize()
    sharded = x.shard(devices, axis=0)
    assert sharded.device == devices
    replica = sharded.sum(0)
    # The pinned CPU runtime cannot realize this adjoint of MULTI because
    # its schedule leaves _device_num unbound. Differentiate the same
    # reduction expressed as explicit per-rank slices and copies.
    local_sum = x[0] + x[1].to("CPU:1").to("CPU")
    dx, = (local_sum + local_sum).square().sum().gradient(x)
    expected_error(lambda: x[:1].shard(devices, axis=0), RuntimeError)
    return dict(gathered=tensor_result(sharded.to("CPU")), uneven="rejected",
                reduced=tensor_result(replica.to("CPU")), dx=tensor_result(dx))


def sharded_training(tensor):
    devices = ("CPU", "CPU:1")
    x = tensor("x").realize()
    weight = tensor("weight").realize()
    # The pinned shard API requires divisibility. Build the explicitly sized
    # columns from two independent leaves and compare to a single dense weight.
    parts = [w.to(dev).contiguous().clone().realize()
             for w, dev in zip(weight.split((1, 2), dim=1), devices, strict=True)]
    labels = [t.to(dev).realize()
              for t, dev in zip(tensor("target").split((1, 2), dim=1), devices, strict=True)]
    options = dict(lr=0.125, b1=0.5, b2=0.75, weight_decay=0.25)
    group = nn.optim.OptimizerGroup(*(nn.optim.AdamW([w], **options) for w in parts))
    dense = nn.optim.AdamW([weight], **options)

    def gather(values):
        return values[0].cat(values[1].to("CPU"), dim=1)

    results = {}
    with Context(TRAINING=1):
        for step in range(2):
            out = [x.to(dev) @ w for dev, w in zip(devices, parts, strict=True)]
            loss = (out[0] - labels[0]).square().sum() + (out[1] - labels[1]).square().sum().to("CPU")
            dense_out = x @ weight
            dense_loss = (dense_out - tensor("target")).square().sum()
            dx, *gradients = loss.gradient(x, *parts)
            dense_dx, weight.grad = dense_loss.gradient(x, weight)
            for param, grad in zip(parts, gradients, strict=True):
                param.grad = grad
            Tensor.realize(dx, dense_dx, weight.grad, *gradients, loss, dense_loss, *out, dense_out)
            for name, actual, expected in (
                ("output", gather(out), dense_out), ("loss", loss, dense_loss),
                ("dx", dx, dense_dx), ("dw", gather(gradients), weight.grad),
            ):
                compare_tensor("sharded_training", name, tensor_result(actual), tensor_result(expected), "CPU")
                results[f"{name}_{step}"] = tensor_result(actual)
            group.step()
            dense.step()
            for name, actual, expected in (
                ("weight", gather(parts), weight), ("first", gather([opt.m[0] for opt in group.optimizers]), dense.m[0]),
                ("second", gather([opt.v[0] for opt in group.optimizers]), dense.v[0]),
            ):
                compare_tensor("sharded_training", name, tensor_result(actual), tensor_result(expected), "CPU")
                results[f"{name}_{step}"] = tensor_result(actual)
    return results


REFERENCE_CASES = {
    "device_transfer": device_transfer,
    "deferred_multi_device": deferred_multi_device,
    "sharded_collectives": sharded_collectives,
    "sharded_training": sharded_training,
    "custom_gemm": custom_gemm,
    "custom_inspection": custom_inspection,
    "variable_binding": variable_binding,
    "jit_replay": jit_replay,
    "jit_symbolic": jit_symbolic,
    "jit_training": jit_training,
    "deferred_fusion": deferred_fusion,
    "deferred_training": deferred_training,
    "deferred_adjoint": deferred_adjoint,
    "deferred_realization": deferred_realization,
    "deferred_assignment": deferred_assignment,
    "deferred_views": deferred_views,

    "optimizer_groups": optimizer_groups,
    "optimizer_fused": optimizer_fused,
    "optimizer_muon": optimizer_muon,
    "offline_classifier": offline_classifier,
    "normalization_layers": normalization_layers,
    "spatial_layers": spatial_layers,
    "sequence_layers": sequence_layers,
    "attention_layer": attention_layer,
    "categorical_losses": categorical_losses,
    "offline_records": offline_records,
    "spatial_convolution": spatial_convolution,
    "spatial_transposed": spatial_transposed,
    "spatial_rank": spatial_rank,
    "spatial_pooling": spatial_pooling,
    "spatial_interpolation": spatial_interpolation,

    "random_streams": random_streams,
    "random_initializers": random_initializers,
    "random_sampling": random_sampling,
    "random_dropout": random_dropout,
    "random_distributions": random_distributions,
    "gradient_seeds": gradient_seeds,
    "gradient_repeated": gradient_repeated,
    "gradient_higher": gradient_higher,
    "detach_assign": detach_assign,
    "tied_parameter": tied_parameter,
    "matmul_vectors": matmul_vectors,
    "matmul_broadcast": matmul_broadcast,
    "matmul_empty": matmul_empty,
    "einsum": einsum,
    "qr": qr,
    "svd": svd,

    "indexed_reads": indexed_reads,
    "gather_mask": gather_mask,
    "indexed_writes": indexed_writes,
    "scatter_updates": scatter_updates,
    "concat_split": concat_split,

    "layer_relu_backward": layer_relu_backward,
    "axis_sum": axis_sum,
    "axis_reductions": axis_reductions,
    "reduction_backward": reduction_backward,
    "stable_normalization": stable_normalization,
    "typed_reductions": typed_reductions,
    "scans_ordering": scans_ordering,
    "empty_view": empty_view,
    "scalar_roundtrip": scalar_roundtrip,
    "tensor_metadata": tensor_metadata,
    "tensor_creation": tensor_creation,
    "tensor_hashing": tensor_hashing,
    "transposed_offset_view": transposed_offset_view,
    "movement_chain": movement_chain,
    "movement_padding": movement_padding,
    "elementwise_backward": elementwise_backward,
    "stored_parameter": stored_parameter,
    "train_sgd": train_sgd,
    "train_muon_adamw": train_muon_adamw,
}
BASELINE_CASES = ("layer_relu_backward", "train_sgd", "train_muon_adamw")
STORAGE_CASES = ("scalar_roundtrip", "empty_view", "transposed_offset_view", "tensor_metadata", "tensor_creation",
                 "tensor_hashing")
MOVEMENT_CASES = ("movement_chain", "movement_padding")
REDUCTION_CASES = ("axis_sum", "axis_reductions", "reduction_backward", "stable_normalization",
                   "typed_reductions", "scans_ordering")
INDEX_CASES = ("indexed_reads", "gather_mask", "indexed_writes", "scatter_updates", "concat_split")
LINALG_CASES = ("matmul_vectors", "matmul_broadcast", "matmul_empty", "einsum", "qr", "svd")
AUTOGRAD_CASES = ("stored_parameter", "gradient_seeds", "gradient_repeated", "gradient_higher",
                  "detach_assign", "tied_parameter")
RANDOM_CASES = ("random_streams", "random_initializers", "random_sampling", "random_dropout",
                "random_distributions")
SPATIAL_CASES = ("spatial_convolution", "spatial_transposed", "spatial_rank",
                 "spatial_pooling", "spatial_interpolation")
NN_CASES = ("offline_classifier", "normalization_layers", "spatial_layers", "sequence_layers", "attention_layer",
            "categorical_losses", "offline_records")
OPTIMIZER_CASES = ("optimizer_groups", "optimizer_muon", "optimizer_fused")
DEFERRED_CASES = ("deferred_realization", "deferred_assignment", "deferred_views",
                  "deferred_fusion", "deferred_training", "deferred_adjoint")
JIT_CASES = ("jit_replay", "jit_symbolic", "jit_training")
CUSTOM_CASES = ("custom_gemm", "custom_inspection", "variable_binding")
MULTI_CASES = ("device_transfer", "deferred_multi_device", "sharded_collectives", "sharded_training")
OPEN_CASES = ()
TENSOR_FIELDS = {"shape", "dtype", "device", "values"}


def oracle_input(inputs, case, name):
    shape, values = inputs[f"{case}.{name}"]
    if not values:
        return Tensor.empty(*shape, dtype=dtypes.float32, device="CPU")
    return Tensor(values, dtype=dtypes.float32, device="CPU").reshape(tuple(shape))


def reference_case(inputs, name):
    return REFERENCE_CASES[name](lambda field: oracle_input(inputs, name, field))


DTYPES = {name: getattr(dtypes, name) for name in (
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "float16", "bfloat16", "float32", "float64",
)}
DTYPE_NAMES = {dtype: name for name, dtype in DTYPES.items()}


def typed_tensor_result(tensor):
    dtype = strong_dtype(tensor.dtype)
    # Materialize concrete storage when tinygrad has a weak result or uses
    # wider intermediates for FP16/BF16.
    concrete = tensor.cast(dtype)
    if concrete.device is None:
        concrete = Tensor.empty(*concrete.shape, dtype=dtype, device="CPU").assign(concrete)
    result = tensor_result(concrete.contiguous())
    result["dtype"] = DTYPE_NAMES[dtype]
    if dtypes.is_float(dtype):
        result["values"] = [
            value if math.isfinite(value) else
            "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"
            for value in result["values"]
        ]
    return result


def dtype_matrix():
    results = {}

    def emit(name, tensor):
        results[name] = typed_tensor_result(tensor)

    for name, dtype in DTYPES.items():
        is_bool = dtype == dtypes.bool
        x = Tensor([[0, 1], [1, 0]] if is_bool else [[0, 1], [2, 3]], dtype=dtype)
        y = Tensor([[1], [0 if is_bool else 2]], dtype=dtype)
        for op, result in {
            "input": x, "full": Tensor.full((2,), 3, dtype=dtype),
            "zero": Tensor.zeros(1, 0, dtype=dtype), "one": Tensor.ones((), dtype=dtype),
            "add": x + y, "sub": x - y, "mul": x * y,
            "weakint": x + 257, "weakfloat": x * 1.25, "bool": True - x,
        }.items():
            emit(f"{name}_{op}", result)
        emit(f"{name}_bits", x.bitcast(DTYPES[f"uint{dtype.itemsize * 8}"]))
        for target, out_dtype in DTYPES.items():
            emit(f"{name}_cast_{target}", x.cast(out_dtype))
            results[f"{name}_promote_{target}"] = DTYPE_NAMES[strong_dtype(least_upper_dtype(dtype, out_dtype))]

    signed = Tensor([127, -128, 64, -1], dtype=dtypes.int8)
    unsigned = Tensor([255, 0, 2, 255], dtype=dtypes.uint8)
    wide_signed = Tensor([(1 << 63) - 1, -(1 << 63)], dtype=dtypes.int64)
    wide_unsigned = Tensor([(1 << 64) - 1, 0], dtype=dtypes.uint64)
    floats = Tensor([-129.75, -1.25, 0, 127.75, 128, 256], dtype=dtypes.float32)
    words = Tensor([[16909060, -1], [-2147483648, 0]], dtype=dtypes.int32)
    byte_view = words.bitcast(dtypes.uint8)
    for name, result in {
        "int8_overflow": signed + Tensor.ones((), dtype=dtypes.int8),
        "uint8_overflow": unsigned + Tensor.ones((), dtype=dtypes.uint8),
        "mixed_sign_multiply": signed * unsigned,
        "int8_to_uint8": signed.cast(dtypes.uint8),
        "uint8_to_int8": unsigned.cast(dtypes.int8),
        "int64_overflow": wide_signed + Tensor.ones((), dtype=dtypes.int64),
        "uint64_underflow": wide_unsigned - Tensor.ones((), dtype=dtypes.uint64),
        "int64_to_uint64": wide_signed.cast(dtypes.uint64),
        "uint64_to_int64": wide_unsigned.cast(dtypes.int64),
        "mixed_int64_uint64": wide_signed + wide_unsigned,
        "mixed_half_brain": Tensor([0.125, 2048], dtype=dtypes.float16) + Tensor([0.25, 1], dtype=dtypes.bfloat16),
        "float_truncate_signed": floats.cast(dtypes.int8),
        "float_truncate_unsigned": floats.cast(dtypes.uint8),
        "float_to_bool": floats.cast(dtypes.bool),
        "half_rounding": Tensor([1.0006], dtype=dtypes.float32).cast(dtypes.float16),
        "bfloat_rounding": Tensor([1.005], dtype=dtypes.float32).cast(dtypes.bfloat16),
        "half_overflow_bits": Tensor([65504, 65520, -65520], dtype=dtypes.float32).cast(dtypes.float16).bitcast(dtypes.uint16),
        "split_bytes": byte_view,
        "join_bytes": byte_view.bitcast(dtypes.int32),
        "scalar_bitcast": Tensor(-0.0, dtype=dtypes.float32).bitcast(dtypes.uint32),
        "bool_literal_bits": Tensor([True, False], dtype=dtypes.bool).bitcast(dtypes.uint8),
        "read_bool_bits": Tensor([0, 1, 2, 3, 255], dtype=dtypes.uint8).bitcast(dtypes.bool),
        "empty_bitcast": Tensor.zeros(0, 3, dtype=dtypes.int32).bitcast(dtypes.uint8),
        "empty_broadcast": Tensor.ones(2, 0, 1, dtype=dtypes.int16) + Tensor.ones(3, dtype=dtypes.uint8),
        "range_stop_only": Tensor.arange(128, dtype=dtypes.int8),
        "range_int8_limits": Tensor.arange(-128, 128, dtype=dtypes.int8),
        "range_up": Tensor.arange(-12, 5, 4, dtype=dtypes.int16),
        "range_down": Tensor.arange(11, 2, -3, dtype=dtypes.uint32),
        "range_empty": Tensor.arange(5, 2, dtype=dtypes.int32),
        "cast_fp32_view": Tensor([0, 1, 2, 3], dtype=dtypes.float32)[1::2].cast(dtypes.int32),
    }.items():
        emit(name, result)
    expected_error(lambda: Tensor.arange(127, 130, 2, dtype=dtypes.int8), OverflowError)
    expected_error(lambda: Tensor.arange(0, 1, 0, dtype=dtypes.int32), ZeroDivisionError)
    expected_error(lambda: Tensor.ones(0, 3, dtype=dtypes.uint8).bitcast(dtypes.int32).shape, RuntimeError)
    expected_error(lambda: Tensor(1, dtype=dtypes.int32).bitcast(dtypes.uint8).tolist(), IndexError)
    return results | {
        "range_overflow": "unrepresentable_range", "zero_step": "zero_step",
        "bitcast_bad_width": "indivisible_row", "bitcast_scalar_resize": "scalar_resize",
    }


def elementwise():
    results = {}

    def emit(name, tensor):
        results[name] = typed_tensor_result(tensor)

    lhs = Tensor([[-128, -7, 7], [2, 5, -5]], dtype=dtypes.int8).realize()
    a = lhs[:, ::-1].permute(1, 0)
    b = Tensor([-1, 3], dtype=dtypes.int16).realize()
    bits = Tensor([1, 0], dtype=dtypes.uint8).realize()
    mask = Tensor([[True], [False], [True]]).realize()
    empty = Tensor.empty(0, 1, 2, dtype=dtypes.int8)
    for name, tensor in {
        "true_div": a / b,
        "floor_div": a // b,
        "trunc_div": a.div(b, rounding_mode="trunc"),
        "mod": a % b,
        "fmod": a.fmod(b),
        "overflow_div": lhs // Tensor(-1, dtype=dtypes.int8),
        "unsigned_div": bits // Tensor(1, dtype=dtypes.uint8),
        "and": a & bits, "or": a | bits, "xor": a ^ bits, "not": ~bits,
        "lshift": a << bits, "rshift": a >> bits,
        "int_pow": lhs.pow(Tensor(3, dtype=dtypes.int8)),
        "uint_neg": -bits, "int_abs": lhs.abs(), "int_sqrt": bits.sqrt(),
        "bool_not": -mask, "bool_and": mask & bits.cast(dtypes.bool),
        "bool_or": mask | bits.cast(dtypes.bool), "bool_xor": mask ^ bits.cast(dtypes.bool),
        "bool_sign": mask.sign(), "bool_div": mask / Tensor(True, dtype=dtypes.bool),
        "where": mask.where(a, bits), "masked_fill": a.masked_fill(mask, b),
        "eq": a == bits, "ne": a != bits,
        "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b,
        "empty_select": mask.where(empty, bits), "empty_compare": empty < a,
    }.items():
        emit(name, tensor)

    x = Tensor([-0.0, 0.0, -math.inf, math.inf, math.nan, -2.0, 2.0]).realize()
    y = Tensor([0.0, -0.0, -math.inf, math.nan, 1.0, 2.0, math.nan]).realize()
    for name, tensor in {
        "input": x, "div": x / y, "mod": x % y, "fmod": x.fmod(y),
        "max": x.maximum(y), "min": x.minimum(y), "eq": x == y, "lt": x < y,
        "le": x <= y, "ge": x >= y, "invert_truth": x.logical_not(),
        "bool_cast": x.cast(dtypes.bool), "pow": x.pow(y),
        "only_negative_inf": x.isinf(detect_positive=False),
        "neither_inf": x.isinf(detect_positive=False, detect_negative=False),
    }.items():
        emit("special_" + name, tensor)
    for op in ("abs", "relu", "isfinite", "isnan", "isinf", "reciprocal", "sqrt", "rsqrt",
               "sin", "cos", "tan", "exp", "exp2", "log", "log2", "sign", "sigmoid", "tanh"):
        name = {"isfinite": "finite", "isnan": "nan", "isinf": "inf"}.get(op, op)
        emit("special_" + name, getattr(x, op)())

    fractions = Tensor([-3.5, -2.5, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 2.5, 3.5, math.inf, math.nan]).realize()
    for op in ("floor", "ceil", "trunc", "round"):
        emit("rounding_" + ("even" if op == "round" else op), getattr(fractions, op)())
    divisor = Tensor(2, dtype=dtypes.float32)
    emit("rounding_floor_div", fractions // divisor)
    emit("rounding_trunc_div", fractions.div(divisor, rounding_mode="trunc"))
    half = Tensor([[0.125], [1.5]], dtype=dtypes.float16).realize()
    bf = Tensor([0.5, 2, 4], dtype=dtypes.bfloat16).realize()
    double = Tensor([0.25, 3, 9], dtype=dtypes.float64).realize()
    emit("half_sin", half.sin())
    emit("bf_exp", bf.exp())
    emit("mixed_float", half / bf)
    emit("float_pow", bf.pow(double))
    emit("double_log", double.log())
    exp2_limits = Tensor([-150.0, -149.0, -127.0, 126.0, 127.0, 128.0]).realize()
    emit("exp2_limits", exp2_limits.exp2().bitcast(dtypes.uint32))

    for name, error, message, expected, action in (
        ("shape", IndexError, "shape mismatch", "incompatible_broadcast", lambda: (a < Tensor.zeros(3)).realize()),
        ("mask", RuntimeError, "cond must be bool", "non_boolean_condition", lambda: lhs.where(lhs, lhs)),
        ("bits", RuntimeError, "Ops.AND", "floating_bitwise", lambda: (x & x).realize()),
        ("shift", RuntimeError, "shift operands must be int", "floating_shift", lambda: (x >> x).realize()),
    ):
        observation = expected_error(action, error)
        if message not in observation["message"]:
            raise AssertionError(f"unexpected error for {name}: {observation}")
        results["invalid_" + name] = expected
    return results


def check_unsupported_dtypes():
    # Query native renderer support without initializing a GPU or requiring
    # either renderer to emulate FP8. The local typed API rejects FP8 itself.
    for label, renderer, accelerator in (
        ("CPU", Device["CPU"].renderer, []),
        ("sm_120 PTX", PTXRenderer(Target("CUDA", arch="sm_120")), ["--target-accelerator", "sm_120"]),
    ):
        if dtypes.fp8e4m3 in renderer.supported_dtypes():
            raise AssertionError(f"pinned {label} renderer unexpectedly lists FP8 E4M3 as native")
        with TemporaryDirectory() as directory:
            source = Path(directory) / "unsupported_dtype.mojo"
            source.write_text(
                "from mojograd import GPU, TypedTensor\n"
                "def main() raises:\n"
                + ('    var device = GPU()\n' if accelerator else '')
                + '    _ = TypedTensor[DType.float8_e4m3fn].zeros([0]'
                + (', device=device^' if accelerator else '')
                + ')\n'
            )
            result = subprocess.run(
                ["pixi", "run", "--locked", "mojo", "build", "-I", ".", *accelerator, str(source),
                 "-o", str(source.with_suffix(""))],
                cwd=ROOT, capture_output=True, text=True,
            )
            if result.returncode == 0 or "constraint failed: unsupported tensor dtype" not in result.stderr:
                raise AssertionError(f"expected {label} FP8 compile-time rejection:\n{result.stderr}")
        print(f"{label} PASS FP8 E4M3 native dtype restriction", flush=True)


def check_elementwise_controls(actual, expected):
    for field, index, wrong in (
        ("special_input", 0, 0.0),
        ("special_reciprocal", 0, "inf"),
        ("special_nan", 4, False),
        ("special_sqrt", 2, 0.0),
    ):
        changed = deepcopy(actual)
        changed[field]["values"][index] = wrong
        require_rejection(field, f"elementwise.{field}.values[{index}]",
                          lambda: compare_case("elementwise", changed, expected, "CPU"))


def mojo_command(source, accelerator, runner):
    if runner:
        return [str(runner.resolve())]
    target = ["--target-accelerator", accelerator] if accelerator else []
    return ["pixi", "run", "--locked", "mojo", "run", "-I", ".", *target, source]


def record_evidence(rows, backend, case, expected, status, detail="-"):
    counts = Counter(value["dtype"] if isinstance(value, dict) and "dtype" in value else "metadata"
                     for value in expected.values())
    for dtype, count in sorted(counts.items()):
        rows.append((backend, case, dtype, count, status, detail))


def scope_metal(expected, evidence):
    """Exclude only records that require FP64 storage, including casts out of it."""
    no_float64 = {
        "tensor_creation": {"singleton"},
        "random_streams": {"float64"},
        "elementwise": {"float_pow", "double_log"},
        "dtype_matrix": {field for field in expected.get("dtype_matrix", ())
                         if "_promote_" not in field and "float64" in field},
    }
    scoped = {}
    for case, fields in expected.items():
        omitted = no_float64.get(case, set())
        scoped[case] = {name: value for name, value in fields.items() if name not in omitted}
        for name in sorted(omitted):
            record_evidence(evidence, "gpu", case, {name: fields[name]}, "not-applicable",
                            f"Metal excludes FP64 storage ({name})")
    if "random_streams" in scoped:
        # An unsupported draw cannot advance the stream used by rand_like.
        scoped["random_streams"] = random_streams(None, float64=False)
    return scoped


def check_dtype_matrix(backend, accelerator, runner, evidence, api=None):
    name = "dtype_matrix"
    expected = {name: dtype_matrix(), "elementwise": elementwise()}
    failed, actual = check_cases(
        [*mojo_command("tests/run_dtype_matrix.mojo", accelerator, runner), backend],
        backend, expected, evidence, api,
    )
    if backend == "cpu" and not failed:
        check_elementwise_controls(actual["elementwise"], expected["elementwise"])
        check_unsupported_dtypes()
    return failed


def parse_mojo(output, cases):
    results = {case: {} for case in cases}
    for line in output.splitlines():
        if line.startswith("# "):
            print(line[2:], flush=True)
            continue
        key, payload = line.split("\t", 1)
        case, field = key.split(".", 1)
        if case not in results or not field or field in results[case]:
            raise ValueError(f"unexpected or duplicate Mojo record {key}")
        results[case][field] = json.loads(payload)
    return results


class Mismatch(AssertionError):
    def __init__(self, path, detail):
        self.path = path
        super().__init__(f"{path}: {detail}")


def compare_exact(actual, expected, path):
    if type(actual) is not type(expected):
        raise Mismatch(path, f"got {actual!r}, expected {expected!r}")
    if isinstance(expected, dict):
        compare_keys(actual, expected, path)
        for key in expected:
            compare_exact(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise Mismatch(path, f"got {len(actual)} items, expected {len(expected)}")
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            compare_exact(value, reference, f"{path}[{index}]")
    elif actual != expected:
        raise Mismatch(path, f"got {actual!r}, expected {expected!r}")


def compare_keys(actual, expected, path):
    if not isinstance(actual, dict):
        raise Mismatch(path, f"expected an object, got {actual!r}")
    if actual.keys() != expected.keys():
        raise Mismatch(path, f"missing {sorted(expected.keys() - actual.keys())}, "
                       f"unexpected {sorted(actual.keys() - expected.keys())}")


def fp32_tolerance(case, field):
    if case == "tensor_creation" and field in ("ascending", "descending"):
        # Allow for FP32 rounding or contraction in multiply and add.
        return 1e-7, 1e-6
    if case in MULTI_CASES:
        # Reduction order and AdamW arithmetic can change FP32 rounding.
        return (2e-6, 2e-6) if case == "sharded_training" else (0, 0)
    # Preserve the training example tolerances. The other fixtures use simple
    # FP32 arithmetic and allow small differences in backend rounding.
    if case == "spatial_layers" and field.startswith("d"):
        # The channel-wise norm of two nearly equal values cancels terms in
        # its FP32 adjoint before those terms reach the convolution weights.
        return 1e-5, 4e-6
    if case in CUSTOM_CASES:
        return 0, 0
    if case in OPTIMIZER_CASES:
        # FP32 norm reductions, momentum and bias correction round at different points.
        return 3e-6, 8e-7
    if case in NN_CASES:
        return 3e-6, 8e-7
    if case in ("spatial_convolution", "spatial_transposed", "spatial_rank"):
        return 0, 0  # Small binary fractions and integers throughout.
    if case == "spatial_pooling":
        return 2e-6, 2e-7  # Fractional divisors and overlapping adjoints.
    if case == "spatial_interpolation":
        return (2e-6, 5e-7) if "nearest" not in field else (0, 0)
    if case in ("random_streams", "random_sampling"):
        return 0, 0
    if case == "random_initializers":
        return (0, 0) if field == "after" else (2e-6, 3e-7)
    if case == "random_dropout":
        return (0, 0) if field == "after" else (1e-7, 0)
    if case in STORAGE_CASES + MOVEMENT_CASES + INDEX_CASES + DEFERRED_CASES + JIT_CASES or case == "dtype_matrix":
        return 0, 0
    if case == "elementwise":
        if field in ("double_log", "float_pow"):
            return 1e-12, 1e-12
        # FP32 transcendental algorithms differ in range reduction and
        # intermediate rounding. Exact cases (including binary fractions,
        # rounding, and the chosen half/bfloat outputs) use zero tolerance.
        if field in {"special_sqrt", "special_rsqrt", "special_sin", "special_cos", "special_tan",
                     "special_exp", "special_exp2", "special_log", "special_log2",
                     "special_sigmoid", "special_tanh", "true_div", "int_sqrt"}:
            return 2e-6, 2e-7
        return 0, 0
    if case == "elementwise_backward":
        return 5e-6, 5e-7
    if case == "stable_normalization":
        if field == "logsumexp":
            return 0, 2e-3  # Two FP32 ULPs near the largest fixture logit.
        return 5e-6, 5e-7
    if case == "reduction_backward" and field == "dprod":
        return 2e-6, 2e-7
    if case == "axis_reductions" and field in ("dx", "dvariance", "mean", "variance", "std"):
        return 2e-6, 2e-7
    if case == "typed_reductions" and field in ("half_mean", "integer_mean"):
        return 2e-6, 2e-7
    if case in REDUCTION_CASES:
        return 0, 0
    if case in ("matmul_vectors", "matmul_broadcast", "matmul_empty", "einsum"):
        return 0, 0  # Small binary fractions and integers throughout.
    if case in ("gradient_seeds", "gradient_repeated", "detach_assign"):
        return 0, 0
    if case == "gradient_higher":
        # Products include reciprocal rounding in the adjoint.
        return (2e-6, 2e-7) if field in ("dproduct", "ddproduct") else (0, 0)
    if case == "tied_parameter":
        # Loss and gradient sums combine several rounded FP32 terms per update.
        # Gradients can cancel to near zero even when individual terms are large.
        return (2e-6, 1e-5) if field.startswith(("d", "replay_")) else (2e-6, 2e-6)
    if case == "svd":
        return 2e-5, 2e-6
    if case == "train_sgd":
        return 1e-5, 1e-6
    if case == "train_muon_adamw":
        return 0, 2e-6 if field.startswith("loss_") else 1e-5
    return 0, 1e-6


def compare_tensor(case, field, actual, expected, device, *, factor=False):
    path = f"{case}.{field}"
    compare_keys(actual, expected, path)
    for key in ("shape", "dtype"):
        compare_exact(actual[key], expected[key], f"{path}.{key}")
    compare_exact(expected["device"], "CPU", f"{path}.oracle_device")
    compare_exact(actual["device"], device, f"{path}.device")
    values, references = actual["values"], expected["values"]
    if expected["dtype"] not in ("float16", "bfloat16", "float32", "float64"):
        compare_exact(values, references, f"{path}.values")
        return
    count = math.prod(expected["shape"])
    if not isinstance(values, list) or len(values) != count or len(references) != count:
        raise Mismatch(f"{path}.values", f"expected {count} elements, got {values!r}")
    rel_tol, abs_tol = fp32_tolerance(case, field)
    for index, (value, reference) in enumerate(zip(values, references, strict=True)):
        path_at_index = f"{path}.values[{index}]"
        if factor:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise Mismatch(path_at_index, f"expected a finite factor value, got {value!r}")
            continue
        if case in ("elementwise", *REDUCTION_CASES, *SPATIAL_CASES) and isinstance(reference, str):
            compare_exact(value, reference, path_at_index)
            continue
        if case == "elementwise":
            if reference == 0 and value == 0 and math.copysign(1, value) != math.copysign(1, reference):
                raise Mismatch(path_at_index, f"got {value!r}, expected {reference!r}")
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not math.isfinite(reference)
                or not math.isclose(value, reference, rel_tol=rel_tol, abs_tol=abs_tol)):
            raise Mismatch(f"{path}.values[{index}]", f"got {value!r}, expected {reference!r}")


def matrix_batch(record):
    rows, cols = record["shape"][-2:]
    values = record["values"]
    for batch in range(math.prod(record["shape"][:-2])):
        offset = batch * rows * cols
        yield [values[offset + row * cols:offset + (row + 1) * cols] for row in range(rows)]


def matrix_transpose(matrix):
    return list(zip(*matrix, strict=True))


def matrix_product(left, right):
    columns = matrix_transpose(right)
    return [[math.fsum(a * b for a, b in zip(row, col, strict=True)) for col in columns]
            for row in left]


def check_matrix(path, actual, expected, abs_tol=2e-6, rel_tol=2e-6):
    for i, (row, target) in enumerate(zip(actual, expected, strict=True)):
        for j, (value, reference) in enumerate(zip(row, target, strict=True)):
            if not math.isclose(value, reference, abs_tol=abs_tol, rel_tol=rel_tol):
                raise Mismatch(f"{path}[{i}][{j}]", f"got {value!r}, expected {reference!r}")


def check_orthogonal(path, columns):
    width = len(columns[0])
    identity = [[float(i == j) for j in range(width)] for i in range(width)]
    check_matrix(path, matrix_product(matrix_transpose(columns), columns), identity)


def check_decomposition(case, factors):
    source = factors["input"]
    m, n = source["shape"][-2:]
    if case == "qr":
        for batch, (a, q, r) in enumerate(zip(
            matrix_batch(source), matrix_batch(factors["q"]), matrix_batch(factors["r"]), strict=True
        )):
            path = f"qr.batch[{batch}]"
            check_orthogonal(path + ".orthogonality", q)
            check_matrix(path + ".reconstruction", matrix_product(q, r), a)
            for i in range(m):
                for j in range(min(i, n)):
                    if abs(r[i][j]) > 2e-6:
                        raise Mismatch(path + ".upper_triangle", f"nonzero R[{i}][{j}] = {r[i][j]}")
        return

    k = min(m, n)
    for prefix in ("", "thin_"):
        singulars = factors[prefix + "s"]["values"]
        for batch, (a, u, vt) in enumerate(zip(
            matrix_batch(source), matrix_batch(factors[prefix + "u"]),
            matrix_batch(factors[prefix + "vt"]), strict=True
        )):
            path = f"svd.{prefix}batch[{batch}]"
            singular = singulars[batch*k:(batch+1)*k]
            if any(value < 0 for value in singular) or singular != sorted(singular, reverse=True):
                raise Mismatch(path + ".singular_values", f"expected descending nonnegative values, got {singular}")
            scaled_u = [[value * singular[i] for i, value in enumerate(row[:k])] for row in u]
            check_orthogonal(path + ".u_orthogonality", u)
            check_orthogonal(path + ".v_orthogonality", matrix_transpose(vt))
            check_matrix(path + ".reconstruction", matrix_product(scaled_u, vt[:k]), a)


def check_distribution(field, record):
    path = f"random_distributions.{field}"
    values = record["values"]
    if len(values) != 16384 or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise Mismatch(path, "expected 16384 finite samples")

    def interval(name, value, low, high):
        if not low <= value <= high:
            raise Mismatch(f"{path}.{name}", f"got {value}, expected [{low}, {high}]")

    if field == "uniform":
        if min(values) < 0 or max(values) >= 1:
            raise Mismatch(path, "uniform samples fell outside [0, 1)")
        interval("mean", fmean(values), 0.485, 0.515)
        interval("variance", pvariance(values), 0.078, 0.089)
        for quartile in range(4):
            interval(f"quartile_{quartile}", sum(int(4 * x) == quartile for x in values) / len(values), 0.23, 0.27)
    elif field == "normal":
        interval("mean", fmean(values), 2.92, 3.08)
        interval("variance", pvariance(values), 3.8, 4.2)
        interval("within_std", sum(abs(x - 3) < 2 for x in values) / len(values), 0.66, 0.71)
        interval("upper_tail", sum(x >= 7 for x in values) / len(values), 0.016, 0.030)
        interval("lower_tail", sum(x <= -1 for x in values) / len(values), 0.016, 0.030)
    elif field == "dropout":
        if any(x != 0 and not math.isclose(x, 4 / 3, rel_tol=1e-7) for x in values):
            raise Mismatch(path, "kept dropout values did not have the expected scale")
        interval("dropped", values.count(0) / len(values), 0.23, 0.27)
        interval("mean", fmean(values), 0.97, 1.03)
    else:
        counts = Counter(values)
        categories = {-2: 0.2, -1: 0.2, 0: 0.2, 1: 0.2, 2: 0.2} if field == "integers" else {0: 0.25, 2: 0.75}
        compare_exact(sorted(counts), sorted(categories), f"{path}.support")
        for category, frequency in categories.items():
            interval(f"frequency_{category}", counts[category] / len(values), frequency - 0.02, frequency + 0.02)


def compare_case(name, actual, expected, device):
    compare_keys(actual, expected, name)
    for field, reference in expected.items():
        if name == "random_distributions":
            compare_keys(actual[field], reference, f"{name}.{field}")
            compare_exact(reference["device"], "CPU", f"{name}.{field}.oracle_device")
            for key in ("shape", "dtype"):
                compare_exact(actual[field][key], reference[key], f"{name}.{field}.{key}")
            compare_exact(actual[field]["device"], device, f"{name}.{field}.device")
            check_distribution(field, reference)
            check_distribution(field, actual[field])
            continue
        if isinstance(reference, dict) and reference.keys() == TENSOR_FIELDS:
            # Signs and bases can vary. Check metadata here and verify the
            # defining invariants after reading all factors.
            factor = name in ("qr", "svd") and field in ("q", "r", "u", "vt", "thin_u", "thin_vt")
            compare_tensor(name, field, actual[field], reference, device, factor=factor)
        else:
            compare_exact(actual[field], reference, f"{name}.{field}")
    if name in ("qr", "svd"):
        check_decomposition(name, expected)
        check_decomposition(name, actual)


def require_rejection(control, expected_path, action):
    try:
        action()
    except Mismatch as error:
        if error.path != expected_path:
            raise AssertionError(f"{control} failed at the wrong field: {error}") from error
        print(f"Rejected wrong {control}: {error}", flush=True)
        return
    raise AssertionError(f"wrong {control} passed comparison")


def check_negative_controls(actual, expected, passed):
    axis_expected = expected["axis_sum"]
    axis_actual = actual["axis_sum"]
    wrong_axis = axis_actual | {"output": axis_actual["other_axis"]}
    require_rejection("axis", "axis_sum.output.shape[0]",
                      lambda: compare_case("axis_sum", wrong_axis, axis_expected, "CPU"))

    wrong_tie = deepcopy(actual["scans_ordering"])
    wrong_tie["top_idx"]["values"][0], wrong_tie["top_idx"]["values"][2] = (
        wrong_tie["top_idx"]["values"][2], wrong_tie["top_idx"]["values"][0]
    )
    require_rejection("tie order", "scans_ordering.top_idx.values[0]", lambda: compare_case(
        "scans_ordering", wrong_tie, expected["scans_ordering"], "CPU"))

    wrong_special = deepcopy(actual["stable_normalization"])
    wrong_special["special_softmax"]["values"][0] = 0.
    require_rejection("softmax NaN", "stable_normalization.special_softmax.values[0]",
                      lambda: compare_case("stable_normalization", wrong_special,
                                           expected["stable_normalization"], "CPU"))

    wrong_repeat = deepcopy(actual["gather_mask"])
    wrong_repeat["dgather"]["values"][2] = 2.
    require_rejection("repeated gather gradient", "gather_mask.dgather.values[2]",
                      lambda: compare_case("gather_mask", wrong_repeat,
                                           expected["gather_mask"], "CPU"))

    if "qr" in passed:
        wrong_q = deepcopy(actual["qr"])
        wrong_q["q"]["values"] = [value * 2 for value in wrong_q["q"]["values"]]
        require_rejection("QR factor norm", "qr.batch[0].orthogonality[0][0]",
                          lambda: compare_case("qr", wrong_q, expected["qr"], "CPU"))

    if "tied_parameter" in passed:
        missing_tied_path = deepcopy(actual["tied_parameter"])
        missing_tied_path["dw_0"]["values"][0] *= 0.5
        require_rejection("tied gradient", "tied_parameter.dw_0.values[0]", lambda: compare_case(
            "tied_parameter", missing_tied_path, expected["tied_parameter"], "CPU"))

    if "random_streams" in passed:
        stale_counter = deepcopy(actual["random_streams"])
        stale_counter["second"] = stale_counter["first"]
        require_rejection("stale RNG counter", "random_streams.second.values[0]", lambda: compare_case(
            "random_streams", stale_counter, expected["random_streams"], "CPU"))

    if "random_distributions" in passed:
        biased_uniform = deepcopy(actual["random_distributions"]["uniform"])
        biased_uniform["values"] = [value * 0.75 for value in biased_uniform["values"]]
        require_rejection("biased uniform", "random_distributions.uniform.mean",
                          lambda: check_distribution("uniform", biased_uniform))

    if "optimizer_groups" in passed:
        stale_moment = deepcopy(actual["optimizer_groups"])
        stale_moment["first_adamw_1"] = stale_moment["first_adamw_0"]
        require_rejection("stale optimizer moment", "optimizer_groups.first_adamw_1.values[0]",
                          lambda: compare_case("optimizer_groups", stale_moment,
                                               expected["optimizer_groups"], "CPU"))

    if "offline_classifier" in passed:
        wrong_state = deepcopy(actual["offline_classifier"])
        wrong_state["running_var_0"]["values"][0] = 1
        require_rejection("running variance", "offline_classifier.running_var_0.values[0]",
                          lambda: compare_case("offline_classifier", wrong_state,
                                               expected["offline_classifier"], "CPU"))
    if "spatial_pooling" in passed:
        wrong_divisor = actual["spatial_pooling"] | {"exclude": actual["spatial_pooling"]["include"]}
        require_rejection("pooling divisor", "spatial_pooling.exclude.values[0]", lambda: compare_case(
            "spatial_pooling", wrong_divisor, expected["spatial_pooling"], "CPU"))

    if "spatial_transposed" in passed:
        wrong_weight_gradient = deepcopy(actual["spatial_transposed"])
        wrong_weight_gradient["dw"]["values"][0] += 1
        require_rejection("transposed convolution gradient", "spatial_transposed.dw.values[0]",
                          lambda: compare_case("spatial_transposed", wrong_weight_gradient,
                                               expected["spatial_transposed"], "CPU"))

    if "deferred_assignment" in passed:
        wrong_version = actual["deferred_assignment"] | {"before": actual["deferred_assignment"]["after"]}
        require_rejection("deferred read version", "deferred_assignment.before.values[0]",
                          lambda: compare_case("deferred_assignment", wrong_version,
                                               expected["deferred_assignment"], "CPU"))

    if "jit_replay" in passed:
        stale = actual["jit_replay"] | {"fresh": actual["jit_replay"]["first"]}
        require_rejection("stale captured input", "jit_replay.fresh.values[0]",
                          lambda: compare_case("jit_replay", stale, expected["jit_replay"], "CPU"))

    if "sharded_training" in passed:
        wrong = actual["sharded_training"] | {"weight_1": actual["sharded_training"]["weight_0"]}
        require_rejection("stale shard update", "sharded_training.weight_1.values[0]", lambda: compare_case(
            "sharded_training", wrong, expected["sharded_training"], "CPU"))

    if "custom_gemm" in passed:
        wrong = actual["custom_gemm"] | {"fresh_dw": actual["custom_gemm"]["captured_dw"]}
        require_rejection("stale custom adjoint", "custom_gemm.fresh_dw.values[0]", lambda: compare_case(
            "custom_gemm", wrong, expected["custom_gemm"], "CPU"))

    if "custom_inspection" in passed:
        wrong = actual["custom_inspection"] | {"executed": 1}
        require_rejection("custom dispatch count", "custom_inspection.executed", lambda: compare_case(
            "custom_inspection", wrong, expected["custom_inspection"], "CPU"))

    if "deferred_training" in passed:
        stale_weight = deepcopy(actual["deferred_training"])
        stale_weight["weight"]["values"][1] = 2.0
        require_rejection("missing deferred SGD update", "deferred_training.weight.values[1]",
                          lambda: compare_case("deferred_training", stale_weight,
                                               expected["deferred_training"], "CPU"))

    layer_actual, layer_expected = actual["layer_relu_backward"], expected["layer_relu_backward"]
    wrong_dtype = deepcopy(layer_actual)
    wrong_dtype["loss"]["dtype"] = "float64"
    require_rejection("dtype", "layer_relu_backward.loss.dtype", lambda: compare_case(
        "layer_relu_backward", wrong_dtype, layer_expected, "CPU"))

    wrong_gradient = deepcopy(layer_actual)
    wrong_gradient["dx"]["values"][0] *= -1
    require_rejection("gradient", "layer_relu_backward.dx.values[0]", lambda: compare_case(
        "layer_relu_backward", wrong_gradient, layer_expected, "CPU"))


def check_cases(command, backend, expected, evidence, api):
    device = "CPU" if backend == "cpu" else "GPU"
    if backend == "gpu" and api == "metal":
        expected = scope_metal(expected, evidence)
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr, flush=True)
        check_gpu_placement(result.stdout, {"cpu": 0, "gpu": 1, "multi-gpu": 2}[backend], api)
        actual = parse_mojo(result.stdout, expected)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        detail = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            for line in error.output.splitlines():
                if line.startswith("# "):
                    print(line[2:], flush=True)
            print(error.stderr, end="", file=sys.stderr, flush=True)
            lines = error.stderr.strip().splitlines()
            if lines:
                detail = next((line for line in lines if "exception caught" in line.lower()), lines[0])
        print(f"{backend.upper()} RUNNER ERROR {detail}", file=sys.stderr, flush=True)
        for name, reference in expected.items():
            record_evidence(evidence, backend, name, reference, "runner-error", detail)
        return True, {}
    failed = False
    for name, reference in expected.items():
        try:
            compare_case(name, actual[name], reference, device)
        except (Mismatch, ValueError) as error:
            print(f"{backend.upper()} FAIL {error}", file=sys.stderr, flush=True)
            record_evidence(evidence, backend, name, reference, "fail", str(error))
            failed = True
        else:
            print(f"{backend.upper()} PASS {name} ({len(reference)} observations)", flush=True)
            record_evidence(evidence, backend, name, reference, "pass")
    return failed, actual


def check_backend(inputs, backend, *, include_open, accelerator, runner, evidence, api=None):
    if backend == "multi-gpu":
        cases = MULTI_CASES
    else:
        cases = (BASELINE_CASES + STORAGE_CASES + MOVEMENT_CASES + ("elementwise_backward",)
                 + REDUCTION_CASES + INDEX_CASES + LINALG_CASES + AUTOGRAD_CASES + RANDOM_CASES + SPATIAL_CASES
                 + NN_CASES + OPTIMIZER_CASES + DEFERRED_CASES + JIT_CASES + CUSTOM_CASES + MULTI_CASES
                 + (OPEN_CASES if include_open else ()))
    expected = {name: reference_case(inputs, name) for name in cases}
    failed, actual = check_cases(
        [*mojo_command("tests/run_fixtures.mojo", accelerator, runner), str(INPUTS), backend, *cases],
        backend, expected, evidence, api,
    )
    if backend == "cpu" and not failed:
        check_negative_controls(actual, expected, set(cases))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="also replay the Mojo GPU baseline")
    mode.add_argument("--multi-gpu", action="store_true", help="replay the two-physical-GPU cases only")
    mode.add_argument("--gpu-only", action="store_true", help="replay single-GPU cases without repeating CPU")
    mode.add_argument("--reference-cases", action="store_true", help="emit named CPU oracle results as JSON")
    parser.add_argument("--include-open", action="store_true", help="also compare the open behavior cases")
    parser.add_argument("--target-accelerator", help="compile the GPU replay for this Mojo target")
    parser.add_argument("--gpu-api", help="require this MAX API (metal enables the Metal dtype scope)")
    parser.add_argument("--fixture-runner", type=Path, help="use a prebuilt tests/run_fixtures.mojo executable")
    parser.add_argument("--dtype-runner", type=Path, help="use a prebuilt tests/run_dtype_matrix.mojo executable")
    parser.add_argument("--evidence", type=Path, help="write case and observed dtype results as TSV")
    args = parser.parse_args()
    if (args.target_accelerator or args.gpu_api) and not (args.gpu or args.gpu_only or args.multi_gpu):
        parser.error("--target-accelerator and --gpu-api require a GPU replay")
    if version("tinygrad") != "0.14.0":
        parser.exit(1, "the oracle requires tinygrad 0.14.0\n")
    evidence = []
    try:
        inputs = read_inputs(INPUTS)
        with Context(DEV="CPU"):
            if args.reference_cases:
                results = {name: reference_case(inputs, name) for name in REFERENCE_CASES}
                results["dtype_matrix"] = dtype_matrix()
                results["elementwise"] = elementwise()
                print(json.dumps(results, allow_nan=False, indent=2))
                return 0
            if args.multi_gpu:
                return int(check_backend(inputs, "multi-gpu", include_open=False,
                                         accelerator=args.target_accelerator, runner=args.fixture_runner,
                                         evidence=evidence, api=args.gpu_api))
            failed = False
            if not args.gpu_only:
                failed = check_backend(inputs, "cpu", include_open=args.include_open,
                                       accelerator=None, runner=args.fixture_runner, evidence=evidence)
                failed |= check_dtype_matrix("cpu", None, args.dtype_runner, evidence)
            if args.gpu or args.gpu_only:
                failed |= check_backend(inputs, "gpu", include_open=args.include_open,
                                        accelerator=args.target_accelerator, runner=args.fixture_runner,
                                        evidence=evidence, api=args.gpu_api)
                failed |= check_dtype_matrix("gpu", args.target_accelerator, args.dtype_runner, evidence, args.gpu_api)
    except (subprocess.CalledProcessError, Mismatch, ValueError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if args.evidence:
            with args.evidence.open("w", newline="") as file:
                writer = csv.writer(file, delimiter="\t", lineterminator="\n")
                writer.writerow(("backend", "case", "result_dtype", "observations", "case_status", "detail"))
                writer.writerows(evidence)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

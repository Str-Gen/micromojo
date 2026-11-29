"""Differentiable FP32 losses and integer-label categorical losses."""

from .layout import _size
from .storage import EQUAL, _Array
from .nn import _constant
from .tensor import Tensor
from .typed_tensor import TypedTensor


def _reduce_loss(loss: Tensor, reduction: String) raises -> Tensor:
    match reduction:
        case "none":
            return loss.copy()
        case "mean":
            return loss.mean()
        case "sum":
            return loss.sum()
        case _:
            raise Error("loss reduction must be none, mean or sum")


def _check_smoothing(smoothing: Float32) raises:
    if not (smoothing >= 0 and smoothing <= 1):
        raise Error("label smoothing must be in [0, 1]")


def _class_axis(shape: List[Int]) raises -> Int:
    if len(shape) == 0:
        raise Error("cross entropy requires a class axis")
    return 0 if len(shape) == 1 else 1


def cross_entropy(
    logits: Tensor,
    targets: Tensor,
    *,
    reduction: String = "mean",
    label_smoothing: Float32 = 0,
) raises -> Tensor:
    """Cross entropy with dense targets and class axis 1 (0 for a vector)."""
    _check_smoothing(label_smoothing)
    var shape = logits.shape()
    var axis = _class_axis(shape)
    var classes = shape[axis]
    if classes == 0 or shape != targets.shape():
        raise Error("dense cross entropy targets must match the logits")
    var smooth = logits._node[].data.filled(
        1, label_smoothing / Float32(classes)
    )
    var mixture = targets._scaled(1 - label_smoothing) + Tensor(
        smooth^, [], False
    )
    return _reduce_loss(
        -(logits.log_softmax(axis) * mixture).sum(axis), reduction
    )


def _one_hot[
    idx: DType
](logits: Tensor, labels: TypedTensor[idx], axis: Int) raises -> Tensor:
    comptime assert (
        idx.is_integral() and idx != .bool
    ), "labels must be integers"
    logits._node[].data.buffer.check_device(labels._buffer)
    var shape = logits.shape()
    var classes = shape[axis]
    var expected = List[Int](capacity=len(shape) - 1)
    for dim in range(len(shape)):
        if dim != axis:
            expected.append(shape[dim])
    if classes <= 0 or expected != labels.shape():
        raise Error("integer loss labels must match the non-class axes")
    if len(shape) == 2 and axis == 1 and classes < (1 << 24):
        # Device-side one-hot: compare float labels with a class iota. Labels
        # outside [0, classes) match nothing, like the host path below. Float32
        # represents every class index below 2**24 exactly.
        var rows = shape[0]
        var size = rows * classes
        var label_values = _Array(
            labels._buffer.dense(labels._layout).to_float32()
        )
        var iota = List[Float32](capacity=classes)
        for c in range(classes):
            iota.append(Float32(c))
        var classes_array = _Array(
            logits._node[].data.buffer.from_host(iota^)
        )
        var left = label_values.remap[False]([rows, 1], shape, size)
        var right = classes_array.remap[False]([classes], shape, size)
        return Tensor(left.binary[EQUAL](right), shape^, False)
    var values = List[Float32](length=_size(shape), fill=0)
    var indices = labels._index_values()
    # When labels exist, all extents are positive and the strides fit.
    var trailing = 1
    if indices:
        for dim in range(axis + 1, len(shape)):
            trailing *= shape[dim]
    for i in range(len(indices)):
        var label = indices[i]
        if label >= 0 and label < classes:
            values[
                (i // trailing * classes + label) * trailing + i % trailing
            ] = 1
    return Tensor.from_typed(
        TypedTensor[.float32](values^, shape^, device=labels._buffer.device)
    )


def cross_entropy[
    idx: DType
](
    logits: Tensor,
    labels: TypedTensor[idx],
    *,
    reduction: String = "mean",
    label_smoothing: Float32 = 0,
) raises -> Tensor:
    var shape = logits.shape()
    if len(shape) == 2 and 0 < shape[1] < (1 << 24):
        # Fused rows: one kernel forward and one backward instead of the
        # one-hot, log-softmax and mixture graph, with the same loss values.
        comptime assert (
            idx.is_integral() and idx != .bool
        ), "labels must be integers"
        _check_smoothing(label_smoothing)
        logits._node[].data.buffer.check_device(labels._buffer)
        if labels.shape() != [shape[0]]:
            raise Error("integer loss labels must match the non-class axes")
        var label_values = _Array(
            labels._buffer.dense(labels._layout).to_float32()
        )
        return _reduce_loss(
            logits._cross_entropy_rows(label_values, label_smoothing),
            reduction,
        )
    return cross_entropy(
        logits,
        _one_hot(logits, labels, _class_axis(logits.shape())),
        reduction=reduction,
        label_smoothing=label_smoothing,
    )


def _ignored[idx: DType](label: Scalar[idx], ignore_index: Int) -> Bool:
    comptime if idx == .uint64:
        return ignore_index >= 0 and UInt64(label) == UInt64(ignore_index)
    else:
        return Int(label) == ignore_index


def sparse_categorical_crossentropy[
    idx: DType
](
    logits: Tensor,
    labels: TypedTensor[idx],
    *,
    ignore_index: Int = -1,
    reduction: String = "mean",
    label_smoothing: Float32 = 0,
) raises -> Tensor:
    """Cross entropy on the last axis, with a mean over non-ignored labels."""
    _check_smoothing(label_smoothing)
    var axis = len(logits.shape()) - 1
    if axis < 0:
        raise Error("cross entropy requires a class axis")
    var one_hot = _one_hot(logits, labels, axis)
    var log_probs = logits.log_softmax(axis)
    var loss = -(
        (log_probs * one_hot).sum(axis)._scaled(1 - label_smoothing)
        + log_probs.mean(axis)._scaled(label_smoothing)
    )
    # The reference uses -1 as the sentinel for disabling masking.
    if ignore_index == -1:
        return _reduce_loss(loss, reduction)
    var values = List[Float32]()
    var count = 0
    for label in labels.values():
        var active = not _ignored(label, ignore_index)
        count += Int(active)
        values.append(Float32(Int(active)))
    var mask = Tensor.from_typed(
        TypedTensor[.float32](
            values^, labels.shape(), device=labels._buffer.device
        )
    )
    loss = loss * mask
    if reduction == "mean":
        return loss.sum()._scaled(1 / Float32(count))
    return _reduce_loss(loss, reduction)


def binary_crossentropy(
    probabilities: Tensor, targets: Tensor, *, reduction: String = "mean"
) raises -> Tensor:
    var one = _constant([], 1, probabilities._node[].data.buffer.device)
    return _reduce_loss(
        -targets * probabilities.log()
        - (one - targets) * (one - probabilities).log(),
        reduction,
    )


def _softplus(x: Tensor) raises -> Tensor:
    var zeros = _constant(x.shape(), 0, x._node[].data.buffer.device)
    return x.unsqueeze(0).cat(zeros.unsqueeze(0)).logsumexp(0)


def binary_crossentropy_logits(
    logits: Tensor,
    targets: Tensor,
    *,
    reduction: String = "mean",
    pos_weight: Optional[Tensor] = None,
) raises -> Tensor:
    var one = _constant([], 1, logits._node[].data.buffer.device)
    var positive = targets.copy()
    if case .Some(weight) = pos_weight:
        positive = positive * weight
    return _reduce_loss(
        positive * _softplus(-logits) + (one - targets) * _softplus(logits),
        reduction,
    )


def nll_loss[
    idx: DType
](
    log_probs: Tensor,
    labels: TypedTensor[idx],
    *,
    weight: Optional[Tensor] = None,
    ignore_index: Optional[Int] = None,
    reduction: String = "mean",
) raises -> Tensor:
    """Negative log likelihood over class axis 1, optionally class-weighted."""
    comptime assert (
        idx.is_integral() and idx != .bool
    ), "labels must be integers"
    var shape = log_probs.shape()
    var target_shape = labels.shape()
    if len(shape) < 2 or len(shape) - 1 != len(target_shape):
        raise Error("NLL targets must match the non-class axes")
    if shape[0] != target_shape[0]:
        raise Error("NLL targets must match the non-class axes")
    for axis in range(1, len(target_shape)):
        if shape[axis + 1] != target_shape[axis]:
            raise Error("NLL targets must match the non-class axes")
    var picked = log_probs.gather(1, labels.unsqueeze(1)).reshape(
        target_shape.copy()
    )
    var applied_weight: Tensor
    if case .Some(weights) = weight:
        var class_shape: List[Int] = [shape[1]]
        if weights.shape() != class_shape:
            raise Error("NLL requires one weight per class")
        applied_weight = weights.gather(
            0, labels.reshape([_size(target_shape)])
        ).reshape(target_shape.copy())
    else:
        applied_weight = _constant(
            target_shape.copy(), 1, labels._buffer.device
        )
    if case .Some(skip) = ignore_index:
        var mask = List[Float32]()
        for label in labels.values():
            mask.append(Float32(Int(not _ignored(label, skip))))
        applied_weight = applied_weight * Tensor.from_typed(
            TypedTensor[.float32](
                mask^, target_shape^, device=labels._buffer.device
            )
        )
    var loss = -picked * applied_weight
    if reduction == "mean":
        return loss.sum() / applied_weight.sum()
    return _reduce_loss(loss, reduction)

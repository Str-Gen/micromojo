"""Scalar primitives shared by eager typed tensors and the FP32 kernels."""

from std.math import (
    ceil,
    cos,
    exp,
    exp2,
    floor,
    inf,
    isfinite,
    isnan,
    log,
    log2,
    sin,
    sqrt,
    tanh,
    trunc,
)
from std.math.math import _rem_pio2, _sincos_kernel
from std.sys import is_gpu, is_nvidia_gpu, llvm_intrinsic

comptime RECIPROCAL = 14
comptime SQRT = 15
comptime SIN = 16
comptime COS = 17
comptime EXP = 18
comptime EXP2 = 19
comptime LOG = 20
comptime LOG2 = 21
comptime TRUNC = 22
comptime FLOOR = 23
comptime CEIL = 24
comptime ROUND = 25
comptime SIGMOID = 38
comptime TANH = 39


def _float_unary[dtype: DType, //, op: Int](x: Scalar[dtype]) -> Scalar[dtype]:
    comptime assert dtype.is_floating_point()
    # Widen half-precision lanes for the scalar math implementation.
    comptime work = DType.float64 if dtype == DType.float64 else DType.float32
    comptime assert work.is_floating_point()
    var value = x.cast[work]()
    var result: Scalar[work]
    comptime match op:
        case == RECIPROCAL:
            result = 1 / value
        case == SQRT:
            result = sqrt(value)
        case == SIN:
            result = sin(value)
        case == COS:
            comptime if is_nvidia_gpu() and work == DType.float32:
                # The approximate CUDA cosine loses precision near its zeros.
                if not isfinite(value):
                    return cos(value).cast[dtype]()
                var quadrant, hi, lo = _rem_pio2(value)
                var s, c = _sincos_kernel(hi, lo)
                result = -s if quadrant & 1 else c
                if quadrant & 2:
                    result = -result
            else:
                result = cos(value)
        case == EXP | == EXP2:
            comptime if is_gpu():
                # GPU math has its own lowering. Preserve IEEE special values
                # before passing finite inputs to the target implementation.
                if isnan(value) or value == inf[work]():
                    return x
                if value == -inf[work]():
                    return 0
                comptime if op == EXP:
                    result = exp(value)
                else:
                    result = exp2(value)
            else:
                # The stdlib CPU approximations clamp some IEEE inputs.
                comptime intrinsic = "llvm.exp" if op == EXP else "llvm.exp2"
                result = llvm_intrinsic[
                    intrinsic, Scalar[work], has_side_effect=False
                ](value)
        case == TANH:
            result = tanh(value)
        case == SIGMOID:
            var decay = _float_unary[EXP](-abs(value))
            result = (1 if value >= 0 else decay) / (1 + decay)
        case == LOG:
            result = log(value)
        case == LOG2:
            result = log2(value)
        case == TRUNC:
            result = trunc(value)
        case == FLOOR:
            result = floor(value)
        case == CEIL:
            result = ceil(value)
        case == ROUND:
            # Use the upstream tie rule and preserve the sign from ceil/floor.
            var half_integer = trunc(value) * 0.5
            if (value > 0) == (trunc(half_integer) == half_integer):
                result = ceil(value - 0.5)
            else:
                result = floor(value + 0.5)
        case _:
            comptime assert False, "unknown floating-point unary operation"
    return result.cast[dtype]()

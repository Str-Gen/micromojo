"""Lane-wise primitives shared by eager typed tensors and the FP32 kernels."""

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
    return _float_lanes[op, 1](x)


def _float_lanes[
    dtype: DType, //, op: Int, width: Int
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Lane-wise unary math. Special cases are selects, not branches, so a
    vector of lanes runs the same code as one lane and gets the same bits.
    """
    comptime assert dtype.is_floating_point()
    # Widen half-precision lanes for the math implementation.
    comptime work = DType.float64 if dtype == DType.float64 else DType.float32
    comptime assert work.is_floating_point()
    var value = x.cast[work]()
    var result: SIMD[work, width]
    comptime match op:
        case == RECIPROCAL:
            result = 1 / value
        case == SQRT:
            result = sqrt(value)
        case == SIN:
            result = sin(value)
        case == COS:
            comptime if is_nvidia_gpu() and work == DType.float32:
                comptime assert width == 1, "GPU kernels evaluate one lane"
                # The approximate CUDA cosine loses precision near its zeros.
                var lane = rebind[Scalar[work]](value)
                if not isfinite(lane):
                    return cos(value).cast[dtype]()
                var quadrant, hi, lo = _rem_pio2(lane)
                var s, c = _sincos_kernel(hi, lo)
                var cosine = -s if quadrant & 1 else c
                if quadrant & 2:
                    cosine = -cosine
                result = rebind[SIMD[work, width]](cosine)
            else:
                result = cos(value)
        case == EXP | == EXP2:
            comptime if is_gpu():
                # GPU math has its own lowering. Preserve IEEE special values
                # over whatever the target implementation returns for them.
                comptime if op == EXP:
                    result = exp(value)
                else:
                    result = exp2(value)
                var passthrough = isnan(value) | value.eq(inf[work]())
                result = passthrough.select(value, result)
                result = value.eq(-inf[work]()).select(
                    SIMD[work, width](0), result
                )
            else:
                # The stdlib CPU approximations clamp some IEEE inputs.
                comptime intrinsic = "llvm.exp" if op == EXP else "llvm.exp2"
                result = llvm_intrinsic[
                    intrinsic, SIMD[work, width], has_side_effect=False
                ](value)
        case == TANH:
            result = tanh(value)
        case == SIGMOID:
            var decay = _float_lanes[EXP, width](-abs(value))
            result = value.ge(0).select(SIMD[work, width](1), decay) / (
                1 + decay
            )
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
            var even = trunc(half_integer).eq(half_integer)
            result = value.gt(0).eq(even).select(
                ceil(value - 0.5), floor(value + 0.5)
            )
        case _:
            comptime assert False, "unknown floating-point unary operation"
    return result.cast[dtype]()

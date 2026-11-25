"""Promotion and scalar conversion for the concrete CPU dtypes."""

from std.sys import size_of


def _supported(dtype: DType) -> Bool:
    return dtype in (
        DType.bool,
        DType.int8,
        DType.int16,
        DType.int32,
        DType.int64,
        DType.uint8,
        DType.uint16,
        DType.uint32,
        DType.uint64,
        DType.float16,
        DType.bfloat16,
        DType.float32,
        DType.float64,
    )


def _width[dtype: DType]() -> Int:
    return size_of[Scalar[dtype]]()


def promote_dtype[left: DType, right: DType]() -> DType:
    """Return the concrete result of tinygrad's promotion lattice.

    Resolve weak results to the pinned default float (FP32).
    """
    comptime assert _supported(left) and _supported(
        right
    ), "unsupported tensor dtype"
    comptime if left == right or right == DType.bool:
        return left
    elif left == DType.bool:
        return right
    elif left.is_floating_point() and right.is_floating_point():
        # FP16 and BF16 have the same width but only meet at FP32.
        return (
            DType.float64 if left == DType.float64
            or right == DType.float64 else DType.float32
        )
    elif left.is_floating_point():
        return left
    elif right.is_floating_point():
        return right
    elif left.is_signed() == right.is_signed():
        return left if _width[left]() > _width[right]() else right
    elif not left.is_signed():
        return promote_dtype[right, left]()
    else:
        comptime signed_width = _width[left]()
        comptime unsigned_width = _width[right]()
        comptime if signed_width > unsigned_width:
            return left
        elif unsigned_width == 1:
            return DType.int16
        elif unsigned_width == 2:
            return DType.int32
        elif unsigned_width == 4:
            return DType.int64
        else:
            return DType.float32


def _scalar_dtype[tensor: DType, scalar: DType]() -> DType:
    comptime assert _supported(scalar), "unsupported scalar dtype"
    comptime if scalar == DType.bool or tensor.is_floating_point():
        return tensor
    elif scalar.is_floating_point():
        return DType.float32
    elif tensor == DType.bool:
        return DType.int32
    else:
        return tensor


def _cast_value[
    src: DType, //, to: DType
](value: Scalar[src]) raises -> Scalar[to]:
    comptime if src.is_floating_point() and to == DType.bool:
        # Unordered values are truthy in tinygrad's float-to-bool cast.
        return Scalar[.bool](value != 0).cast[to]()
    elif src.is_floating_point() and to.is_integral():
        # Float-to-integer instructions require a representable result.
        # Take an intermediate integer before narrowing to preserve low bits.
        var number = value.cast[DType.float64]()
        if -9223372036854775808.0 <= number < 9223372036854775808.0:
            return number.cast[DType.int64]().cast[to]()
        comptime if not to.is_signed():
            if 9223372036854775808.0 <= number < 18446744073709551616.0:
                return number.cast[DType.uint64]().cast[to]()
        raise Error(
            "floating value is outside the supported integer conversion range"
        )
    else:
        return value.cast[to]()

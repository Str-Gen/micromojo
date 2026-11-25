"""Emit native observations for the tinygrad dtype matrix."""

from std.sys import argv, size_of
from std.testing import assert_equal, assert_raises
from mojograd import GPU, Tensor, TypedTensor, promote_dtype

comptime _DTYPES = (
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


def emit[dtype: DType](name: String, tensor: TypedTensor[dtype]) raises:
    var values = List[String]()
    for value in tensor.values():
        comptime if dtype == DType.bool:
            values.append("true" if Bool(value) else "false")
        elif dtype.is_floating_point():
            values.append(String(value.cast[DType.float64]()))
        else:
            values.append(String(value))
    var device = "GPU" if tensor.is_gpu() else "CPU"
    print(
        t'dtype_matrix.{name}\t{{"shape": {tensor.shape()}, "dtype":'
        t' "{tensor.dtype()}", "device": "{device}", "values":'
        t' [{",".join(values)}]}}'
    )


def check_dtype[src: DType](device: Optional[GPU]) raises:
    var base: List[Scalar[src]] = [0, 1, 1, 0]
    var rhs: List[Scalar[src]] = [1, 0]
    comptime if src != DType.bool:
        base = [0, 1, 2, 3]
        rhs = [1, 2]
    var x = TypedTensor[src](base^, [2, 2], device=device)
    var y = TypedTensor[src](rhs^, [2, 1], device=device)
    var key = String(src)
    emit(key + "_input", x)
    emit(key + "_full", TypedTensor[src].full([2], Int64(3), device=device))
    emit(key + "_zero", TypedTensor[src].zeros([1, 0], device=device))
    emit(key + "_one", TypedTensor[src].ones([], device=device))
    emit(key + "_add", x + y)
    emit(key + "_sub", x - y)
    emit(key + "_mul", x * y)
    emit(key + "_weakint", x.add_scalar(Int64(257)))
    emit(key + "_weakfloat", x.mul_scalar(Float64(1.25)))
    emit(key + "_bool", x.sub_scalar(Scalar[.bool](True), reverse=True))
    comptime if size_of[Scalar[src]]() == 1:
        emit(key + "_bits", x.bitcast[.uint8]())
    elif size_of[Scalar[src]]() == 2:
        emit(key + "_bits", x.bitcast[.uint16]())
    elif size_of[Scalar[src]]() == 4:
        emit(key + "_bits", x.bitcast[.uint32]())
    else:
        emit(key + "_bits", x.bitcast[.uint64]())
    assert_equal(x.shares_storage(x.cast[src]()), True)
    assert_equal(x.shares_storage(x.bitcast[src]()), True)
    comptime for index in range(len(_DTYPES)):
        comptime dst = _DTYPES[index]
        emit(String(t"{src}_cast_{dst}"), x.cast[dst]())
        comptime promoted = promote_dtype[src, dst]()
        print(t'dtype_matrix.{src}_promote_{dst}\t"{promoted}"')


def check_boundaries(device: Optional[GPU]) raises:
    var signed = TypedTensor[.int8]([127, -128, 64, -1], [4], device=device)
    var unsigned = TypedTensor[.uint8]([255, 0, 2, 255], [4], device=device)
    emit("int8_overflow", signed + TypedTensor[.int8].ones([], device=device))
    emit(
        "uint8_overflow", unsigned + TypedTensor[.uint8].ones([], device=device)
    )
    emit("mixed_sign_multiply", signed * unsigned)
    emit("int8_to_uint8", signed.cast[.uint8]())
    emit("uint8_to_int8", unsigned.cast[.int8]())

    var wide_signed = TypedTensor[.int64](
        [Int64.MAX, Int64.MIN], [2], device=device
    )
    var wide_unsigned = TypedTensor[.uint64](
        [UInt64.MAX, 0], [2], device=device
    )
    emit(
        "int64_overflow",
        wide_signed + TypedTensor[.int64].ones([], device=device),
    )
    emit(
        "uint64_underflow",
        wide_unsigned - TypedTensor[.uint64].ones([], device=device),
    )
    emit("int64_to_uint64", wide_signed.cast[.uint64]())
    emit("uint64_to_int64", wide_unsigned.cast[.int64]())
    emit("mixed_int64_uint64", wide_signed + wide_unsigned)
    var half = TypedTensor[.float16]([0.125, 2048], [2], device=device)
    var brain = TypedTensor[.bfloat16]([0.25, 1], [2], device=device)
    emit("mixed_half_brain", half + brain)

    var floats = TypedTensor[.float32](
        [-129.75, -1.25, 0, 127.75, 128, 256], [6], device=device
    )
    emit("float_truncate_signed", floats.cast[.int8]())
    emit("float_truncate_unsigned", floats.cast[.uint8]())
    emit("float_to_bool", floats.cast[.bool]())
    emit(
        "half_rounding",
        TypedTensor[.float32]
        .full([1], Float32(1.0006), device=device)
        .cast[.float16](),
    )
    emit(
        "bfloat_rounding",
        TypedTensor[.float32]
        .full([1], Float32(1.005), device=device)
        .cast[.bfloat16](),
    )
    var half_limit = TypedTensor[.float32](
        [65504, 65520, -65520], [3], device=device
    )
    emit("half_overflow_bits", half_limit.cast[.float16]().bitcast[.uint16]())

    var words = TypedTensor[.int32](
        [16909060, -1, -2147483648, 0], [2, 2], device=device
    )
    var bytes = words.bitcast[.uint8]()
    emit("split_bytes", bytes)
    emit("join_bytes", bytes.bitcast[.int32]())
    emit(
        "scalar_bitcast",
        TypedTensor[.float32].scalar(-0.0, device=device).bitcast[.uint32](),
    )
    emit(
        "bool_literal_bits",
        TypedTensor[.bool]([True, False], [2], device=device).bitcast[.uint8](),
    )
    emit(
        "read_bool_bits",
        TypedTensor[.uint8]([0, 1, 2, 3, 255], [5], device=device).bitcast[
            .bool
        ](),
    )
    emit(
        "empty_bitcast",
        TypedTensor[.int32].zeros([0, 3], device=device).bitcast[.uint8](),
    )
    emit(
        "empty_broadcast",
        TypedTensor[.int16].ones([2, 0, 1], device=device)
        + TypedTensor[.uint8].ones([3], device=device),
    )

    emit("range_stop_only", TypedTensor[.int8].arange(128, device=device))
    emit(
        "range_int8_limits", TypedTensor[.int8].arange(-128, 128, device=device)
    )
    emit("range_up", TypedTensor[.int16].arange(-12, 5, 4, device=device))
    emit("range_down", TypedTensor[.uint32].arange(11, 2, -3, device=device))
    emit("range_empty", TypedTensor[.int32].arange(5, 2, device=device))
    with assert_raises(contains="not representable"):
        _ = TypedTensor[.int8].arange(127, 130, 2, device=device)
    print('dtype_matrix.range_overflow\t"unrepresentable_range"')
    with assert_raises(contains="nonzero"):
        _ = TypedTensor[.int32].arange(0, 1, 0, device=device)
    print('dtype_matrix.zero_step\t"zero_step"')
    with assert_raises(contains="unsupported size in bitcast"):
        _ = TypedTensor[.uint8].ones([0, 3], device=device).bitcast[.int32]()
    print('dtype_matrix.bitcast_bad_width\t"indivisible_row"')
    with assert_raises(contains="scalar bitcast requires equal"):
        _ = TypedTensor[.int32].scalar(1, device=device).bitcast[.uint8]()
    print('dtype_matrix.bitcast_scalar_resize\t"scalar_resize"')

    var scalar = TypedTensor[.uint64].scalar(UInt64.MAX, device=device)
    var singleton = scalar.reshape([1, 1])
    assert_equal(scalar.shares_storage(singleton), True)
    assert_equal(singleton.item(), UInt64.MAX)
    with assert_raises(contains="data length does not match shape"):
        _ = singleton.reshape([0])
    with assert_raises(contains="shape dimensions must be nonnegative"):
        _ = TypedTensor[.int16].zeros([0, -1], device=device)
    with assert_raises(contains="integer conversion range"):
        _ = TypedTensor[.float64].scalar(1e30, device=device).cast[.int64]()

    var view = Tensor.from_typed(
        TypedTensor[.float32]([0, 1, 2, 3], [4], device=device)
    )
    var typed = view.as_typed()
    assert_equal(typed.shares_storage(view.as_typed()), True)
    assert_equal(view.shares_storage(Tensor.from_typed(typed)), True)
    var tracked = Tensor.from_typed(typed, requires_grad=True)
    with assert_raises(contains="requires an untracked tensor"):
        _ = tracked.as_typed()
    emit(
        "cast_fp32_view",
        view.as_strided([2], [2], offset=1).as_typed().cast[.int32](),
    )

    if device:
        with assert_raises(contains="same device"):
            _ = signed + TypedTensor[.uint8].ones([4])


def main() raises:
    var args = argv()
    var device: Optional[GPU] = None
    if len(args) != 2:
        raise Error("usage: run_dtype_matrix <cpu|gpu>")
    match args[1]:
        case "cpu":
            pass
        case "gpu":
            device = GPU()
        case _:
            raise Error("backend must be cpu or gpu")
    comptime for index in range(len(_DTYPES)):
        comptime dtype = _DTYPES[index]
        check_dtype[dtype](device)
    check_boundaries(device)

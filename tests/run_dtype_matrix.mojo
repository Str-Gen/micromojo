"""Emit dtype and pointwise observations for the tinygrad oracle."""

from std.math import inf, isnan, nan
from std.sys import argv, size_of
from std.testing import assert_equal, assert_raises
from mojograd import GPU, Slice, Tensor, TypedTensor, promote_dtype
from replay_support import supports_float64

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


def emit[
    dtype: DType
](
    name: String,
    tensor: TypedTensor[dtype],
    *,
    case_name: String = "dtype_matrix",
) raises:
    var values = List[String]()
    for value in tensor.values():
        comptime if dtype == DType.bool:
            values.append("true" if Bool(value) else "false")
        elif dtype.is_floating_point():
            var number = value.cast[.float64]()
            if isnan(number):
                values.append('"nan"')
            elif number == inf[.float64]():
                values.append('"inf"')
            elif number == -inf[.float64]():
                values.append('"-inf"')
            else:
                values.append(String(number))
        else:
            values.append(String(value))
    var device = "GPU" if tensor.is_gpu() else "CPU"
    print(
        t'{case_name}.{name}\t{{"shape": {tensor.shape()}, "dtype":'
        t' "{tensor.dtype()}", "device": "{device}", "values":'
        t' [{",".join(values)}]}}'
    )


def check_dtype[src: DType](device: Optional[GPU], float64: Bool) raises:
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
        if dst != DType.float64 or float64:
            emit(String(t"{src}_cast_{dst}"), x.cast[dst]())


def check_promotion[src: DType]():
    comptime for index in range(len(_DTYPES)):
        comptime dst = _DTYPES[index]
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
    if supports_float64(device):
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


def elementwise[dtype: DType](name: String, value: TypedTensor[dtype]) raises:
    emit(name, value, case_name="elementwise")


def check_elementwise(device: Optional[GPU]) raises:
    var lhs = TypedTensor[.int8]([-128, -7, 7, 2, 5, -5], [2, 3], device=device)
    var a = lhs.slice([Slice(), Slice(step=-1)]).permute([1, 0])
    var b = TypedTensor[.int16]([-1, 3], [2], device=device)
    var bits = TypedTensor[.uint8]([1, 0], [2], device=device)
    var mask = TypedTensor[.bool]([True, False, True], [3, 1], device=device)
    elementwise("true_div", a / b)
    elementwise("floor_div", a // b)
    elementwise("trunc_div", a.trunc_div(b))
    elementwise("mod", a % b)
    elementwise("fmod", a.fmod(b))
    elementwise(
        "overflow_div", lhs // TypedTensor[.int8].scalar(-1, device=device)
    )
    elementwise(
        "unsigned_div", bits // TypedTensor[.uint8].scalar(1, device=device)
    )
    elementwise("and", a.bitwise_and(bits))
    elementwise("or", a.bitwise_or(bits))
    elementwise("xor", a.bitwise_xor(bits))
    elementwise("not", bits.bitwise_not())
    elementwise("lshift", a.lshift(bits))
    elementwise("rshift", a.rshift(bits))
    elementwise("int_pow", lhs.pow(TypedTensor[.int8].scalar(3, device=device)))
    elementwise("uint_neg", -bits)
    elementwise("int_abs", lhs.abs())
    elementwise("int_sqrt", bits.sqrt())
    elementwise("bool_not", -mask)
    elementwise("bool_and", mask.bitwise_and(bits.cast[.bool]()))
    elementwise("bool_or", mask.bitwise_or(bits.cast[.bool]()))
    elementwise("bool_xor", mask.bitwise_xor(bits.cast[.bool]()))
    elementwise("bool_sign", mask.sign())
    elementwise(
        "bool_div", mask / TypedTensor[.bool].scalar(True, device=device)
    )
    elementwise("where", mask.where(a, bits))
    elementwise("masked_fill", a.masked_fill(mask, b))
    elementwise("eq", a.eq(bits))
    elementwise("ne", a.ne(bits))
    elementwise("lt", a.lt(b))
    elementwise("le", a.le(b))
    elementwise("gt", a.gt(b))
    elementwise("ge", a.ge(b))
    var empty = TypedTensor[.int8].zeros([0, 1, 2], device=device)
    elementwise("empty_select", mask.where(empty, bits))
    elementwise("empty_compare", empty.lt(a))

    var infinity = inf[.float32]()
    var not_a_number = nan[.float32]()
    var x = TypedTensor[.float32](
        [-0.0, 0.0, -infinity, infinity, not_a_number, -2.0, 2.0],
        [7],
        device=device,
    )
    var y = TypedTensor[.float32](
        [0.0, -0.0, -infinity, not_a_number, 1.0, 2.0, not_a_number],
        [7],
        device=device,
    )
    elementwise("special_input", x)
    elementwise("special_div", x / y)
    elementwise("special_mod", x % y)
    elementwise("special_fmod", x.fmod(y))
    elementwise("special_max", x.maximum(y))
    elementwise("special_min", x.minimum(y))
    elementwise("special_eq", x.eq(y))
    elementwise("special_lt", x.lt(y))
    elementwise("special_le", x.le(y))
    elementwise("special_ge", x.ge(y))
    elementwise("special_abs", x.abs())
    elementwise("special_relu", x.relu())
    elementwise("special_invert_truth", x.logical_not())
    elementwise("special_bool_cast", x.cast[.bool]())
    elementwise("special_pow", x.pow(y))
    elementwise("special_finite", x.isfinite())
    elementwise("special_nan", x.isnan())
    elementwise("special_inf", x.isinf())
    elementwise("special_only_negative_inf", x.isinf(detect_positive=False))
    elementwise(
        "special_neither_inf",
        x.isinf(detect_positive=False, detect_negative=False),
    )
    elementwise("special_reciprocal", x.reciprocal())
    elementwise("special_sqrt", x.sqrt())
    elementwise("special_rsqrt", x.rsqrt())
    elementwise("special_sin", x.sin())
    elementwise("special_cos", x.cos())
    elementwise("special_tan", x.tan())
    elementwise("special_exp", x.exp())
    elementwise("special_exp2", x.exp2())
    elementwise("special_log", x.log())
    elementwise("special_log2", x.log2())
    elementwise("special_sign", x.sign())
    elementwise("special_sigmoid", x.sigmoid())
    elementwise("special_tanh", x.tanh())

    var fractions = TypedTensor[.float32](
        [
            -3.5,
            -2.5,
            -0.5,
            -0.25,
            -0.0,
            0.0,
            0.25,
            0.5,
            2.5,
            3.5,
            infinity,
            not_a_number,
        ],
        [12],
        device=device,
    )
    elementwise("rounding_floor", fractions.floor())
    elementwise("rounding_ceil", fractions.ceil())
    elementwise("rounding_trunc", fractions.trunc())
    elementwise("rounding_even", fractions.round())
    elementwise(
        "rounding_floor_div",
        fractions // TypedTensor[.float32].scalar(2, device=device),
    )
    elementwise(
        "rounding_trunc_div",
        fractions.trunc_div(TypedTensor[.float32].scalar(2, device=device)),
    )
    var half = TypedTensor[.float16]([0.125, 1.5], [2, 1], device=device)
    var bf = TypedTensor[.bfloat16]([0.5, 2, 4], [3], device=device)
    elementwise("half_sin", half.sin())
    elementwise("bf_exp", bf.exp())
    elementwise("mixed_float", half / bf)
    if supports_float64(device):
        var double = TypedTensor[.float64]([0.25, 3, 9], [3], device=device)
        elementwise("float_pow", bf.pow(double))
        elementwise("double_log", double.log())
    var exp2_limits = TypedTensor[.float32](
        [-150, -149, -127, 126, 127, 128], [6], device=device
    )
    elementwise("exp2_limits", exp2_limits.exp2().bitcast[.uint32]())

    with assert_raises(contains="incompatible broadcast"):
        _ = a.lt(TypedTensor[.int16].zeros([3], device=device))
    print('elementwise.invalid_shape\t"incompatible_broadcast"')
    with assert_raises(contains="condition must be bool"):
        _ = lhs.where(lhs, lhs)
    print('elementwise.invalid_mask\t"non_boolean_condition"')
    with assert_raises(contains="bitwise operations require"):
        _ = x.bitwise_and(x)
    print('elementwise.invalid_bits\t"floating_bitwise"')
    with assert_raises(contains="shift requires"):
        _ = x.rshift(x)
    print('elementwise.invalid_shift\t"floating_shift"')
    with assert_raises(contains="integer division by zero"):
        _ = lhs.trunc_div(TypedTensor[.int8].scalar(0, device=device))
    with assert_raises(contains="outside the element width"):
        _ = lhs.rshift(TypedTensor[.int8].scalar(-1, device=device))
    with assert_raises(contains="outside the element width"):
        _ = lhs.lshift(TypedTensor[.int8].scalar(8, device=device))
    with assert_raises(contains="negative exponent"):
        _ = lhs.pow(TypedTensor[.int8].scalar(-1, device=device))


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
    if case .Some(gpu) = device:
        print(t"# MAX {gpu.api()} device {gpu.ordinal()}: {gpu.name()}")
    var float64 = supports_float64(device)
    comptime for index in range(len(_DTYPES)):
        comptime dtype = _DTYPES[index]
        if dtype != DType.float64 or float64:
            check_dtype[dtype](device, float64)
        check_promotion[dtype]()
    check_boundaries(device)
    check_elementwise(device)

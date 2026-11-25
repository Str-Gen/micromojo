"""GGML block layouts used by the native GGUF reader."""

from std.memory import bitcast


comptime _NATIVE_TYPES = (
    (0, DType.float32, 4),
    (1, DType.float16, 2),
    (24, DType.int8, 1),
    (25, DType.int16, 2),
    (26, DType.int32, 4),
    (27, DType.int64, 8),
    (28, DType.float64, 8),
    (30, DType.bfloat16, 2),
)


def _quant_format(kind: Int) raises -> Tuple[Int, Int]:
    # Logical values and stored bytes per block.
    match kind:
        case 2:
            return (32, 18)
        case 3:
            return (32, 20)
        case 6:
            return (32, 22)
        case 7:
            return (32, 24)
        case 8:
            return (32, 34)
        case 12:
            return (256, 144)
        case 13:
            return (256, 176)
        case 14:
            return (256, 210)
        case 23:
            return (256, 136)
        case 39:
            return (32, 17)
        case 41:
            return (128, 18)
        case _:
            raise Error(t"unsupported GGML tensor type {kind}")


def _word(bytes: Span[UInt8, _], offset: Int, width: Int) -> UInt64:
    var bits: UInt64 = 0
    for i in reversed(range(width)):
        bits = (bits << 8) | UInt64(bytes[offset + i])
    return bits


def _half(block: Span[UInt8, _], offset: Int) -> Float32:
    return Float32(bitcast[.float16](UInt16(_word(block, offset, 2))))


def _nibble(byte: UInt8, high: Bool) -> Int:
    return Int(byte >> 4) if high else Int(byte & 15)


def _classic(block: Span[UInt8, _], kind: Int, mut values: List[Float32]):
    var scale = _half(block, 0)
    if kind == 8:
        for i in range(32):
            values.append(scale * Float32(Int8(block[2 + i])))
        return
    var affine = kind == 3 or kind == 7
    var offset = 4 if affine else 2
    var minimum = _half(block, 2) if affine else 0
    var high_bits: UInt32 = 0
    if kind == 6 or kind == 7:
        high_bits = UInt32(_word(block, offset, 4))
        offset += 4
    for i in range(32):
        var q = _nibble(block[offset + i % 16], i >= 16)
        if kind == 2:
            values.append(Float32(q - 8) * scale)
        else:
            q += Int((high_bits >> UInt32(i)) & 1) * 16
            # The reference applies the Q5_0 zero point after scaling.
            values.append(
                Float32(q) * scale + (-16 * scale if kind == 6 else minimum)
            )


def _k_block(block: Span[UInt8, _], kind: Int, mut values: List[Float32]):
    if kind == 14:
        var scale = _half(block, 208)
        for lane in range(256):
            var half_block = lane // 128
            var i = lane % 128
            var low = _nibble(block[64 * half_block + i % 64], i >= 64)
            var high = (
                Int(block[128 + 32 * half_block + i % 32]) >> (2 * (i // 32))
            ) & 3
            var subscale = Float32(Int8(block[192 + lane // 16]))
            values.append(scale * Float32(low + 16 * high - 32) * subscale)
        return
    var scale = _half(block, 0)
    var minimum = _half(block, 2)
    var q_offset = 48 if kind == 13 else 16
    for group in range(8):
        var sc = Int(block[4 + group]) & 63
        var mn = Int(block[8 + group]) & 63
        if group >= 4:
            var upper = block[8 + group]
            sc = _nibble(upper, False) | ((Int(block[group]) >> 6) << 4)
            mn = _nibble(upper, True) | ((Int(block[4 + group]) >> 6) << 4)
        for lane in range(32):
            var q = _nibble(
                block[q_offset + (group // 2) * 32 + lane], group % 2 != 0
            )
            if kind == 13:
                q += ((Int(block[16 + lane]) >> group) & 1) * 16
            values.append(
                scale * Float32(sc) * Float32(q) - minimum * Float32(mn)
            )


def _iq4_xs(block: Span[UInt8, _], mut values: List[Float32]):
    var lut: List[Float32] = [
        -127,
        -104,
        -83,
        -65,
        -49,
        -35,
        -22,
        -10,
        1,
        13,
        25,
        38,
        53,
        69,
        89,
        113,
    ]
    var scale = _half(block, 0)
    var high = Int(_word(block, 2, 2))
    for group in range(8):
        var low = _nibble(block[4 + group // 2], group % 2 != 0)
        var subscale = low + 16 * ((high >> (2 * group)) & 3) - 32
        for i in range(32):
            var q = _nibble(block[8 + group * 16 + i % 16], i >= 16)
            values.append(scale * Float32(subscale) * lut[q])


def _mxfp4(block: Span[UInt8, _], mut values: List[Float32]):
    var exponent = UInt32(block[0])
    var scale_bits = (UInt32(0x00200000) << exponent) if exponent < 2 else (
        (exponent - 1) << 23
    )
    var scale = bitcast[.float32](scale_bits)
    var magnitude: List[Float32] = [0, 1, 2, 3, 4, 6, 8, 12]
    for i in range(32):
        var q = _nibble(block[1 + i % 16], i >= 16)
        var value = magnitude[q & 7] * scale
        values.append(value if q < 8 else -value)


def _dequantize(
    bytes: List[UInt8], count: Int, kind: Int
) raises -> List[Float32]:
    var format = _quant_format(kind)
    var values = List[Float32](capacity=count)
    var data = Span(bytes)
    for start in range(0, len(data), format[1]):
        var block = data[start : start + format[1]]
        match kind:
            case 12 | 13 | 14:
                _k_block(block, kind, values)
            case 23:
                _iq4_xs(block, values)
            case 39:
                _mxfp4(block, values)
            case 41:
                var scale = _half(block, 0)
                for i in range(128):
                    var bit = (Int(block[2 + i // 8]) >> (i % 8)) & 1
                    values.append(scale if bit else -scale)
            case _:
                _classic(block, kind, values)
    return values^

"""Keccak-f[1600] and the TINYFS digest over logical bytes."""

comptime _ROUND_CONSTANTS = (
    UInt64(0x0000000000000001),
    UInt64(0x0000000000008082),
    UInt64(0x800000000000808A),
    UInt64(0x8000000080008000),
    UInt64(0x000000000000808B),
    UInt64(0x0000000080000001),
    UInt64(0x8000000080008081),
    UInt64(0x8000000000008009),
    UInt64(0x000000000000008A),
    UInt64(0x0000000000000088),
    UInt64(0x0000000080008009),
    UInt64(0x000000008000000A),
    UInt64(0x000000008000808B),
    UInt64(0x800000000000008B),
    UInt64(0x8000000000008089),
    UInt64(0x8000000000008003),
    UInt64(0x8000000000008002),
    UInt64(0x8000000000000080),
    UInt64(0x000000000000800A),
    UInt64(0x800000008000000A),
    UInt64(0x8000000080008081),
    UInt64(0x8000000000008080),
    UInt64(0x0000000080000001),
    UInt64(0x8000000080008008),
)
comptime _ROTATIONS = (
    0,
    1,
    62,
    28,
    27,
    36,
    44,
    6,
    55,
    20,
    3,
    10,
    43,
    25,
    39,
    41,
    45,
    15,
    21,
    8,
    18,
    2,
    61,
    56,
    14,
)
comptime _CHUNK = 1 << 20
comptime _LEAF = 4096


def _permute(mut lanes: Array[UInt64, 25]):
    var parity = Array[UInt64, 5](fill=0)
    var rotated = Array[UInt64, 25](fill=0)
    comptime for round in range(24):
        comptime for x in range(5):
            parity[x] = (
                lanes[x]
                ^ lanes[x + 5]
                ^ lanes[x + 10]
                ^ lanes[x + 15]
                ^ lanes[x + 20]
            )
        comptime for y in range(5):
            comptime for x in range(5):
                comptime source = x + 5 * y
                comptime target = y + 5 * ((2 * x + 3 * y) % 5)
                comptime shift = _ROTATIONS[source]
                var next_column = parity[(x + 1) % 5]
                var value = (
                    lanes[source]
                    ^ parity[(x + 4) % 5]
                    ^ ((next_column << 1) | (next_column >> 63))
                )
                comptime if shift == 0:
                    rotated[target] = value
                else:
                    rotated[target] = (value << UInt64(shift)) | (
                        value >> UInt64(64 - shift)
                    )
        comptime for y in range(5):
            comptime for x in range(5):
                lanes[x + 5 * y] = rotated[x + 5 * y] ^ (
                    ~rotated[(x + 1) % 5 + 5 * y] & rotated[(x + 2) % 5 + 5 * y]
                )
        lanes[0] ^= _ROUND_CONSTANTS[round]


def _xor_byte(mut lanes: Array[UInt64, 25], index: Int, byte: UInt8):
    lanes[index // 8] ^= UInt64(byte) << UInt64((index % 8) * 8)


def _keccak_bytes(
    bytes: Span[UInt8, _],
    size: Int,
    rate: Int,
    domain: UInt8,
    mut digest: List[UInt8],
):
    """Absorb logical bytes with implicit zero fill up to size."""
    var lanes = Array[UInt64, 25](fill=0)
    var offset = 0
    while size - offset >= rate:
        for i in range(min(rate, len(bytes) - offset)):
            _xor_byte(lanes, i, bytes[offset + i])
        _permute(lanes)
        offset += rate
    for i in range(len(bytes) - offset):
        _xor_byte(lanes, i, bytes[offset + i])
    _xor_byte(lanes, size - offset, domain)
    _xor_byte(lanes, rate - 1, 0x80)
    _permute(lanes)
    for i in range((200 - rate) // 2):
        digest.append(UInt8(lanes[i // 8] >> UInt64((i % 8) * 8)))


def _hash_chunk(bytes: Span[UInt8, _], mut digest: List[UInt8]):
    var leaves = List[UInt8](capacity=_CHUNK // _LEAF * 16)
    for offset in range(0, _CHUNK, _LEAF):
        var start = min(offset, len(bytes))
        var end = min(offset + _LEAF, len(bytes))
        _keccak_bytes(bytes[start:end], _LEAF, 168, 31, leaves)
    _keccak_bytes(Span(leaves), len(leaves), 168, 31, digest)


def _tree_hash(var bytes: List[UInt8]) -> List[UInt8]:
    while len(bytes) > _CHUNK:
        var chunks = (len(bytes) - 1) // _CHUNK + 1
        var next_level = List[UInt8](capacity=chunks * 16)
        var span = Span(bytes)
        for chunk in range(chunks):
            var start = chunk * _CHUNK
            var end = start + min(_CHUNK, len(bytes) - start)
            _hash_chunk(span[start:end], next_level)
        bytes = next_level^
    var digest = List[UInt8](capacity=16)
    _hash_chunk(Span(bytes), digest)
    return digest^

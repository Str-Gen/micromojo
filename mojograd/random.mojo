"""Seeded random sampling and tensor initialization."""

from std.math import ceildiv, cos, inf, isfinite, log, log2, sqrt
from std.sys import size_of

from .layout import _size
from .reduction import _sort_line
from .storage import GPU, _Buffer
from .typed_tensor import TypedTensor


def _threefry(
    key_low: UInt32, key_high: UInt32, low: UInt32, high: UInt32
) -> Tuple[UInt32, UInt32]:
    var keys = (key_low, key_high, key_low ^ key_high ^ UInt32(0x1BD11BDA))
    comptime rotations = (13, 15, 26, 6, 17, 29, 16, 24)
    var x = low + key_low
    var y = high + key_high
    comptime for group in range(5):
        comptime for step in range(4):
            comptime rotation = rotations[(group % 2) * 4 + step]
            x += y
            y = x ^ ((y << UInt32(rotation)) | (y >> UInt32(32 - rotation)))
        x += keys[(group + 1) % 3]
        y += keys[(group + 2) % 3] + UInt32(group + 1)
    return (x, y)


@fieldwise_init
struct _Stream(Copyable):
    var key: UInt32
    var offset: UInt64

    def words(mut self, seed: UInt32, count: Int) -> List[UInt32]:
        var bits = List[UInt32](length=count, fill=0)
        var start = 0
        while start < count:
            var length = min(count - start, Int(UInt32.MAX))
            var offset = self.offset + UInt64(start)
            var key = _threefry(
                self.key, seed, UInt32(offset), UInt32(offset >> 32)
            )
            var half = ceildiv(length, 2)
            for i in range(half):
                var pair = _threefry(
                    key[0], key[1], UInt32(i), UInt32(i + half)
                )
                bits[start + i] = pair[0]
                if i < length - half:
                    bits[start + half + i] = pair[1]
            start += length
        self.offset += UInt64(count)
        return bits^


comptime _FIRST_KEY = UInt32(0x14B81119)
comptime _SECOND_KEY = UInt32(0x764F528D)


@fieldwise_init
struct RNGState(Copyable):
    """Snapshot of the seed, first-use device order and word offsets."""

    var _seed: UInt32
    var _cpu: _Stream
    var _gpu: _Stream

    def _words(self) -> List[UInt64]:
        return [
            UInt64(self._seed),
            UInt64(self._cpu.key),
            self._cpu.offset,
            UInt64(self._gpu.key),
            self._gpu.offset,
        ]

    @staticmethod
    def _from_words(words: List[UInt64]) raises -> Self:
        if len(words) != 5 or words[0] > UInt64(UInt32.MAX):
            raise Error("invalid RNG checkpoint seed or state length")
        var cpu = words[1]
        var gpu = words[3]
        if (
            cpu not in (UInt64(0), UInt64(_FIRST_KEY), UInt64(_SECOND_KEY))
            or gpu not in (UInt64(0), UInt64(_FIRST_KEY), UInt64(_SECOND_KEY))
            or (cpu == 0 and words[2] != 0)
            or (gpu == 0 and words[4] != 0)
            or (cpu != 0 and cpu == gpu)
            or (cpu == 0 and gpu == UInt64(_SECOND_KEY))
            or (gpu == 0 and cpu == UInt64(_SECOND_KEY))
        ):
            raise Error("invalid RNG checkpoint stream state")
        return Self(
            UInt32(words[0]),
            _Stream(UInt32(cpu), words[2]),
            _Stream(UInt32(gpu), words[4]),
        )


def _fan_in(shape: List[Int]) raises -> Int:
    if not shape:
        raise Error("initializer requires at least one axis")
    _ = _size(shape)
    var tail = List[Int](capacity=len(shape) - 1)
    for axis in range(1, len(shape)):
        tail.append(shape[axis])
    return _size(tail)


struct RNG:
    """An explicitly owned seed and independent CPU and default-GPU streams."""

    var _seed: UInt32
    var _cpu: _Stream
    var _gpu: _Stream
    var _default_device: Optional[GPU]

    def __init__(
        out self, seed: Int = 0, *, default_device: Optional[GPU] = None
    ):
        self._seed = UInt32(seed)
        self._cpu = _Stream(0, 0)
        self._gpu = _Stream(0, 0)
        self._default_device = default_device.copy()

    def manual_seed(mut self, seed: Int = 0):
        """Reset both device counters and their first-use order."""
        self._seed = UInt32(seed)
        self._cpu = _Stream(0, 0)
        self._gpu = _Stream(0, 0)

    def snapshot(self) -> RNGState:
        return RNGState(self._seed, self._cpu.copy(), self._gpu.copy())

    def restore(mut self, state: RNGState):
        """Restore stream positions while keeping this generator's device binding.
        """
        self._seed = state._seed
        self._cpu = state._cpu.copy()
        self._gpu = state._gpu.copy()

    def _words(mut self, count: Int, on_gpu: Bool) -> List[UInt32]:
        # Low 32 bits of SHA-256 of the first and second device ordinals,
        # encoded as big-endian uint32, as in tinygrad's device seed derivation.
        if on_gpu:
            if self._gpu.key == 0:
                self._gpu.key = (
                    _FIRST_KEY if self._cpu.key == 0 else _SECOND_KEY
                )
            return self._gpu.words(self._seed, count)
        if self._cpu.key == 0:
            self._cpu.key = _FIRST_KEY if self._gpu.key == 0 else _SECOND_KEY
        return self._cpu.words(self._seed, count)

    def _uniform_values[
        dtype: DType
    ](mut self, count: Int, on_gpu: Bool) raises -> List[Scalar[dtype]]:
        comptime assert (
            dtype == .float16
            or dtype == .bfloat16
            or dtype == .float32
            or dtype == .float64
        ), "rand requires a supported floating dtype"
        _Buffer[dtype]._check_gpu_dtype(on_gpu)
        comptime if dtype == .float64:
            if count > Int.MAX // 2:
                raise Error("random word count exceeds Int")
        comptime bytes_per_element = size_of[Scalar[dtype]]()
        var word_count = count * 2 if bytes_per_element == 8 else (
            count if bytes_per_element == 4 else ceildiv(count, 2)
        )
        var words = self._words(word_count, on_gpu)
        var values = List[Scalar[dtype]](capacity=count)
        for i in range(count):
            # The leading mantissa bits form an exactly representable
            # binary fraction. Packed subwords are read low half first.
            comptime if dtype == .float64:
                var bits = (UInt64(words[2 * i + 1]) << 32) | UInt64(
                    words[2 * i]
                )
                values.append(
                    (Float64(bits >> 12) / 4503599627370496.0).cast[dtype]()
                )
            elif dtype == .float32:
                values.append(
                    (Float32(words[i] >> 9) / 8388608.0).cast[dtype]()
                )
            else:
                comptime mantissa = 10 if dtype == .float16 else 7
                comptime divisor = 1024.0 if dtype == .float16 else 128.0
                var bits = UInt16(words[i // 2] >> UInt32(16 * (i % 2)))
                values.append(
                    (
                        Float32(bits >> UInt16(16 - mantissa))
                        / Float32(divisor)
                    ).cast[dtype]()
                )
        return values^

    def rand[
        dtype: DType = .float32
    ](
        mut self, var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> TypedTensor[dtype]:
        """Draw uniform values over [0, 1) on the requested device."""
        var values = self._uniform_values[dtype](_size(shape), Bool(device))
        return TypedTensor[dtype](values^, shape^, device=device)

    def rand_like[
        dtype: DType, //
    ](mut self, source: TypedTensor[dtype]) raises -> TypedTensor[dtype]:
        return self.rand[dtype](source.shape(), device=source._buffer.device)

    def _normal_values[
        dtype: DType
    ](mut self, count: Int, on_gpu: Bool) raises -> List[Scalar[dtype]]:
        comptime assert (
            dtype == .float16
            or dtype == .bfloat16
            or dtype == .float32
            or dtype == .float64
        ), "normal requires a supported floating dtype"
        _Buffer[dtype]._check_gpu_dtype(on_gpu)
        if count > Int.MAX // 2:
            raise Error("normal sample count exceeds Int")
        var draws = self._uniform_values[.float32](2 * count, on_gpu)
        var values = List[Scalar[dtype]](capacity=count)
        for i in range(count):
            var angle = Float32(6.283185307179586) * draws[i]
            var radius = sqrt(-2 * log(1 - draws[count + i]))
            values.append((cos(angle) * radius).cast[dtype]())
        return values^

    def normal[
        dtype: DType = .float32
    ](
        mut self,
        var shape: List[Int],
        mean: Float64 = 0,
        std: Float64 = 1,
        *,
        device: Optional[GPU] = None,
    ) raises -> TypedTensor[dtype]:
        """Draw Box–Muller samples with the given mean and standard deviation.
        """
        if not (std >= 0):
            raise Error("normal requires a nonnegative standard deviation")
        var values = self._normal_values[dtype](_size(shape), Bool(device))
        for i in range(len(values)):
            values[i] = values[i] * std.cast[dtype]() + mean.cast[dtype]()
        return TypedTensor[dtype](values^, shape^, device=device)

    def randn[
        dtype: DType = .float32
    ](
        mut self, var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> TypedTensor[dtype]:
        var values = self._normal_values[dtype](_size(shape), Bool(device))
        return TypedTensor[dtype](values^, shape^, device=device)

    def randn_like[
        dtype: DType, //
    ](mut self, source: TypedTensor[dtype]) raises -> TypedTensor[dtype]:
        return self.randn[dtype](source.shape(), device=source._buffer.device)

    def uniform(
        mut self,
        var shape: List[Int],
        low: Float64 = 0,
        high: Float64 = 1,
        *,
        device: Optional[GPU] = None,
    ) raises -> TypedTensor[.float32]:
        if not (low < high):
            raise Error("uniform requires low < high")
        var values = self._uniform_values[.float32](_size(shape), Bool(device))
        var span = Float32(high - low)
        for i in range(len(values)):
            values[i] = values[i] * span + Float32(low)
        return TypedTensor[.float32](values^, shape^, device=device)

    def randint(
        mut self,
        var shape: List[Int],
        low: Int32 = 0,
        high: Int32 = 10,
        *,
        device: Optional[GPU] = None,
    ) raises -> TypedTensor[.int32]:
        if low >= high:
            raise Error("randint requires low < high")
        var draws = self._uniform_values[.float32](_size(shape), Bool(device))
        var span = Float32(Int64(high) - Int64(low))
        var values = List[Int32](capacity=len(draws))
        for draw in draws:
            # Upstream truncates the scaled draw before adding the lower bound.
            values.append(Int32(Int64(draw * span) + Int64(low)))
        return TypedTensor[.int32](values^, shape^, device=device)

    def scaled_uniform(
        mut self, var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> TypedTensor[.float32]:
        var count = _size(shape)
        if count == 0:
            raise Error("scaled_uniform requires a nonempty shape")
        var values = self._uniform_values[.float32](count, Bool(device))
        var scale = Float32(1 / sqrt(Float64(count)))
        for i in range(count):
            values[i] = (2 * values[i] - 1) * scale
        return TypedTensor[.float32](values^, shape^, device=device)

    def glorot_uniform(
        mut self, var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> TypedTensor[.float32]:
        var fan_in = _fan_in(shape)
        var fans = Float64(shape[0]) + Float64(fan_in)
        if fans == 0:
            raise Error("glorot_uniform requires positive combined fan")
        var bound = sqrt(6 / fans)
        return self.uniform(shape^, -bound, bound, device=device)

    def kaiming_uniform(
        mut self,
        var shape: List[Int],
        a: Float64 = 0.01,
        *,
        device: Optional[GPU] = None,
    ) raises -> TypedTensor[.float32]:
        var fan_in = _fan_in(shape)
        if fan_in == 0:
            raise Error("kaiming_uniform requires positive fan-in")
        var bound = sqrt(6 / (1 + a * a) / Float64(fan_in))
        return self.uniform(shape^, -bound, bound, device=device)

    def kaiming_normal(
        mut self,
        var shape: List[Int],
        a: Float64 = 0.01,
        *,
        device: Optional[GPU] = None,
    ) raises -> TypedTensor[.float32]:
        var fan_in = _fan_in(shape)
        if fan_in == 0:
            raise Error("kaiming_normal requires positive fan-in")
        var std = sqrt(2 / (1 + a * a) / Float64(fan_in))
        return self.normal(shape^, std=std, device=device)

    def randperm(
        mut self, count: Int, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[.int32]:
        if count > Int(Int32.MAX) + 1:
            raise Error("permutation indices exceed int32")
        var draws = self._uniform_values[.float32](_size([count]), Bool(device))
        var order = _sort_line(draws, 0, 1, count, False)
        var indices = List[Int32](capacity=count)
        for index in order:
            indices.append(Int32(index))
        return TypedTensor[.int32](indices^, [count], device=device)

    def multinomial(
        mut self,
        weights: TypedTensor[.float32],
        num_samples: Int = 1,
        *,
        replacement: Bool = False,
    ) raises -> TypedTensor[.int32]:
        """Draw category indices independently for each row of weights."""
        var shape = weights.shape()
        var rank = len(shape)
        if rank < 1 or rank > 2 or num_samples <= 0:
            raise Error(
                "multinomial requires rank one or two and positive sample count"
            )
        var columns = shape[rank - 1]
        if columns == 0 or columns > Int(Int32.MAX):
            raise Error(
                "multinomial requires an int32-sized nonempty population"
            )
        if not replacement and num_samples > columns:
            raise Error("sample count exceeds population without replacement")
        var rows = 1 if rank == 1 else shape[0]
        var count = _size([rows, num_samples])
        var with_replacement = replacement or num_samples == 1
        var cdf = weights.values()
        for row in range(rows):
            var start = row * columns
            var total: Float32 = 0
            for col in range(columns):
                var weight = cdf[start + col]
                if not isfinite(weight) or weight < 0:
                    raise Error(
                        "multinomial requires finite nonnegative weights"
                    )
                total += weight
                if with_replacement:
                    cdf[start + col] = total
            if not isfinite(total) or total == 0:
                raise Error("multinomial requires a finite positive row sum")
            if with_replacement:
                for col in range(columns):
                    cdf[start + col] /= total

        var device = weights._buffer.device.copy()
        var result: List[Int32]
        if with_replacement:
            var draws = self._uniform_values[.float32](
                count, Bool(self._default_device)
            )
            result = _replacement_draws(cdf, draws, rows, columns, num_samples)
        else:
            var draws = self._uniform_values[.float32](len(cdf), Bool(device))
            for i in range(len(cdf)):
                cdf[i] = (
                    log2(draws[i]) / cdf[i] if cdf[i] > 0 else -inf[.float32]()
                )
            result = List[Int32](capacity=count)
            for row in range(rows):
                var order = _sort_line(cdf, row * columns, 1, columns, True)
                for i in range(num_samples):
                    result.append(Int32(order[i]))
        if rank == 1:
            return TypedTensor[.int32](result^, [num_samples], device=device)
        return TypedTensor[.int32](result^, [rows, num_samples], device=device)


def _replacement_draws(
    cdf: List[Float32],
    draws: List[Float32],
    rows: Int,
    columns: Int,
    num_samples: Int,
) -> List[Int32]:
    var result = List[Int32](capacity=len(draws))
    for row in range(rows):
        var start = row * columns
        for sample in range(num_samples):
            # Uniform draws are laid out sample-major, and output is row-major.
            var draw = draws[sample * rows + row]
            var lo = 0
            var hi = columns
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if draw < cdf[start + mid]:
                    hi = mid
                else:
                    lo = mid + 1
            result.append(Int32(lo))
    return result^

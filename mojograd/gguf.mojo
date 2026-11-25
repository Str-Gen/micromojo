"""Native little-endian GGUF v2/v3 archive and lazy tensor materialization."""

from std.io import FileHandle
from std.math import align_up
from std.memory import bitcast

from ._ggml import _NATIVE_TYPES, _dequantize, _quant_format, _word
from .layout import _size
from .reduction import _sort_line
from .safetensors import _decode, _file_size, _read_at
from .storage import GPU
from .typed_tensor import TypedTensor


@fieldwise_init
struct GGUFScalar(Copyable):
    var kind: Int
    var _bits: UInt64
    var _text: String

    def unsigned(self) raises -> UInt64:
        if self.kind not in (0, 2, 4, 10):
            raise Error("expected unsigned GGUF metadata")
        return self._bits

    def integer(self) raises -> Int:
        match self.kind:
            case 1:
                return Int(Int8(self._bits))
            case 3:
                return Int(Int16(self._bits))
            case 5:
                return Int(Int32(self._bits))
            case 11:
                return Int(Int64(self._bits))
        var value = self.unsigned()
        if value > UInt64(Int.MAX):
            raise Error("GGUF metadata exceeds Int")
        return Int(value)

    def number(self) raises -> Float64:
        if self.kind == 6:
            return Float64(bitcast[.float32](UInt32(self._bits)))
        if self.kind == 12:
            return bitcast[.float64](self._bits)
        raise Error("expected floating GGUF metadata")

    def boolean(self) raises -> Bool:
        if self.kind != 7:
            raise Error("expected boolean GGUF metadata")
        return self._bits != 0

    def text(self) raises -> String:
        if self.kind != 8:
            raise Error("expected text GGUF metadata")
        return self._text.copy()


@fieldwise_init
struct _Metadata(Copyable):
    var kind: Int
    var element_kind: Int
    var values: List[GGUFScalar]


@fieldwise_init
struct _GGUFEntry(Copyable):
    var shape: List[Int]
    var kind: Int
    var dtype: DType
    var offset: Int
    var length: Int
    var part: Int


def _scalar_width(kind: Int) raises -> Int:
    match kind:
        case 0 | 1 | 7:
            return 1
        case 2 | 3:
            return 2
        case 4 | 5 | 6:
            return 4
        case 8 | 10 | 11 | 12:
            return 8
        case _:
            raise Error(t"unsupported GGUF metadata type {kind}")


@fieldwise_init
struct _GGUFReader(Movable):
    var file: FileHandle
    var size: Int
    var pos: Int

    def take_file(deinit self) -> FileHandle:
        return self.file^

    def take(mut self, count: Int) raises -> List[UInt8]:
        if count < 0 or count > self.size - self.pos:
            raise Error("truncated GGUF header")
        var bytes = self.file.read_bytes(count)
        if len(bytes) != count:
            raise Error("truncated GGUF header")
        self.pos += count
        return bytes^

    def uint(mut self, width: Int) raises -> UInt64:
        var bytes = self.take(width)
        return _word(Span(bytes), 0, width)

    def bounded(mut self, width: Int, limit: Int) raises -> Int:
        var value = self.uint(width)
        if value > UInt64(limit):
            raise Error("GGUF header length or count exceeds its bounds")
        return Int(value)

    def text(mut self) raises -> String:
        var length = self.bounded(8, self.size)
        var bytes = self.take(length)
        return String(from_utf8=Span(bytes))

    def scalar(mut self, kind: Int) raises -> GGUFScalar:
        if kind == 8:
            return GGUFScalar(kind, 0, self.text())
        var bits = self.uint(_scalar_width(kind))
        return GGUFScalar(kind, bits, "")

    def metadata(mut self) raises -> _Metadata:
        var kind = Int(self.uint(4))
        if kind != 9:
            return _Metadata(kind, kind, [self.scalar(kind)])
        var element_kind = Int(self.uint(4))
        var width = _scalar_width(element_kind)
        var count = self.bounded(8, self.size // width)
        if count > (self.size - self.pos) // width:
            raise Error("truncated GGUF metadata array")
        var values = List[GGUFScalar](capacity=count)
        for _ in range(count):
            values.append(self.scalar(element_kind))
        return _Metadata(kind, element_kind, values^)

    def entry(mut self, part: Int) raises -> _GGUFEntry:
        var rank = self.bounded(4, 4)
        if rank == 0:
            raise Error("GGUF tensors must have at least one dimension")
        var shape = List[Int](length=rank, fill=0)
        for i in reversed(range(rank)):
            shape[i] = self.bounded(8, Int.MAX)
        var kind = Int(self.uint(4))
        var offset = self.bounded(8, self.size)
        var count = _size(shape)
        comptime for item in range(len(_NATIVE_TYPES)):
            comptime native = _NATIVE_TYPES[item]
            if kind == native[0]:
                if count > self.size // native[2]:
                    raise Error("GGUF tensor exceeds its file")
                return _GGUFEntry(
                    shape^, kind, native[1], offset, count * native[2], part
                )
        var block = _quant_format(kind)
        if (
            shape[rank - 1] % block[0]
            or count // block[0] > self.size // block[1]
        ):
            raise Error("invalid GGML quantized tensor dimensions")
        var dtype = DType.float16 if kind == 41 else DType.float32
        return _GGUFEntry(
            shape^, kind, dtype, offset, (count // block[0]) * block[1], part
        )


def _metadata_int(
    metadata: Dict[String, _Metadata], key: String, fallback: Int
) raises -> Int:
    if key not in metadata:
        return fallback
    ref value = metadata[key]
    if value.kind == 9:
        raise Error(t"expected scalar GGUF metadata for {key}")
    return value.values[0].integer()


def _read_part(
    path: String,
    mut files: List[FileHandle],
    mut entries: Dict[String, _GGUFEntry],
) raises -> Dict[String, _Metadata]:
    var file = open(path, "r")
    var size = _file_size(file)
    _ = file.seek(0)
    var reader = _GGUFReader(file^, size, 0)
    if reader.uint(4) != 0x46554747 or reader.uint(4) not in (
        UInt64(2),
        UInt64(3),
    ):
        raise Error("expected little-endian GGUF version 2 or 3")
    var tensor_count = reader.bounded(8, size // 32)
    var metadata_count = reader.bounded(8, size // 13)
    var metadata = Dict[String, _Metadata]()
    for _ in range(metadata_count):
        var key = reader.text()
        if key in metadata:
            raise Error(t"duplicate GGUF metadata key {key}")
        metadata[key^] = reader.metadata()
    if tensor_count > (size - reader.pos) // 32:
        raise Error("truncated GGUF tensor directory")
    var names = List[String](capacity=tensor_count)
    for _ in range(tensor_count):
        var name = reader.text()
        if name in entries:
            raise Error(t"duplicate GGUF tensor name {name}")
        entries[name.copy()] = reader.entry(len(files))
        names.append(name^)
    var alignment = _metadata_int(metadata, "general.alignment", 32)
    if (
        alignment <= 0
        or alignment & (alignment - 1)
        or reader.pos > Int.MAX - (alignment - 1)
    ):
        raise Error("invalid GGUF alignment")
    var start = align_up(reader.pos, alignment)
    if start > size and tensor_count > 0:
        raise Error("truncated GGUF data section")
    var offsets = List[Int64](capacity=tensor_count)
    for name in names:
        ref entry = entries[name]
        if (
            entry.offset > size - start
            or entry.length > size - start - entry.offset
        ):
            raise Error(t"GGUF tensor {name} is outside its file")
        entry.offset += start
        offsets.append(Int64(entry.offset))
    var end = start
    for index in _sort_line(offsets, 0, 1, len(offsets), False):
        ref entry = entries[names[index]]
        if entry.length == 0:
            continue
        if entry.offset < end:
            raise Error("overlapping GGUF tensor ranges")
        end = entry.offset + entry.length
    files.append(reader^.take_file())
    return metadata^


def _split_number(number: Int) -> String:
    var digits = String(number)
    return String("0") * (5 - digits.byte_length()) + digits


struct GGUFArchive(Movable):
    """Index a standalone or numbered GGUF archive and read tensors on demand.
    """

    var _files: List[FileHandle]
    var _entries: Dict[String, _GGUFEntry]
    var _metadata: Dict[String, _Metadata]

    def __init__(out self, path: String) raises:
        var files = List[FileHandle]()
        var entries = Dict[String, _GGUFEntry]()
        var metadata = _read_part(path, files, entries)
        var count = _metadata_int(metadata, "split.count", 1)
        if (
            count < 1
            or count > 99999
            or _metadata_int(metadata, "split.no", 0) != 0
        ):
            raise Error("open a GGUF archive at its first split")
        if count > 1:
            var suffix = "-00001-of-" + _split_number(count) + ".gguf"
            if not path.endswith(suffix):
                raise Error(t"first GGUF split name must end in {suffix}")
            var prefix = String(path.removesuffix(suffix))
            for part in range(2, count + 1):
                var part_path = (
                    prefix
                    + "-"
                    + _split_number(part)
                    + "-of-"
                    + _split_number(count)
                    + ".gguf"
                )
                var extra = _read_part(part_path, files, entries)
                if (
                    _metadata_int(extra, "split.count", count) != count
                    or _metadata_int(extra, "split.no", part - 1) != part - 1
                ):
                    raise Error("inconsistent GGUF split metadata")
        self._files = files^
        self._entries = entries^
        self._metadata = metadata^

    def names(self) -> List[String]:
        var names = List[String](capacity=len(self._entries))
        for name in self._entries:
            names.append(name)
        return names^

    def contains(self, name: String) -> Bool:
        return name in self._entries

    def has_metadata(self, key: String) -> Bool:
        return key in self._metadata

    def scalar(self, key: String) raises -> GGUFScalar:
        ref value = self._metadata[key]
        if value.kind == 9:
            raise Error(t"expected scalar GGUF metadata for {key}")
        return value.values[0].copy()

    def array(self, key: String) raises -> List[GGUFScalar]:
        _ = self.array_element_type(key)
        return self._metadata[key].values.copy()

    def array_length(self, key: String) raises -> Int:
        _ = self.array_element_type(key)
        return len(self._metadata[key].values)

    def array_element_type(self, key: String) raises -> Int:
        ref value = self._metadata[key]
        if value.kind != 9:
            raise Error(t"expected GGUF array metadata for {key}")
        return value.element_kind

    def shape(self, name: String) raises -> List[Int]:
        return self._entries[name].shape.copy()

    def dtype(self, name: String) raises -> DType:
        return self._entries[name].dtype

    def ggml_type(self, name: String) raises -> Int:
        return self._entries[name].kind

    def load[
        dtype: DType
    ](
        mut self, name: String, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[dtype]:
        """Materialize a tensor in the dtype produced by the GGML encoding."""
        ref entry = self._entries[name]
        if entry.dtype != dtype:
            raise Error(t"GGUF tensor dtype mismatch for {name}")
        var bytes = _read_at(
            self._files[entry.part], entry.offset, entry.length
        )
        comptime for item in range(len(_NATIVE_TYPES)):
            comptime native = _NATIVE_TYPES[item]
            if entry.kind == native[0]:
                return _decode[dtype](bytes^, entry.shape, device)
        comptime if dtype == .float32 or dtype == .float16:
            var values = _dequantize(bytes, _size(entry.shape), entry.kind)
            var data = TypedTensor[.float32](values^, entry.shape.copy())
            return data.cast[dtype]().to(device)
        raise Error("quantized GGUF tensor requires a floating output")

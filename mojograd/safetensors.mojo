"""Native safetensors interchange and read-only raw file tensors."""

from std.collections import Dict
from std.ffi import external_call
from std.io import FileHandle
from std.os import SEEK_END, unlink

from ._safe_header import _HeaderReader, _json_quote
from .dtype import _supported, _width
from .layout import _size
from .storage import GPU
from .typed_tensor import TypedTensor


def _read_at(
    mut file: FileHandle, offset: Int, count: Int
) raises -> List[UInt8]:
    if count == 0:
        return []
    _ = file.seek(offset)
    var bytes = file.read_bytes(count)
    if len(bytes) != count:
        raise Error("truncated tensor file")
    return bytes^


def _file_size(mut file: FileHandle) raises -> Int:
    var size = file.seek(0, SEEK_END)
    if size > UInt64(Int.MAX):
        raise Error("tensor file size exceeds Int")
    return Int(size)


def _decode[
    dtype: DType
](
    var bytes: List[UInt8], shape: List[Int], device: Optional[GPU]
) raises -> TypedTensor[dtype]:
    var length = len(bytes)
    var flat = TypedTensor[.uint8](bytes^, [length]).bitcast[dtype]()
    if device:
        return TypedTensor[dtype](flat.values(), shape.copy(), device=device)
    return flat.reshape(shape.copy())


struct FileTensor[dtype: DType](Movable):
    """Read-only, contiguous little-endian tensor region with lazy readback."""

    var _file: FileHandle
    var _offset: Int
    var _length: Int
    var _shape: List[Int]

    def __init__(
        out self, path: String, var shape: List[Int], *, offset: Int = 0
    ) raises:
        comptime assert _supported(Self.dtype), "unsupported file tensor dtype"
        var file = open(path, "r")
        var size = _file_size(file)
        var count = _size(shape)
        if (
            offset < 0
            or offset > size
            or count > (size - offset) // _width[Self.dtype]()
        ):
            raise Error("tensor region is outside the file")
        self._file = file^
        self._offset = offset
        self._length = count * _width[Self.dtype]()
        self._shape = shape^

    def materialize(
        mut self, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[Self.dtype]:
        """Read this region into an independent CPU or GPU tensor."""
        return _decode[Self.dtype](
            _read_at(self._file, self._offset, self._length),
            self._shape,
            device,
        )


comptime _TYPES = (
    (DType.bool, "BOOL"),
    (DType.int8, "I8"),
    (DType.uint8, "U8"),
    (DType.int16, "I16"),
    (DType.uint16, "U16"),
    (DType.int32, "I32"),
    (DType.uint32, "U32"),
    (DType.int64, "I64"),
    (DType.uint64, "U64"),
    (DType.float16, "F16"),
    (DType.bfloat16, "BF16"),
    (DType.float32, "F32"),
    (DType.float64, "F64"),
)


@fieldwise_init
struct _Entry(Copyable):
    var dtype: DType
    var shape: List[Int]
    var start: Int
    var end: Int


def _entry(mut json: _HeaderReader, payload: Int) raises -> _Entry:
    json.expect(123)
    var tag: Optional[String] = None
    var shape: Optional[List[Int]] = None
    var offsets: Optional[List[Int]] = None
    while True:
        var field = json.string()
        json.expect(58)
        if field == "dtype" and not tag:
            tag = json.string()
        elif field == "shape" and not shape:
            shape = json.integers()
        elif field == "data_offsets" and not offsets:
            offsets = json.integers()
        else:
            raise Error("unknown or duplicate safetensors tensor field")
        if json.take(125):
            break
        json.expect(44)
    if not tag or not shape or not offsets:
        raise Error("missing safetensors tensor field")
    ref bounds = offsets.value()
    if len(bounds) != 2 or bounds[0] > bounds[1] or bounds[1] > payload:
        raise Error("invalid safetensors tensor offsets")
    var count = _size(shape.value())
    comptime for index in range(len(_TYPES)):
        comptime pair = _TYPES[index]
        if tag.value() == pair[1]:
            comptime width = _width[pair[0]]()
            var span = bounds[1] - bounds[0]
            if span % width != 0 or span // width != count:
                raise Error("safetensors shape and byte count disagree")
            return _Entry(pair[0], shape.value().copy(), bounds[0], bounds[1])
    raise Error(t"unsupported safetensors dtype {tag.value()}")


def _validate_payload(entries: Dict[String, _Entry], length: Int) raises:
    var ends = Dict[Int, Int]()
    for item in entries.items():
        ref entry = item.value
        if entry.start != entry.end:
            if entry.start in ends:
                raise Error("overlapping safetensors tensor ranges")
            ends[entry.start] = entry.end
    var boundary = 0
    var visited = 0
    while boundary in ends:
        boundary = ends[boundary]
        visited += 1
    if boundary != length or visited != len(ends):
        raise Error("safetensors payload has gaps or overlaps")
    for item in entries.items():
        ref entry = item.value
        if (
            entry.start == entry.end
            and entry.start != length
            and entry.start not in ends
        ):
            raise Error("empty safetensors tensor is off a payload boundary")


struct SafeArchive(Movable):
    """Open a safetensors file and validate its header before reading any payload.
    """

    var _file: FileHandle
    var _entries: Dict[String, _Entry]
    var _metadata: Dict[String, String]
    var _data_start: Int

    def __init__(out self, path: String) raises:
        var file = open(path, "r")
        var size = _file_size(file)
        var prefix = _read_at(file, 0, 8)
        var header_size: UInt64 = 0
        for byte in reversed(prefix):
            header_size = (header_size << 8) | UInt64(byte)
        if (
            header_size < 2
            or header_size > 100_000_000
            or header_size > UInt64(size - 8)
        ):
            raise Error("invalid safetensors header length")
        var data_start = 8 + Int(header_size)
        var header = _read_at(file, 8, Int(header_size))
        if header[0] != 123:
            raise Error("safetensors header must start with an object")
        var json = _HeaderReader(header^, 0)
        var entries = Dict[String, _Entry]()
        var metadata: Optional[Dict[String, String]] = None
        json.expect(123)
        if not json.take(125):
            while True:
                var name = json.string()
                json.expect(58)
                if name == "__metadata__":
                    if metadata:
                        raise Error("duplicate safetensors metadata")
                    metadata = json.metadata()
                else:
                    if name in entries:
                        raise Error("duplicate safetensors tensor name")
                    entries[name^] = _entry(json, size - data_start)
                if json.take(125):
                    break
                json.expect(44)
        _ = json.peek()
        if json.cursor != len(json.data):
            raise Error("trailing data in safetensors header")
        _validate_payload(entries, size - data_start)
        self._file = file^
        self._entries = entries^
        self._metadata = (metadata^).or_else(Dict[String, String]())
        self._data_start = data_start

    def names(self) -> List[String]:
        var names = List[String](capacity=len(self._entries))
        for name in self._entries:
            names.append(name)
        return names^

    def metadata(self) -> Dict[String, String]:
        return self._metadata.copy()

    def contains(self, name: String) -> Bool:
        return name in self._entries

    def dtype(self, name: String) raises -> DType:
        return self._entries[name].dtype

    def shape(self, name: String) raises -> List[Int]:
        return self._entries[name].shape.copy()

    def load[
        dtype: DType
    ](
        mut self, name: String, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[dtype]:
        """Materialize one named tensor, requiring an exact dtype match."""
        ref entry = self._entries[name]
        if entry.dtype != dtype:
            raise Error(t"safetensors dtype mismatch for {name}")
        return _decode[dtype](
            _read_at(
                self._file,
                self._data_start + entry.start,
                entry.end - entry.start,
            ),
            entry.shape,
            device,
        )


@fieldwise_init
struct _SavedTensor(Copyable):
    var descriptor: String
    var bytes: List[UInt8]


struct SafeWriter(Movable):
    """Collect logical tensor values and write a safetensors file."""

    var _entries: List[_SavedTensor]
    var _names: Dict[String, Bool]
    var _size: Int

    def __init__(out self):
        self._entries = []
        self._names = Dict[String, Bool]()
        self._size = 0

    def add[
        dtype: DType, //
    ](mut self, name: String, source: TypedTensor[dtype]) raises:
        if name == "__metadata__" or name in self._names:
            raise Error(t"reserved or duplicate safetensors tensor name {name}")
        var shape = source.shape()
        var count = _size(shape)
        if count > (Int.MAX - self._size) // _width[dtype]():
            raise Error("safetensors payload exceeds Int")
        var dims = List[String](capacity=len(shape))
        for dim in shape:
            dims.append(String(dim))
        # Read in logical order before flattening, including noncontiguous views.
        var flat = TypedTensor[dtype](source.values(), [count])
        var bytes = flat.bitcast[.uint8]().values()
        var end = self._size + len(bytes)
        var tag = String()
        comptime for index in range(len(_TYPES)):
            comptime pair = _TYPES[index]
            comptime if pair[0] == dtype:
                tag = String(pair[1])
        var descriptor = String(
            t'{_json_quote(name)}:{{"dtype":"{tag}","shape":[{",".join(dims)}],'
            t'"data_offsets":[{self._size},{end}]}}'
        )
        self._entries.append(_SavedTensor(descriptor^, bytes^))
        self._names[name] = True
        self._size = end

    def save(
        self, var path: String, *, metadata: Dict[String, String] = {}
    ) raises:
        var members = List[String](capacity=len(self._entries) + 1)
        if metadata:
            var pairs = List[String](capacity=len(metadata))
            for item in metadata.items():
                pairs.append(
                    String(t"{_json_quote(item.key)}:{_json_quote(item.value)}")
                )
            members.append(String(t'"__metadata__":{{{",".join(pairs)}}}'))
        for entry in self._entries:
            members.append(entry.descriptor)
        var header = String(t'{{{",".join(members)}}}')
        while len(header.as_bytes()) % 8:
            header += " "
        var size = len(header.as_bytes())
        if size > 100_000_000:
            raise Error("safetensors header exceeds the supported size")
        var prefix = List[UInt8](capacity=8)
        for i in range(8):
            prefix.append(UInt8(UInt64(size) >> UInt64(8 * i)))
        var temporary = _temporary_directory(path)
        var pending = temporary + "/archive"
        try:
            var file = open(pending, "w")
            file.write_bytes(prefix)
            file.write_bytes(header.as_bytes())
            for entry in self._entries:
                file.write_bytes(entry.bytes)
            file.close()
            var status = external_call["rename", Int32](
                pending.as_c_string_span().ptr(), path.as_c_string_span().ptr()
            )
            if status != 0:
                raise Error(t"unable to replace safetensors file {path}")
        except error:
            try:
                unlink(pending)
            except:
                pass
            _ = external_call["rmdir", Int32](
                temporary.as_c_string_span().ptr()
            )
            raise error
        _ = external_call["rmdir", Int32](temporary.as_c_string_span().ptr())


def _temporary_directory(path: String) raises -> String:
    # Put the temporary file alongside its destination so rename is atomic.
    var source = path.as_bytes()
    var parent_end = 0
    for i in range(len(source)):
        if source[i] == 0:
            raise Error("safetensors output path contains a null byte")
        if source[i] == 47:
            parent_end = i + 1
    var template = List[UInt8]()
    template.extend(source[0:parent_end])
    template.extend(String(".mojograd-save.XXXXXX").as_bytes())
    template.append(0)
    var result = external_call["mkdtemp", UInt](template.unsafe_ptr())
    if result == 0:
        raise Error(t"unable to create a temporary checkpoint alongside {path}")
    return String(from_utf8=Span(template)[0 : len(template) - 1])

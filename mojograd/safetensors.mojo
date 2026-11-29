"""Safetensors interchange backed by the `safetensors-mojo` package.

`SafeArchive` and `SafeWriter` keep mojograd's tensor-level API while the
`safetensors` package (modular-community `safetensors-mojo`) owns header
parsing, validation and atomic writes. `FileTensor` reads raw regions of any
file and does not depend on the format.
"""

from std.collections import Dict
from std.io import FileHandle
from std.os import SEEK_END

from safetensors import (
    SafeDType,
    SafeTensorData,
    SafeTensorMetadata,
    SafeTensorReader,
    open_safetensors,
    save_safetensors,
)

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
    (DType.bool, SafeDType.BOOL),
    (DType.int8, SafeDType.I8),
    (DType.uint8, SafeDType.U8),
    (DType.int16, SafeDType.I16),
    (DType.uint16, SafeDType.U16),
    (DType.int32, SafeDType.I32),
    (DType.uint32, SafeDType.U32),
    (DType.int64, SafeDType.I64),
    (DType.uint64, SafeDType.U64),
    (DType.float16, SafeDType.F16),
    (DType.bfloat16, SafeDType.BF16),
    (DType.float32, SafeDType.F32),
    (DType.float64, SafeDType.F64),
)


def _runtime_dtype(tag: SafeDType) raises -> DType:
    comptime for index in range(len(_TYPES)):
        comptime pair = _TYPES[index]
        if tag == pair[1]:
            return pair[0]
    raise Error(t"unsupported safetensors dtype {tag}")


def _wire_dtype(dtype: DType) raises -> SafeDType:
    comptime for index in range(len(_TYPES)):
        comptime pair = _TYPES[index]
        if dtype == pair[0]:
            return pair[1]
    raise Error(t"dtype {dtype} has no safetensors encoding")


def _shape(dims: List[UInt64]) raises -> List[Int]:
    var shape = List[Int](capacity=len(dims))
    for dim in dims:
        if dim > UInt64(Int.MAX):
            raise Error("safetensors dimension exceeds Int")
        shape.append(Int(dim))
    return shape^


struct SafeArchive(Movable):
    """A validated safetensors file opened for random-access tensor reads.

    Opening reads and checks only the header, in the package's strict mode:
    canonical boundary whitespace, a closed descriptor schema and complete,
    non-overlapping payload coverage. Tensor bytes are read on `load`.
    """

    var _reader: SafeTensorReader
    var _metadata: SafeTensorMetadata

    def __init__(out self, path: String) raises:
        try:
            self._reader = open_safetensors(path, strict=True)
        except error:
            raise Error(t"invalid safetensors file {path}: {error}")
        self._metadata = self._reader.metadata()
        # Reject archives that mojograd cannot represent up front.
        for name in self._metadata.names():
            _ = _runtime_dtype(self._info_dtype(name))

    def _info_dtype(self, name: String) raises -> SafeDType:
        try:
            return self._metadata.info(name).dtype
        except error:
            raise Error(t"safetensors archive has no tensor {name}: {error}")

    def names(self) -> List[String]:
        return self._metadata.names()

    def metadata(self) -> Dict[String, String]:
        return self._metadata.user_metadata()

    def contains(self, name: String) -> Bool:
        return self._metadata.contains(name)

    def dtype(self, name: String) raises -> DType:
        return _runtime_dtype(self._info_dtype(name))

    def shape(self, name: String) raises -> List[Int]:
        var dims: List[UInt64]
        try:
            dims = self._metadata.info(name).shape.copy()
        except error:
            raise Error(t"safetensors archive has no tensor {name}: {error}")
        return _shape(dims)

    def load[
        dtype: DType
    ](
        mut self, name: String, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[dtype]:
        """Materialize one named tensor, requiring an exact dtype match."""
        if self.dtype(name) != dtype:
            raise Error(t"safetensors dtype mismatch for {name}")
        var bytes: List[UInt8]
        try:
            bytes = self._reader.load_tensor(name)
        except error:
            raise Error(t"unable to read safetensors tensor {name}: {error}")
        return _decode[dtype](bytes^, self.shape(name), device)


struct SafeWriter(Movable):
    """Collect logical tensor values and write one safetensors file atomically.
    """

    var _tensors: List[SafeTensorData]
    var _names: Dict[String, Bool]

    def __init__(out self):
        self._tensors = []
        self._names = Dict[String, Bool]()

    def add[
        dtype: DType, //
    ](mut self, name: String, source: TypedTensor[dtype]) raises:
        if name == "__metadata__" or name in self._names:
            raise Error(t"reserved or duplicate safetensors tensor name {name}")
        var shape = source.shape()
        var dims = List[UInt64](capacity=len(shape))
        for dim in shape:
            dims.append(UInt64(dim))
        # Read in logical order before flattening, including noncontiguous views.
        var flat = TypedTensor[dtype](source.values(), [_size(shape)])
        var bytes = flat.bitcast[.uint8]().values()
        self._tensors.append(
            SafeTensorData(name, _wire_dtype(dtype), dims^, bytes^)
        )
        self._names[name] = True

    def save(
        self, var path: String, *, metadata: Dict[String, String] = {}
    ) raises:
        """Validate the full layout, then atomically replace `path`."""
        try:
            save_safetensors(path, self._tensors, metadata)
        except error:
            raise Error(t"unable to write safetensors file {path}: {error}")

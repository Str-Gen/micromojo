"""Shared memory-mapped storage for contiguous raw tensor regions."""

from std.ffi import external_call
from std.memory import ArcPointer, unsafe_memcpy
from std.os import SEEK_END, unlink
from std.sys.info import CompilationTarget

from .dtype import _supported, _width
from .layout import _Layout, _shrink, _size
from .safetensors import _decode
from .storage import GPU
from .typed_tensor import TypedTensor, _bitcast_shape


@fieldwise_init
struct _DiskFile:
    var handle: UInt

    def __deinit__(deinit self):
        _ = external_call["fclose", Int32](self.handle)


@fieldwise_init
struct _DiskMapping:
    var address: UInt
    var length: Int
    var prefix: Int
    var writable: Bool

    def __deinit__(deinit self):
        if self.length != 0:
            _ = external_call["munmap", Int32](self.address, self.length)


def _map_file(
    var path: String,
    offset: Int,
    byte_count: Int,
    writable: Bool,
    *,
    create: Bool,
) raises -> ArcPointer[_DiskMapping]:
    comptime assert (
        CompilationTarget.is_linux() or CompilationTarget.is_macos()
    ), "disk tensors require Linux or macOS"
    var mode = String("wb+" if create else ("rb+" if writable else "rb"))
    var handle = external_call["fopen", UInt](
        path.as_c_string_span().ptr(), mode.as_c_string_span().ptr()
    )
    if handle == 0:
        raise Error(t"unable to open disk tensor file {path}")
    var file = _DiskFile(handle)
    var fd = external_call["fileno", Int32](file.handle)
    if create:
        if external_call["ftruncate", Int32](fd, Int64(byte_count)) != 0:
            raise Error(t"unable to size disk tensor file {path}")
    else:
        var size = Int(
            external_call["lseek", Int64](fd, Int64(0), Int32(SEEK_END))
        )
        if size < offset or byte_count > size - offset:
            raise Error("tensor region is outside the file")
    if byte_count == 0:
        _ = file
        return ArcPointer(_DiskMapping(0, 0, 0, writable))

    # mmap's file offset must be page-aligned. Keep the leading bytes in the
    # mapping and give the tensor view its own byte offset.
    var page_size = Int(external_call["getpagesize", Int32]())
    var prefix = offset % page_size
    var length = prefix + byte_count
    comptime PROT_READ = Int32(1)
    comptime PROT_WRITE = Int32(2)
    comptime MAP_SHARED = Int32(1)
    var protection = PROT_READ | (PROT_WRITE if writable else Int32(0))
    var address = external_call["mmap", UInt](
        UInt(0), length, protection, MAP_SHARED, fd, Int64(offset - prefix)
    )
    _ = file
    if address == UInt.MAX:
        raise Error(t"unable to map disk tensor file {path}")
    return ArcPointer(_DiskMapping(address, length, prefix, writable))


def _disk_bytes[dtype: DType](shape: List[Int], offset: Int) raises -> Int:
    comptime assert _supported(dtype), "unsupported disk tensor dtype"
    comptime width = _width[dtype]()
    var size = _size(shape)
    if offset < 0 or size > (Int.MAX - offset) // width:
        raise Error("disk tensor byte range exceeds Int")
    return size * width


struct DiskTensor[element: DType](Copyable):
    """Contiguous little-endian views into a shared POSIX file mapping.

    Keep the file size fixed while mapped. Synchronize concurrent writers
    externally. Materialization snapshots the logical bytes into a tensor.
    """

    var _mapping: ArcPointer[_DiskMapping]
    var _shape: List[Int]
    var _start: Int
    var _length: Int

    def __init__(
        out self,
        path: String,
        var shape: List[Int],
        *,
        offset: Int = 0,
        writable: Bool = False,
    ) raises:
        """Open a bounded byte range of an existing file."""
        if 0 in path.as_bytes():
            raise Error("disk tensor path contains a null byte")
        var length = _disk_bytes[Self.element](shape, offset)
        var mapping = _map_file(
            path.copy(), offset, length, writable, create=False
        )
        var start = mapping[].prefix
        self = Self(mapping^, shape^, length, start=start)

    def __init__(
        out self,
        var mapping: ArcPointer[_DiskMapping],
        var shape: List[Int],
        length: Int,
        *,
        start: Int,
    ):
        self._start = start
        self._length = length
        self._shape = shape^
        self._mapping = mapping^

    @staticmethod
    def create(var path: String, var shape: List[Int]) raises -> Self:
        """Allocate a zero-filled file and fail if the destination exists."""
        var length = _disk_bytes[Self.element](shape, 0)
        var temporary = _temporary_directory(path)
        var pending = temporary + "/disk"
        var mapping: ArcPointer[_DiskMapping]
        try:
            mapping = _map_file(pending.copy(), 0, length, True, create=True)
            # Publish atomically without replacing an existing file.
            if (
                external_call["link", Int32](
                    pending.as_c_string_span().ptr(),
                    path.as_c_string_span().ptr(),
                )
                != 0
            ):
                raise Error(t"unable to publish disk tensor file {path}")
        except error:
            _remove_pending(pending, temporary.copy())
            raise error
        _remove_pending(pending, temporary.copy())
        return Self(mapping^, shape^, length, start=0)

    def shape(self) -> List[Int]:
        return self._shape.copy()

    def dtype(self) -> DType:
        return Self.element

    def shares_storage[
        other_dtype: DType
    ](self, other: DiskTensor[other_dtype]) -> Bool:
        return Pointer(to=self._mapping[]) == Pointer(to=other._mapping[])

    def reshape(self, var shape: List[Int]) raises -> Self:
        """Change the logical shape while retaining the mapped byte range."""
        var layout = _Layout(
            self.shape(), self._length // _width[Self.element]()
        )
        var reshaped = layout.reshaped(shape^)
        return Self(
            self._mapping.copy(),
            reshaped.shape.copy(),
            self._length,
            start=self._start,
        )

    def shrink(self, bounds: List[Tuple[Int, Int]]) raises -> Self:
        """Create a shared subview if the chosen region is contiguous."""
        comptime width = _width[Self.element]()
        var layout = _Layout(self.shape(), self._length // width)
        var region = _shrink(layout, bounds)
        if not region.forward.contiguous():
            raise Error("disk tensor subviews must be contiguous")
        return Self(
            self._mapping.copy(),
            region.forward.shape.copy(),
            region.forward.size * width,
            start=self._start + region.forward.offset * width,
        )

    def bitcast[to: DType](self) raises -> DiskTensor[to]:
        """Reinterpret the mapped bytes, rescaling the last axis if needed."""
        comptime assert _supported(to), "unsupported disk tensor dtype"
        var shape = _bitcast_shape[_width[Self.element](), _width[to]()](
            self.shape()
        )
        return DiskTensor[to](
            self._mapping.copy(),
            shape^,
            self._length,
            start=self._start,
        )

    def materialize(
        self, *, device: Optional[GPU] = None
    ) raises -> TypedTensor[Self.element]:
        """Copy logical values to independent CPU or GPU storage."""
        var bytes = List[UInt8](length=self._length, fill=0)
        if self._length > 0:
            unsafe_memcpy(
                dest=bytes.unsafe_ptr(), src=self._pointer(), count=self._length
            )
        return _decode[Self.element](bytes^, self._shape, device)

    def assign(self, source: TypedTensor[Self.element]) raises:
        """Copy a same-shape CPU or GPU tensor into this mapped region."""
        if not self._mapping[].writable:
            raise Error("disk tensor is read-only")
        if source.shape() != self._shape:
            raise Error("disk tensor assignment requires equal shapes")
        if self._length > 0:
            # Stage the entire logical source before touching the mapping.
            var values = source.values()
            unsafe_memcpy(
                dest=self._pointer(),
                src=values.unsafe_ptr().unsafe_bitcast[UInt8](),
                count=self._length,
            )

    def synchronize(self) raises:
        """Flush a writable mapping, including writes through its views."""
        ref mapping = self._mapping[]
        if mapping.length != 0 and mapping.writable:
            comptime MS_SYNC = Int32(16 if CompilationTarget.is_macos() else 4)
            if (
                external_call["msync", Int32](
                    mapping.address, mapping.length, MS_SYNC
                )
                != 0
            ):
                raise Error("unable to synchronize disk tensor")

    def _pointer(self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return MutPointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=Int(self._mapping[].address) + self._start
        )


def _remove_pending(pending: String, var directory: String):
    try:
        unlink(pending)
    except:
        pass
    _ = external_call["rmdir", Int32](directory.as_c_string_span().ptr())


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
        raise Error(t"unable to create a temporary directory alongside {path}")
    return String(from_utf8=Span(template)[0 : len(template) - 1])

"""Offline parsers for uncompressed MNIST/Fashion-MNIST and CIFAR-10 files."""

from .layout import _size
from .storage import GPU
from .typed_tensor import TypedTensor

comptime ImageBatch = Tuple[TypedTensor[.uint8], TypedTensor[.uint8]]
comptime Dataset = Tuple[ImageBatch, ImageBatch]


def _read_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as file:
        return file.read_bytes()


def _idx_u32(data: List[UInt8], offset: Int) -> Int:
    var value = 0
    for byte in range(offset, offset + 4):
        value = (value << 8) | Int(data[byte])
    return value


def decode_idx(
    images: List[UInt8], labels: List[UInt8], *, device: Optional[GPU] = None
) raises -> ImageBatch:
    """Decode one IDX image/label pair into NCHW images and rank-one labels."""
    if len(images) < 16 or len(labels) < 8:
        raise Error("truncated IDX header")
    if _idx_u32(images, 0) != 2051 or _idx_u32(labels, 0) != 2049:
        raise Error("IDX batch requires uint8 image and label files")
    var count = _idx_u32(images, 4)
    var rows = _idx_u32(images, 8)
    var cols = _idx_u32(images, 12)
    var shape: List[Int] = [count, 1, rows, cols]
    if (
        rows == 0
        or cols == 0
        or count != _idx_u32(labels, 4)
        or len(images) - 16 != _size(shape)
        or len(labels) - 8 != count
    ):
        raise Error("IDX image and label counts or payload sizes do not match")
    var pixels = List[UInt8](capacity=len(images) - 16)
    for i in range(16, len(images)):
        pixels.append(images[i])
    var targets = List[UInt8](capacity=count)
    for i in range(8, len(labels)):
        targets.append(labels[i])
    return (
        TypedTensor[.uint8](pixels^, shape^, device=device),
        TypedTensor[.uint8](targets^, [count], device=device),
    )


def mnist(directory: String, *, device: Optional[GPU] = None) raises -> Dataset:
    """Read the train and test IDX files from an extracted dataset directory."""
    return (
        decode_idx(
            _read_bytes(directory + "/train-images-idx3-ubyte"),
            _read_bytes(directory + "/train-labels-idx1-ubyte"),
            device=device,
        ),
        decode_idx(
            _read_bytes(directory + "/t10k-images-idx3-ubyte"),
            _read_bytes(directory + "/t10k-labels-idx1-ubyte"),
            device=device,
        ),
    )


comptime _CIFAR_IMAGE_BYTES = 3 * 32 * 32
comptime _CIFAR_RECORD_BYTES = _CIFAR_IMAGE_BYTES + 1


def _append_cifar(
    data: List[UInt8], mut pixels: List[UInt8], mut labels: List[UInt8]
) raises:
    if len(data) % _CIFAR_RECORD_BYTES:
        raise Error("truncated CIFAR-10 record")
    for start in range(0, len(data), _CIFAR_RECORD_BYTES):
        labels.append(data[start])
        for i in range(start + 1, start + _CIFAR_RECORD_BYTES):
            pixels.append(data[i])


def _cifar_batch(
    var pixels: List[UInt8], var labels: List[UInt8], device: Optional[GPU]
) raises -> ImageBatch:
    var count = len(labels)
    return (
        TypedTensor[.uint8](pixels^, [count, 3, 32, 32], device=device),
        TypedTensor[.uint8](labels^, [count], device=device),
    )


def decode_cifar(
    data: List[UInt8], *, device: Optional[GPU] = None
) raises -> ImageBatch:
    """Decode a CIFAR-10 batch of planar label/RGB records."""
    var pixels = List[UInt8]()
    var labels = List[UInt8]()
    _append_cifar(data, pixels, labels)
    return _cifar_batch(pixels^, labels^, device)


def cifar(directory: String, *, device: Optional[GPU] = None) raises -> Dataset:
    """Read the five training batches and test batch from a CIFAR-10 directory.
    """
    var pixels = List[UInt8]()
    var labels = List[UInt8]()
    for batch in range(1, 6):
        _append_cifar(
            _read_bytes(directory + "/data_batch_" + String(batch) + ".bin"),
            pixels,
            labels,
        )
    return (
        _cifar_batch(pixels^, labels^, device),
        decode_cifar(_read_bytes(directory + "/test_batch.bin"), device=device),
    )

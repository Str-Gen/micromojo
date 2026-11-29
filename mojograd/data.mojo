"""Device-resident datasets and minibatch loading for the training loop.

A dataset is uploaded once. Each minibatch is one row gather on the dataset's
device, so a GPU step moves only the batch's row indices across PCIe.
"""

from std.memory import ArcPointer

from .datasets import ImageBatch
from .layout import _Layout, _size
from .random import RNG
from .storage import GPU, _Array, _Buffer
from .tensor import Tensor
from .typed_tensor import TypedTensor

comptime Batch = Tuple[Tensor, TypedTensor[.int32]]


struct ArrayDataset(Copyable):
    """Dense FP32 features `[count, *sample_shape]` with INT32 class labels.

    Copies share the uploaded storage.
    """

    var _features: _Buffer[.float32]
    var _labels: _Buffer[.int32]
    var sample_shape: List[Int]
    var count: Int

    def __init__(
        out self,
        var features: List[Float32],
        var labels: List[Int32],
        var sample_shape: List[Int],
        *,
        device: Optional[GPU] = None,
    ) raises:
        var width = _size(sample_shape)
        var count = len(labels)
        if width <= 0 or len(features) != count * width:
            raise Error("feature count does not match labels and sample shape")
        if case .Some(gpu) = device:
            self._features = _Buffer[.float32].upload(gpu, features)
            self._labels = _Buffer[.int32].upload(gpu, labels)
        else:
            self._features = _Buffer[.float32](features^)
            self._labels = _Buffer[.int32](labels^)
        self.sample_shape = sample_shape^
        self.count = count

    @staticmethod
    def from_images(
        images: ImageBatch,
        *,
        mean: Float32 = 0,
        std: Float32 = 1,
        limit: Int = -1,
        flatten: Bool = False,
        device: Optional[GPU] = None,
    ) raises -> Self:
        """Normalize `uint8` NCHW images as `(x / 255 - mean) / std`."""
        var shape = images[0].shape()
        var labels = images[1].values()
        var count = len(labels) if limit < 0 else min(limit, len(labels))
        var width = _size(shape) // max(shape[0], 1)
        var pixels = images[0].values()
        var features = List[Float32](capacity=count * width)
        for i in range(count * width):
            features.append((Float32(pixels[i]) / 255 - mean) / std)
        var targets = List[Int32](capacity=count)
        for i in range(count):
            targets.append(Int32(labels[i]))
        var sample: List[Int]
        if flatten:
            sample = [width]
        else:
            sample = List[Int]()
            for axis in range(1, len(shape)):
                sample.append(shape[axis])
        return Self(features^, targets^, sample^, device=device)

    def device(self) -> Optional[GPU]:
        return self._features.device.copy()

    def width(self) raises -> Int:
        return _size(self.sample_shape)

    def batch(self, rows: List[Int]) raises -> Batch:
        """Gather `rows` into an untracked feature tensor and label tensor."""
        var features = self._features.gather_rows(rows, self.width())
        var labels = self._labels.gather_rows(rows, 1)
        var shape: List[Int] = [len(rows)]
        shape.extend(self.sample_shape.copy())
        return (
            Tensor(_Array(features^), shape^, False),
            TypedTensor[.int32](labels^, _Layout([len(rows)], len(rows))),
        )


struct DataLoader(Copyable, Sized):
    """Iterate fixed-size minibatches of an `ArrayDataset`.

    Epoch `e` uses the permutation drawn from `RNG(seed + e)`, so a resumed run
    sees exactly the batches an uninterrupted run would.
    """

    var dataset: ArrayDataset
    var batch_size: Int
    var shuffle: Bool
    var drop_last: Bool
    var seed: Int
    var _order: List[Int]
    var _epoch: Int

    def __init__(
        out self,
        dataset: ArrayDataset,
        batch_size: Int,
        *,
        shuffle: Bool = True,
        drop_last: Bool = True,
        seed: Int = 0,
    ) raises:
        if batch_size <= 0:
            raise Error("batch size must be positive")
        if drop_last and dataset.count < batch_size:
            raise Error("dataset is smaller than one full batch")
        self.dataset = dataset.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._order = []
        self._epoch = -1

    def __len__(self) -> Int:
        if self.drop_last:
            return self.dataset.count // self.batch_size
        return (self.dataset.count + self.batch_size - 1) // self.batch_size

    def set_epoch(mut self, epoch: Int) raises:
        if epoch == self._epoch:
            return
        self._epoch = epoch
        self._order = List[Int](capacity=self.dataset.count)
        if self.shuffle:
            var rng = RNG(self.seed + epoch)
            for value in rng.randperm(self.dataset.count).values():
                self._order.append(Int(value))
        else:
            for i in range(self.dataset.count):
                self._order.append(i)

    def batch(mut self, epoch: Int, index: Int) raises -> Batch:
        """Return batch `index` of `epoch`."""
        self.set_epoch(epoch)
        var start = index * self.batch_size
        var stop = min(start + self.batch_size, self.dataset.count)
        if index < 0 or start >= stop:
            raise Error("batch index out of range")
        var rows = List[Int](capacity=stop - start)
        for i in range(start, stop):
            rows.append(self._order[i])
        return self.dataset.batch(rows)

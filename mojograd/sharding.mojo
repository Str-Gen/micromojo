"""Single-axis FP32 sharding and differentiable eager collectives."""

from .layout import _axis, _size
from .storage import GPU
from .tensor import Tensor


def all_reduce_sum(values: List[Tensor]) raises -> List[Tensor]:
    """Sum equal-shaped rank-local values and return a replica on each rank.

    The reduction is ordered by the input list and runs on the first rank.
    Every input and output replica participates in the eager gradient graph.
    """
    if not values:
        raise Error("all-reduce requires at least one rank")
    var shape = values[0].shape()
    for value in values:
        if value.shape() != shape:
            raise Error("all-reduce requires equal shapes on all ranks")
    var result = values[0].copy()
    var root = result.device()
    for i in range(1, len(values)):
        result = result + values[i].to(root)
    var replicas = List[Tensor](capacity=len(values))
    for value in values:
        var replica = result.to(value.device())
        # Logical ranks can share one stream (including CPU). In that case
        # to() is a no-op, so copy to give each replica its own storage.
        replicas.append(
            replica.clone() if replica.is_same(result) else replica^
        )
    return replicas^


struct ShardedTensor(Copyable):
    """A logical tensor assembled from ordered, single-axis FP32 shards."""

    var _parts: List[Tensor]
    var _shape: List[Int]
    var _axis: Int

    def __init__(out self, var parts: List[Tensor], axis: Int) raises:
        if not parts:
            raise Error("sharding requires at least one rank")
        var shape = parts[0].shape()
        var dim = _axis(axis, len(shape))
        shape[dim] = 0
        for part in parts:
            var local = part.shape()
            if len(local) != len(shape):
                raise Error("shard ranks must match")
            for i in range(len(local)):
                if i != dim and local[i] != shape[i]:
                    raise Error("shard shapes must match off the shard axis")
            if local[dim] > Int.MAX - shape[dim]:
                raise Error("shard extent exceeds Int")
            shape[dim] += local[dim]
        _ = _size(shape)
        self._parts = parts^
        self._shape = shape^
        self._axis = dim

    @staticmethod
    def split(
        source: Tensor,
        devices: List[Optional[GPU]],
        axis: Int,
    ) raises -> Self:
        """Split a divisible axis into equal parts in device order."""
        if not devices:
            raise Error("sharding requires at least one rank")
        var shape = source.shape()
        var dim = _axis(axis, len(shape))
        var count = len(devices)
        if shape[dim] % count != 0:
            raise Error("uneven sharding requires explicit sizes")
        var sizes = List[Int](length=count, fill=shape[dim] // count)
        return Self.split(source, devices, dim, sizes)

    @staticmethod
    def split(
        source: Tensor,
        devices: List[Optional[GPU]],
        axis: Int,
        sizes: List[Int],
    ) raises -> Self:
        """Split with one nonnegative size per rank.

        A shard on the source stream is a view. A shard on another stream
        owns a copy. Both forms preserve the gradient edge to the source.
        """
        if not devices:
            raise Error("sharding requires at least one rank")
        var dim = _axis(axis, len(source.shape()))
        var count = len(devices)
        if len(sizes) != count:
            raise Error("specify one shard size per rank")
        var parts = source.split(sizes, dim)
        for i in range(count):
            parts[i] = parts[i].to(devices[i])
        return Self(parts^, dim)

    def shape(self) -> List[Int]:
        return self._shape.copy()

    def axis(self) -> Int:
        return self._axis

    def shards(self) -> List[Tensor]:
        """Return handles to the existing local tensors in rank order."""
        return self._parts.copy()

    def gather(self, device: Optional[GPU] = None) raises -> Tensor:
        """Concatenate the logical tensor on the requested device."""
        var result = self._parts[0].to(device)
        for i in range(1, len(self._parts)):
            result = result.cat(self._parts[i].to(device), self._axis)
        return result^

    def left_matmul(self, left: Tensor) raises -> Self:
        """Multiply a rank-two left operand by these column-sharded weights."""
        var shape = left.shape()
        if len(self._shape) != 2 or self._axis != 1 or len(shape) != 2:
            raise Error(
                "left_matmul requires rank-two inputs and column shards"
            )
        if shape[1] != self._shape[0]:
            raise Error("matmul inner dimensions must match")
        var inputs = List[Tensor](capacity=len(self._parts))
        for part in self._parts:
            inputs.append(left.to(part.device()))
        var outputs = List[Tensor](capacity=len(self._parts))
        for i in range(len(self._parts)):
            outputs.append(inputs[i] @ self._parts[i])
        return Self(outputs^, 1)

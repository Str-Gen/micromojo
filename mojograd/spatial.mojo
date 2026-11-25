"""Logical coordinates shared by spatial tensor operators."""

from .indexing import _Selection
from .layout import _Layout, _pad, _size


def _spatial_args(
    values: List[Int], rank: Int, default: Int
) raises -> List[Int]:
    if not values:
        return List[Int](length=rank, fill=default)
    if len(values) == 1:
        return List[Int](length=rank, fill=values[0])
    if len(values) != rank:
        raise Error("expected one value or one value per spatial axis")
    return values.copy()


def _spatial_pads(
    padding: List[Int], rank: Int
) raises -> List[Tuple[Int, Int]]:
    var pads = List[Tuple[Int, Int]](capacity=rank)
    if rank > 0 and len(padding) == rank * 2:
        for axis in reversed(range(rank)):
            pads.append((padding[2 * axis], padding[2 * axis + 1]))
    else:
        for value in _spatial_args(padding, rank, 0):
            pads.append((value, value))
    return pads^


def _spatial_add(left: Int, right: Int) raises -> Int:
    if (right > 0 and left > Int.MAX - right) or (
        right < 0 and left < Int.MIN - right
    ):
        raise Error("spatial dimension exceeds Int")
    return left + right


def _kernel_extent(kernel: Int, dilation: Int) raises -> Int:
    if kernel <= 0 or dilation <= 0:
        raise Error("kernel and dilation must be positive")
    return _spatial_add(_size([kernel - 1, dilation]), 1)


struct _Windows:
    var output: List[Int]
    var kernel_size: Int
    var plane_size: Int
    var positions: List[Int]
    var padded_counts: List[Int]
    var valid_counts: List[Int]

    def __init__(
        out self,
        spatial: List[Int],
        kernel: List[Int],
        stride: List[Int],
        dilation: List[Int],
        padding: List[Int],
        ceil_mode: Bool = False,
    ) raises:
        var rank = len(kernel)
        if rank == 0 or rank != len(spatial):
            raise Error("window kernel requires one size per spatial axis")
        var steps = _spatial_args(stride, rank, 1) if stride else kernel.copy()
        var spacing = _spatial_args(dilation, rank, 1)
        var regular_pads = _spatial_pads(padding, rank)
        var plane_size = _size(spatial)
        var layout = _Layout(spatial.copy(), plane_size)
        var regular_padding = _pad(layout, regular_pads, False)
        ref regular = regular_padding[1].forward.shape
        var pads = regular_pads.copy()
        var output = List[Int](capacity=rank)
        for axis in range(rank):
            var step = steps[axis]
            if step <= 0:
                raise Error("window stride must be positive")
            var extent = _kernel_extent(kernel[axis], spacing[axis])
            var available = regular[axis] - extent
            if ceil_mode:
                # Extend the last partial window, then drop starts in the
                # trailing padded region as the reference does.
                var remainder = available % step
                var round_up = (step - remainder) % step
                var last = _spatial_add(available, round_up)
                var (before, after) = pads[axis]
                var last_input = _spatial_add(spatial[axis], before) - 1
                var adjusted = min(last, last_input)
                pads[axis] = (before, _spatial_add(after, adjusted - available))
                available = adjusted
            if available < 0:
                raise Error("kernel size exceeds padded input size")
            output.append(available // step + 1)

        var effective_padding = _pad(layout, pads, False)
        ref padded = effective_padding[1].forward
        var count = _size(output)
        var taps = _size(kernel)
        var positions = List[Int](capacity=_size([count, taps]))
        var padded_counts = List[Int](capacity=count)
        var valid_counts = List[Int](capacity=count)
        for window in range(count):
            var regular_count = 0
            var valid_count = 0
            for tap in range(taps):
                var out_index = window
                var tap_index = tap
                var index = 0
                var pitch = 1
                var within_regular = True
                for axis in reversed(range(rank)):
                    var (outer, start) = divmod(out_index, output[axis])
                    var (filter_index, offset) = divmod(tap_index, kernel[axis])
                    var coordinate = (
                        start * steps[axis] + offset * spacing[axis]
                    )
                    within_regular = (
                        within_regular and coordinate < regular[axis]
                    )
                    index += coordinate * pitch
                    pitch *= padded.shape[axis]
                    out_index = outer
                    tap_index = filter_index
                var position = padded.position(index)
                positions.append(position)
                regular_count += Int(within_regular)
                valid_count += Int(position >= 0)
            padded_counts.append(regular_count)
            valid_counts.append(valid_count)
        self.output = output^
        self.kernel_size = taps
        self.plane_size = plane_size
        self.positions = positions^
        self.padded_counts = padded_counts^
        self.valid_counts = valid_counts^

    def selection(self, prefix: List[Int]) raises -> _Selection:
        var shape = prefix.copy()
        shape.extend(self.output.copy())
        shape.append(self.kernel_size)
        var positions = List[Int](capacity=_size(shape))
        var offset = 0
        for _ in range(_size(prefix)):
            for position in self.positions:
                positions.append(-1 if position < 0 else offset + position)
            offset += self.plane_size
        return _Selection(shape^, positions^)


def _resize_selection(
    shape: List[Int], axis: Int, coordinates: List[Int]
) raises -> _Selection:
    var input_size = shape[axis]
    var output_shape = shape.copy()
    output_shape[axis] = len(coordinates)
    var count = _size(output_shape)
    var positions = List[Int](capacity=count)
    if count:
        var inner = _size(List[Int](shape[axis + 1 :]))
        for outer in range(_size(List[Int](shape[:axis]))):
            for coordinate in coordinates:
                var start = (outer * input_size + coordinate) * inner
                for index in range(inner):
                    positions.append(start + index if coordinate >= 0 else -1)
    return _Selection(output_shape^, positions^)

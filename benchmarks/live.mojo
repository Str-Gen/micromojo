"""Track requested tensor storage with weak references in a diagnostic build."""

from std.memory import ArcPointer
from std.memory.arc_pointer import WeakPointer
from max.gpu.host import DeviceBuffer


struct Live(Movable):
    var floats: List[WeakPointer[DeviceBuffer[.float32]]]
    var integers: List[WeakPointer[DeviceBuffer[.int32]]]
    var peak: Int

    def __init__(out self):
        self.floats = []
        self.integers = []
        self.peak = 0

    @staticmethod
    def _bytes[dt: DType](buffers: List[WeakPointer[DeviceBuffer[dt]]]) -> Int:
        var n = 0
        for buffer in buffers:
            if case .some(b) = buffer.try_upgrade():
                n += len(b[]) * 4
        return n

    def watch[dt: DType](
        mut self, var buf: ArcPointer[DeviceBuffer[dt]],
    ) -> ArcPointer[DeviceBuffer[dt]]:
        comptime if dt == .float32:
            self.floats.append(WeakPointer(downgrade=rebind[ArcPointer[DeviceBuffer[.float32]]](buf)))
        elif dt == .int32:
            self.integers.append(WeakPointer(downgrade=rebind[ArcPointer[DeviceBuffer[.int32]]](buf)))
        else:
            comptime assert False, "unsupported allocation in memory probe"
        self.peak = max(self.peak, Self._bytes(self.floats) + Self._bytes(self.integers))
        return buf^

    def report(mut self, label: String) raises:
        # The caller has dropped the entire workload, including the optimizer.
        if Self._bytes(self.floats) + Self._bytes(self.integers) or self.peak <= 0:
            raise Error("missing observations or live buffers at workload boundary")
        print(label, self.peak, sep=",")
        self = Self()

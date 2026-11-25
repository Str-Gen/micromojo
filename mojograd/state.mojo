"""Explicit state discovery for Mojo models and in-place checkpoint restore."""

from std.collections import Dict
from std.math import isfinite
from std.memory import ArcPointer
from std.utils import Variant

from .safetensors import SafeArchive, SafeWriter
from .tensor import Tensor, _LEAF
from .typed_tensor import TypedTensor

comptime _Counter = TypedTensor[.int64]
comptime _Slot = Variant[Tensor, _Counter, ArcPointer[Float32]]


def _state_key(prefix: String, name: String) -> String:
    return String(t"{prefix}.{name}") if prefix else name


struct StateDict(Movable):
    """Named live handles. Register children with dot-separated prefixes."""

    var _slots: Dict[String, _Slot]

    def __init__(out self):
        self._slots = Dict[String, _Slot]()

    def _add(mut self, name: String, var slot: _Slot) raises:
        if name in self._slots or name == "__metadata__":
            raise Error(t"duplicate or reserved state key {name}")
        self._slots[name] = slot^

    def add(mut self, name: String, tensor: Tensor) raises:
        """Register a dense FP32 leaf without copying its storage."""
        ref node = tensor._node[]
        if (
            node.op != _LEAF
            or node.layout.offset != 0
            or not node.layout.contiguous()
            or node.layout.size != node.data.size()
        ):
            raise Error(t"state key {name} requires a dense tensor leaf")
        self._add(name, _Slot(tensor.copy()))

    def add(mut self, name: String, tensor: Optional[Tensor]) raises:
        if case .Some(value) = tensor:
            self.add(name, value)

    def add(mut self, name: String, counter: _Counter) raises:
        """Register a dense INT64 scalar buffer."""
        if (
            counter._layout.size != 1
            or counter._layout.offset != 0
            or counter._buffer.size != 1
        ):
            raise Error(t"state key {name} requires one INT64 value")
        self._add(name, _Slot(counter.copy()))

    def _add_lr(mut self, name: String, lr: ArcPointer[Float32]) raises:
        self._add(name, _Slot(lr.copy()))

    def names(self) -> List[String]:
        var names = List[String](capacity=len(self._slots))
        for name in self._slots:
            names.append(name)
        return names^

    def tensor(self, name: String) raises -> Tensor:
        """Return the registered FP32 handle."""
        ref slot = self._slots[name]
        if not slot.isa[Tensor]():
            raise Error(t"state key {name} is not an FP32 tensor handle")
        return slot[Tensor].copy()

    def parameters(self) -> List[Tensor]:
        """Return tracked leaves in registration order, including tied names."""
        var parameters = List[Tensor]()
        for item in self._slots.items():
            ref slot = item.value
            if slot.isa[Tensor]() and slot[Tensor]._node[].tracked:
                parameters.append(slot[Tensor].copy())
        return parameters^

    def save(self, mut writer: SafeWriter) raises:
        for item in self._slots.items():
            ref slot = item.value
            if slot.isa[Tensor]():
                writer.add(item.key, slot[Tensor]._typed_view())
            elif slot.isa[_Counter]():
                writer.add(item.key, slot[_Counter])
            else:
                writer.add(
                    item.key,
                    TypedTensor[.float32].scalar(slot[ArcPointer[Float32]][]),
                )

    def load(mut self, mut archive: SafeArchive, *, strict: Bool = True) raises:
        """Stage every matching source before updating any destination.

        Strict loading requires all registered keys. Extra archive entries are
        allowed so a model can load its part of a larger checkpoint.
        """
        var staged = Dict[String, _Slot]()
        for item in self._slots.items():
            ref key = item.key
            ref slot = item.value
            if not archive.contains(key):
                if strict:
                    raise Error(t"missing state key {key}")
                continue
            if slot.isa[Tensor]():
                ref tensor = slot[Tensor]
                var shape = tensor.shape()
                _check_state_shape(key, shape, archive.shape(key))
                var source = archive.load[.float32](
                    key, device=tensor._node[].data.buffer.device
                )
                staged[key] = _Slot(Tensor.from_typed(source.reshape(shape^)))
            elif slot.isa[_Counter]():
                ref counter = slot[_Counter]
                var shape = counter.shape()
                _check_state_shape(key, shape, archive.shape(key))
                var source = archive.load[.int64](
                    key, device=counter._buffer.device
                )
                staged[key] = _Slot(source.reshape(shape^))
            else:
                _check_state_shape(key, [], archive.shape(key))
                var rate = archive.load[.float32](key).item()
                if not isfinite(rate) or rate < 0:
                    raise Error(t"invalid learning rate for state key {key}")
                staged[key] = _Slot(ArcPointer(rate))
        # Apply in registration order, including aliases registered under multiple names.
        for item in self._slots.items():
            if item.key not in staged:
                continue
            ref slot = item.value
            ref source = staged[item.key]
            if slot.isa[Tensor]():
                slot[Tensor].assign(source[Tensor])
            elif slot.isa[_Counter]():
                slot[_Counter]._buffer.copy_from(source[_Counter]._buffer)
            else:
                slot[ArcPointer[Float32]][] = source[ArcPointer[Float32]][]


def _check_state_shape(
    name: String, expected: List[Int], actual: List[Int]
) raises:
    if expected != actual and not (
        (expected == [] and actual == [1]) or (expected == [1] and actual == [])
    ):
        raise Error(
            t"state shape mismatch for {name}: expected {expected}, got"
            t" {actual}"
        )


trait Stateful:
    """Models register tensor fields and delegate to children in traversal order.
    """

    def add_state(self, mut state: StateDict, prefix: String) raises:
        ...


def get_state_dict[Model: Stateful](model: Model) raises -> StateDict:
    var state = StateDict()
    model.add_state(state, "")
    return state^


def get_parameters[Model: Stateful](model: Model) raises -> List[Tensor]:
    return get_state_dict(model).parameters()


def load_state_dict[
    Model: Stateful
](model: Model, mut archive: SafeArchive, *, strict: Bool = True) raises:
    var state = get_state_dict(model)
    state.load(archive, strict=strict)

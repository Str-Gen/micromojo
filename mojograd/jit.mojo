"""Bounded shape signatures and reusable schedules for deferred FP32 functions."""

from std.collections import Set
from std.memory import ArcPointer

from .deferred import (
    DeferredTensor,
    _ARGUMENT,
    _Binding,
    _Expression,
    _execute_chain,
    _expression_order,
    _plan_fusion,
    realize_all,
)
from .layout import _Layout
from .storage import GPU, _check_device
from .tensor import Tensor


struct Dimension(Copyable):
    """A fixed extent or a named extent with inclusive bounds."""

    var _name: String
    var _minimum: Int
    var _maximum: Int

    def __init__(out self, extent: Int) raises:
        if extent < 0:
            raise Error("dimension extent must be nonnegative")
        self._name = ""
        self._minimum = extent
        self._maximum = extent

    def __init__(out self, name: String, minimum: Int, maximum: Int) raises:
        if not name or minimum < 0 or maximum < minimum:
            raise Error("invalid symbolic dimension name or bounds")
        self._name = name.copy()
        self._minimum = minimum
        self._maximum = maximum


comptime _Build = def(
    List[DeferredTensor], List[DeferredTensor]
) thin raises -> List[DeferredTensor]


@fieldwise_init
struct _Instruction:
    var node: _Expression
    var inputs: List[Tuple[Int, _Layout]]
    var argument: Optional[Int]


def _live_node(
    node: Optional[ArcPointer[_Expression]],
) raises -> ArcPointer[_Expression]:
    if case .Some(expression) = node:
        return expression.copy()
    raise Error("capture schedule referenced a released expression")


@fieldwise_init
struct _Plan:
    var shapes: List[List[Int]]
    var watched: List[Bool]
    var device: Optional[GPU]
    var instructions: List[_Instruction]
    var schedule: List[List[Int]]
    var outputs: List[Tuple[Int, _Layout]]
    # Only changed state slots are published, after the whole schedule succeeds.
    var updates: List[Tuple[Int, Int]]

    @staticmethod
    def compile[
        build: _Build
    ](
        args: List[DeferredTensor],
        input_count: Int,
        device: Optional[GPU],
        fuse: Bool,
    ) raises -> Self:
        var shapes = List[List[Int]]()
        var watched = List[Bool]()
        var arguments = Dict[Int, Int]()
        var inputs = List[DeferredTensor]()
        var state = List[DeferredTensor]()
        var placeholders = List[ArcPointer[_Expression]]()
        for i in range(len(args)):
            ref arg = args[i]
            var layout = _Layout(arg.shape(), arg._layout.size)
            var node = _Expression(_ARGUMENT, [], layout)
            node.tracked = arg._binding[].current[].tracked
            shapes.append(layout.shape.copy())
            watched.append(node.tracked)
            var placeholder = ArcPointer(node^)
            arguments[placeholder[].key()] = i
            placeholders.append(placeholder.copy())
            var binding = ArcPointer(_Binding(placeholder^, device.copy()))
            var proxy = DeferredTensor(binding, layout^)
            if i < input_count:
                inputs.append(proxy^)
            else:
                state.append(proxy^)

        var results = build(inputs, state)
        for i in range(len(inputs)):
            if inputs[i]._binding[].current[].key() != placeholders[i][].key():
                raise Error("capture can assign only to explicit state slots")

        var roots = List[ArcPointer[_Expression]]()
        for result in results:
            _check_device(device, result._binding[].device)
            roots.append(result._binding[].current.copy())
        var changed = List[Int]()
        for i in range(len(state)):
            ref current = state[i]._binding[].current
            if current[].key() != placeholders[input_count + i][].key():
                changed.append(i)
                roots.append(current.copy())

        var order = _expression_order[False, True](roots)
        var fusion = _plan_fusion(roots, order, fuse)
        var slots = Dict[Int, Int]()
        var instructions = List[_Instruction](capacity=len(order))
        var schedule = List[List[Int]]()
        for expr in order:
            var key = expr[].key()
            var slot = len(instructions)
            slots[key] = slot
            var operands = List[Tuple[Int, _Layout]]()
            if not expr[].value:
                for operand in expr[].inputs:
                    operands.append(
                        (slots[operand[0][].key()], operand[1].copy())
                    )
            var argument: Optional[Int] = None
            if expr[].op == _ARGUMENT:
                if key not in arguments:
                    raise Error("capture argument belongs to another function")
                argument = arguments[key]
            var node = expr[]._with_inputs([])
            instructions.append(_Instruction(node^, operands^, argument))
            if key in fusion.inlined or expr[].value or argument:
                continue
            var group = List[Int]()
            if key in fusion.chains:
                for member in fusion.chains[key]:
                    group.append(slots[member[].key()])
            else:
                group.append(slot)
            schedule.append(group^)

        var outputs = List[Tuple[Int, _Layout]]()
        for result in results:
            outputs.append(
                (
                    slots[result._binding[].current[].key()],
                    result._layout.copy(),
                )
            )
        var updates = List[Tuple[Int, Int]]()
        for i in changed:
            updates.append(
                (input_count + i, slots[state[i]._binding[].current[].key()])
            )
        return Self(
            shapes^,
            watched^,
            device.copy(),
            instructions^,
            schedule^,
            outputs^,
            updates^,
        )

    def matches(
        self, args: List[DeferredTensor], device: Optional[GPU]
    ) -> Bool:
        try:
            _check_device(self.device, device)
        except:
            return False
        if len(args) != len(self.shapes):
            return False
        for i in range(len(args)):
            if (
                args[i]._layout.shape != self.shapes[i]
                or args[i]._binding[].current[].tracked != self.watched[i]
            ):
                return False
        return True

    def replay(self, args: List[DeferredTensor]) raises -> List[DeferredTensor]:
        _ = realize_all(args)
        var nodes = List[Optional[ArcPointer[_Expression]]](
            capacity=len(self.instructions)
        )
        for i in range(len(self.instructions)):
            ref instruction = self.instructions[i]
            var operands = List[Tuple[ArcPointer[_Expression], _Layout]]()
            for operand in instruction.inputs:
                operands.append(
                    (_live_node(nodes[operand[0]]), operand[1].copy())
                )
            var node = instruction.node._with_inputs(operands^)
            if case .Some(index) = instruction.argument:
                # Deferred versions are immutable. Dense arguments can share their backing.
                node.value = Tensor(
                    args[index]._realized_view()._node[].dense(),
                    node.shape.copy(),
                    False,
                )
            nodes.append(ArcPointer(node^))

        var results = List[DeferredTensor](capacity=len(self.outputs))
        for output in self.outputs:
            var binding = ArcPointer(
                _Binding(_live_node(nodes[output[0]]), self.device.copy())
            )
            results.append(DeferredTensor(binding, output[1].copy()))
        var versions = List[ArcPointer[_Expression]](capacity=len(self.updates))
        for update in self.updates:
            versions.append(_live_node(nodes[update[1]]))
        for group in self.schedule:
            var chain = List[ArcPointer[_Expression]](capacity=len(group))
            for slot in group:
                chain.append(_live_node(nodes[slot]))
                nodes[slot] = None
            ref node = chain[0][]
            if len(chain) > 1:
                node.value = _execute_chain(chain)
            else:
                node.value = node._execute(self.device)
            # Differentiation inside the function is already part of the plan.
            node.inputs.clear()
        for i in range(len(self.updates)):
            args[self.updates[i][0]]._binding[].current = versions[i].copy()
        return results^


struct TinyJit[build: _Build]:
    """Capture a deferred function and replay a plan per concrete signature.

    The builder receives read-only inputs and writable state slots. It records
    operations without reading tensor values. Results are realized snapshots.
    Different shapes, gradient tracking, and GPU streams specialize separately.
    """

    var _signature: List[List[Dimension]]
    var _fuse: Bool
    var _plans: List[_Plan]
    var _compilations: Int

    def __init__(
        out self, var signature: List[List[Dimension]], *, fuse: Bool = True
    ) raises:
        var bounds = Dict[String, Tuple[Int, Int]]()
        for shape in signature:
            for dim in shape:
                if dim._name:
                    if dim._name in bounds:
                        ref prior = bounds[dim._name]
                        if prior[0] != dim._minimum or prior[1] != dim._maximum:
                            raise Error(t"inconsistent bounds for {dim._name}")
                    else:
                        bounds[dim._name] = (dim._minimum, dim._maximum)
        self._signature = signature^
        self._fuse = fuse
        self._plans = []
        self._compilations = 0

    def compilation_count(self) -> Int:
        """Count successful schedule compilations over this instance's lifetime.
        """
        return self._compilations

    def reset(mut self):
        """Invalidate every specialization without changing caller-owned state.
        """
        self._plans.clear()

    def __call__(
        mut self, inputs: List[DeferredTensor], state: List[DeferredTensor] = []
    ) raises -> List[DeferredTensor]:
        """Validate shapes, execute the function, and publish state updates."""
        if len(inputs) != len(self._signature):
            raise Error("capture input count does not match its signature")
        var bindings = Dict[String, Int]()
        for i in range(len(inputs)):
            ref shape = inputs[i]._layout.shape
            ref spec = self._signature[i]
            if len(shape) != len(spec):
                raise Error(t"input {i} rank does not match its signature")
            for axis in range(len(shape)):
                ref dim = spec[axis]
                var extent = shape[axis]
                if extent < dim._minimum or extent > dim._maximum:
                    raise Error(
                        t"input {i} axis {axis} is outside its dimension bounds"
                    )
                if dim._name:
                    if dim._name in bindings and bindings[dim._name] != extent:
                        raise Error(t"inconsistent binding for {dim._name}")
                    bindings[dim._name] = extent

        var args = inputs.copy()
        var seen = Set[Int]()
        for slot in state:
            if (
                not slot._full_backing()
                or slot._layout.shape != slot._binding[].current[].shape
            ):
                raise Error("capture state must use the full backing shape")
            var key = Int(Pointer(to=slot._binding[]))
            if key in seen:
                raise Error("capture state slots must use distinct bindings")
            seen.add(key)
            args.append(slot.copy())
        if not args:
            raise Error("capture requires at least one input or state slot")
        var device = args[0]._binding[].device.copy()
        for arg in args:
            _check_device(device, arg._binding[].device)
        for i in range(len(self._plans)):
            ref plan = self._plans[i]
            if plan.matches(args, device):
                return plan.replay(args)

        var plan = _Plan.compile[Self.build](
            args, len(inputs), device, self._fuse
        )
        var results = plan.replay(args)
        self._plans.append(plan^)
        self._compilations += 1
        return results^

"""Bounded shape signatures and reusable schedules for deferred FP32 functions."""

from std.collections import Set
from std.memory import ArcPointer, bitcast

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
from .layout import _Layout, _size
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
    # Symbolic plans: each named extent at compile time, and every plan
    # integer as `base + sum(slope[s] * (extent[s] - symbols[s][1]))`.
    var symbols: List[Tuple[String, Int]]
    var base: List[Int]
    var slopes: List[List[Int]]

    @staticmethod
    def compile[
        build: _Build
    ](
        shapes: List[List[Int]],
        watched: List[Bool],
        input_count: Int,
        device: Optional[GPU],
        fuse: Bool,
    ) raises -> Self:
        var arguments = Dict[Int, Int]()
        var inputs = List[DeferredTensor]()
        var state = List[DeferredTensor]()
        var placeholders = List[ArcPointer[_Expression]]()
        for i in range(len(shapes)):
            var layout = _Layout(shapes[i].copy(), _size(shapes[i]))
            var node = _Expression(_ARGUMENT, [], layout)
            node.device = device.copy()
            node.tracked = watched[i]
            var placeholder = ArcPointer(node^)
            arguments[placeholder[].key()] = i
            placeholders.append(placeholder.copy())
            var binding = ArcPointer(_Binding(placeholder^))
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
            _check_device(device, result.device())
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
            shapes.copy(),
            watched.copy(),
            device.copy(),
            instructions^,
            schedule^,
            outputs^,
            updates^,
            [],
            [],
            [],
        )

    def matches(
        self,
        args: List[DeferredTensor],
        device: Optional[GPU],
        names: List[List[String]],
    ) -> Bool:
        try:
            _check_device(self.device, device)
        except:
            return False
        if len(args) != len(self.shapes):
            return False
        for i in range(len(args)):
            if args[i]._binding[].current[].tracked != self.watched[i]:
                return False
            ref shape = args[i]._layout.shape
            if shape == self.shapes[i]:
                continue
            if not self.symbols or i >= len(names) or len(shape) != len(
                self.shapes[i]
            ):
                return False
            for axis in range(len(shape)):
                # The caller has checked named extents against their bounds.
                if shape[axis] != self.shapes[i][axis] and not names[i][axis]:
                    return False
        return True

    def copy(self) -> Self:
        var instructions = List[_Instruction](capacity=len(self.instructions))
        for i in range(len(self.instructions)):
            ref instruction = self.instructions[i]
            instructions.append(
                _Instruction(
                    instruction.node._with_inputs([]),
                    instruction.inputs.copy(),
                    instruction.argument,
                )
            )
        return Self(
            self.shapes.copy(),
            self.watched.copy(),
            self.device.copy(),
            instructions^,
            self.schedule.copy(),
            self.outputs.copy(),
            self.updates.copy(),
            self.symbols.copy(),
            self.base.copy(),
            self.slopes.copy(),
        )

    def replay(
        self, args: List[DeferredTensor], extents: Dict[String, Int]
    ) raises -> List[DeferredTensor]:
        """Replay at the bound extents, substituting them into a symbolic plan.
        """
        var moved = False
        for symbol in self.symbols:
            moved = moved or extents[symbol[0]] != symbol[1]
        if not moved:
            return self._replay(args)
        var values = self.base.copy()
        for s in range(len(self.symbols)):
            var delta = extents[self.symbols[s][0]] - self.symbols[s][1]
            if delta != 0:
                for j in range(len(values)):
                    values[j] += self.slopes[s][j] * delta
        var plan = self.copy()
        var ints = _PlanInts(values^)
        ints.plan(plan)
        return plan._replay(args)

    def _replay(self, args: List[DeferredTensor]) raises -> List[DeferredTensor]:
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
            var binding = ArcPointer(_Binding(_live_node(nodes[output[0]])))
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
                node.value = node._execute()
            # Differentiation inside the function is already part of the plan.
            node.inputs.clear()
        for i in range(len(self.updates)):
            args[self.updates[i][0]]._binding[].current = versions[i].copy()
        return results^


struct _PlanInts:
    """Walk a plan's integers in a fixed order.

    `values` are the extents and positions that may follow the bound
    dimensions; `structure` holds everything that must not change with them
    (ops, operand slots, list lengths, fill bits, constants). Replacing reads
    `values` back in the same order.
    """

    var values: List[Int]
    var structure: List[Int]
    var cursor: Int
    var replacing: Bool

    def __init__(out self):
        self.values = []
        self.structure = []
        self.cursor = 0
        self.replacing = False

    def __init__(out self, var values: List[Int]):
        self.values = values^
        self.structure = []
        self.cursor = 0
        self.replacing = True

    def visit(mut self, mut value: Int):
        if self.replacing:
            value = self.values[self.cursor]
            self.cursor += 1
        else:
            self.values.append(value)

    def fixed(mut self, value: Int):
        if not self.replacing:
            self.structure.append(value)

    def list(mut self, mut values: List[Int]):
        self.fixed(len(values))
        for i in range(len(values)):
            self.visit(values[i])

    def layout(mut self, mut layout: _Layout):
        self.list(layout.shape)
        self.visit(layout.size)
        self.visit(layout.offset)
        self.fixed(len(layout.maps))
        for i in range(len(layout.maps)):
            var value = Int(layout.maps[i])
            self.visit(value)
            layout.maps[i] = Int64(value)

    def operands(mut self, mut operands: List[Tuple[Int, _Layout]]):
        self.fixed(len(operands))
        for i in range(len(operands)):
            self.fixed(operands[i][0])
            var layout = operands[i][1].copy()
            self.layout(layout)
            operands[i] = (operands[i][0], layout^)

    def expression(mut self, mut node: _Expression):
        self.fixed(node.op)
        self.fixed(Int(node.tracked))
        self.list(node.shape)
        self.visit(node.size)
        self.fixed(Int(bitcast[DType.int32](node.fill)))
        self.fixed(Int(Bool(node.projection)))
        if node.projection:
            self.layout(node.projection.value())
        self.fixed(len(node.sum_axes))
        for axis in node.sum_axes:
            self.fixed(axis)
        self.fixed(Int(node.keepdim))
        self.fixed(node.custom_input)
        if case .Some(value) = node.value:
            # Constants recorded by the builder must be the same tensors.
            self.fixed(Int(Pointer(to=value._node[])))
        else:
            self.fixed(-1)

    def plan(mut self, mut plan: _Plan):
        for i in range(len(plan.shapes)):
            self.list(plan.shapes[i])
        for i in range(len(plan.instructions)):
            ref instruction = plan.instructions[i]
            self.expression(instruction.node)
            self.operands(instruction.inputs)
            if case .Some(argument) = instruction.argument:
                self.fixed(argument)
            else:
                self.fixed(-1)
        for group in plan.schedule:
            self.fixed(len(group))
            for slot in group:
                self.fixed(slot)
        self.operands(plan.outputs)
        for update in plan.updates:
            self.fixed(update[0])
            self.fixed(update[1])


def _plan_ints(mut plan: _Plan) -> _PlanInts:
    var ints = _PlanInts()
    ints.plan(plan)
    return ints^


struct TinyJit[build: _Build]:
    """Capture a deferred function and replay a plan per concrete signature.

    The builder receives read-only inputs and writable state slots. It records
    operations without reading tensor values. Results are realized snapshots.
    Different shapes, gradient tracking, and GPU streams specialize separately.
    """

    var _signature: List[List[Dimension]]
    var _bounds: Dict[String, Tuple[Int, Int]]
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
        self._bounds = bounds^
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
        var device = args[0].device()
        for arg in args:
            _check_device(device, arg.device())
        var names = List[List[String]](capacity=len(inputs))
        for spec in self._signature:
            var axes = List[String](capacity=len(spec))
            for dim in spec:
                var free = dim._minimum < dim._maximum
                axes.append(dim._name.copy() if free else String(""))
            names.append(axes^)
        for i in range(len(self._plans)):
            ref plan = self._plans[i]
            if plan.matches(args, device, names):
                return plan.replay(args, bindings)

        var plan = self._compile(args, len(inputs), device, names, bindings)
        var results = plan.replay(args, bindings)
        self._plans.append(plan^)
        self._compilations += 1
        return results^

    def _probe(
        self,
        shapes: List[List[Int]],
        watched: List[Bool],
        input_count: Int,
        device: Optional[GPU],
        names: List[List[String]],
        moved: Dict[String, Int],
    ) raises -> _PlanInts:
        var probe_shapes = shapes.copy()
        for i in range(len(names)):
            for axis in range(len(names[i])):
                if names[i][axis] in moved:
                    probe_shapes[i][axis] = moved[names[i][axis]]
        var plan = _Plan.compile[Self.build](
            probe_shapes, watched, input_count, device, self._fuse
        )
        return _plan_ints(plan)

    def _compile(
        self,
        args: List[DeferredTensor],
        input_count: Int,
        device: Optional[GPU],
        names: List[List[String]],
        extents: Dict[String, Int],
    ) raises -> _Plan:
        """Trace a plan. With bounded named extents, trace again at other
        extents and keep the plan symbolic when every integer in it is an
        affine function of them; otherwise it serves only these shapes."""
        var shapes = List[List[Int]](capacity=len(args))
        var watched = List[Bool](capacity=len(args))
        for arg in args:
            shapes.append(arg.shape())
            watched.append(arg._binding[].current[].tracked)
        var plan = _Plan.compile[Self.build](
            shapes, watched, input_count, device, self._fuse
        )
        var symbols = List[Tuple[String, Int]]()
        var bounds = List[Tuple[Int, Int]]()
        for entry in extents.items():
            var bound = self._bounds[entry.key]
            if bound[0] < bound[1]:
                symbols.append((entry.key.copy(), entry.value))
                bounds.append(bound)
        if not symbols:
            return plan^
        var reference = _plan_ints(plan)
        var slopes = List[List[Int]](capacity=len(symbols))
        var third = Dict[String, Int]()
        try:
            for s in range(len(symbols)):
                ref name = symbols[s][0]
                var extent = symbols[s][1]
                var bound = bounds[s]
                var other = extent + 1 if extent < bound[1] else extent - 1
                var probe = self._probe(
                    shapes, watched, input_count, device, names, {name: other}
                )
                if probe.structure != reference.structure:
                    return plan^
                var step = other - extent
                var slope = List[Int](capacity=len(probe.values))
                for j in range(len(probe.values)):
                    var change = probe.values[j] - reference.values[j]
                    if change % step != 0:
                        return plan^
                    slope.append(change // step)
                slopes.append(slope^)
                for candidate in [extent + 2, extent - 1, extent - 2]:
                    if (
                        bound[0] <= candidate <= bound[1]
                        and candidate != extent
                        and candidate != other
                    ):
                        third[name] = candidate
                        break
            if third:
                # Two traces fix a line; a third checks it is one.
                var probe = self._probe(
                    shapes, watched, input_count, device, names, third
                )
                if probe.structure != reference.structure:
                    return plan^
                for j in range(len(probe.values)):
                    var predicted = reference.values[j]
                    for s in range(len(symbols)):
                        var moved = third.get(symbols[s][0])
                        if case .Some(extent) = moved:
                            predicted += slopes[s][j] * (extent - symbols[s][1])
                    if predicted != probe.values[j]:
                        return plan^
        except:
            # Shapes the builder rejects at other extents stay concrete.
            return plan^
        plan.symbols = symbols^
        plan.base = reference.values.copy()
        plan.slopes = slopes^
        return plan^

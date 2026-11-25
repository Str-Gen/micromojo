"""Parse Einstein summation and align logical axes before contraction."""

from std.collections import Set

from .indexing import _Selection
from .layout import _dense_strides, _size


comptime _ELLIPSIS = -1


def _labels(spec: String) raises -> List[Int]:
    var labels = List[Int]()
    var dots = 0
    for codepoint in spec.codepoints():
        var symbol = Int(codepoint)
        if symbol == 32:
            continue
        if symbol == 46:
            dots += 1
            if dots == 3:
                if _ELLIPSIS in labels:
                    raise Error("einsum allows one ellipsis per term")
                labels.append(_ELLIPSIS)
                dots = 0
            continue
        if dots != 0 or not (65 <= symbol <= 90 or 97 <= symbol <= 122):
            raise Error("einsum expects ASCII letters or an ellipsis")
        labels.append(symbol)
    if dots != 0:
        raise Error("einsum expects three dots for an ellipsis")
    return labels^


def _expand_ellipsis(labels: List[Int], width: Int) -> List[Int]:
    var expanded = List[Int]()
    for label in labels:
        if label == _ELLIPSIS:
            for dim in range(-width, 0):
                expanded.append(dim)
        else:
            expanded.append(label)
    return expanded^


struct _Einsum:
    var inputs: List[List[Int]]
    var labels: List[Int]
    var output: List[Int]
    var sizes: Dict[Int, Int]

    def __init__(out self, formula: String, shapes: List[List[Int]]) raises:
        var sides = formula.split("->")
        if len(sides) > 2:
            raise Error("einsum expects at most one output specification")
        var terms = String(sides[0]).split(",")
        if not shapes or len(terms) != len(shapes):
            raise Error("einsum term count must match its operands")

        self.inputs = []
        self.labels = []
        self.output = []
        self.sizes = {}
        var occurrences = Dict[Int, Int]()
        var ellipsis = 0
        for i in range(len(shapes)):
            var labels = _labels(String(terms[i]))
            var width = len(shapes[i]) - len(labels)
            if _ELLIPSIS in labels:
                width += 1
            elif width != 0:
                raise Error("einsum term must match operand rank")
            if width < 0:
                raise Error("einsum term has more labels than operand axes")
            ellipsis = max(ellipsis, width)
            labels = _expand_ellipsis(labels, width)
            for axis in range(len(labels)):
                var label = labels[axis]
                var dim = shapes[i][axis]
                if label in self.sizes and self.sizes[label] != dim:
                    raise Error(
                        "einsum dimensions for the same label must match"
                    )
                self.sizes[label] = dim
                occurrences[label] = occurrences.get(label, 0) + 1
            self.inputs.append(labels^)

        if len(sides) == 2:
            self.output = _expand_ellipsis(_labels(String(sides[1])), ellipsis)
        for label in range(-ellipsis, 123):
            if label not in self.sizes:
                continue
            self.labels.append(label)
            if len(sides) == 1 and (label < 0 or occurrences[label] == 1):
                self.output.append(label)
        var seen = Set[Int]()
        for label in self.output:
            if label not in self.sizes or label in seen:
                raise Error("einsum output labels must be unique input labels")
            seen.add(label)

    def diagonal(
        self, input: List[Int], unique: List[Int]
    ) raises -> _Selection:
        var original = List[Int](capacity=len(input))
        var shape = List[Int](capacity=len(unique))
        for label in input:
            original.append(self.sizes[label])
        for label in unique:
            shape.append(self.sizes[label])
        var strides = _dense_strides(original, _size(original))
        var steps = List[Int](length=len(unique), fill=0)
        var size = _size(shape)
        if size > 0:
            for axis in range(len(input)):
                # A singleton contributes zero to the flat position.
                if original[axis] > 1:
                    steps[unique.index(input[axis])] += strides[axis]

        var positions = List[Int](capacity=size)
        for flat in range(size):
            var remaining = flat
            var position = 0
            for axis in reversed(range(len(shape))):
                position += remaining % shape[axis] * steps[axis]
                remaining //= shape[axis]
            positions.append(position)
        return _Selection(shape^, positions^)

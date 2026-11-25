"""Bounded integer variable bindings with explicit scalar materialization."""

from .storage import GPU
from .typed_tensor import TypedTensor


struct Variable(Copyable):
    var _name: String
    var _minimum: Int
    var _maximum: Int
    var _multiple_of: Int

    def __init__(
        out self,
        var name: String,
        minimum: Int,
        maximum: Int,
        *,
        multiple_of: Int = 1,
    ) raises:
        if not name or maximum < minimum or multiple_of <= 0:
            raise Error("invalid variable name, bounds, or multiple")
        self._name = name^
        self._minimum = minimum
        self._maximum = maximum
        self._multiple_of = multiple_of

    def name(self) -> String:
        return self._name.copy()

    def bounds(self) -> Tuple[Int, Int]:
        return (self._minimum, self._maximum)

    def multiple_of(self) -> Int:
        return self._multiple_of

    def bind(self, value: Int) raises -> BoundVariable:
        return BoundVariable(self, value)


struct BoundVariable(Copyable):
    var _variable: Variable
    var _value: Int

    def __init__(out self, variable: Variable, value: Int) raises:
        if value < variable._minimum or value > variable._maximum:
            raise Error(t"binding for {variable._name} is outside its bounds")
        if value % variable._multiple_of != 0:
            raise Error(
                t"binding for {variable._name} is not a required multiple"
            )
        self._variable = variable.copy()
        self._value = value

    def value(self) -> Int:
        return self._value

    def unbind(self) -> Tuple[Variable, Int]:
        return (self._variable.copy(), self._value)

    def tensor[
        dtype: DType = .int32
    ](self, *, device: Optional[GPU] = None) raises -> TypedTensor[dtype]:
        """Materialize the bound value as a scalar of the requested dtype."""
        return TypedTensor[dtype].scalar(
            Int64(self._value).cast[dtype](), device=device
        )

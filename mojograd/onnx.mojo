"""An eager FP32 inference runner for a subset of standard ONNX graphs."""

from std.memory import bitcast

from .layout import _size
from .safetensors import _decode, _file_size, _read_at
from .storage import GPU, _same_device
from .tensor import Tensor


@fieldwise_init
struct _Proto[origin: ImmOrigin]:
    var data: Span[UInt8, Self.origin]
    var pos: Int

    def more(self) -> Bool:
        return self.pos < len(self.data)

    def varint(mut self) raises -> UInt64:
        var value: UInt64 = 0
        for shift in range(0, 70, 7):
            if not self.more():
                raise Error("truncated ONNX protobuf varint")
            var byte = UInt64(self.data[self.pos])
            self.pos += 1
            if shift == 63 and byte > 1:
                raise Error("overflow in ONNX protobuf varint")
            value |= (byte & 127) << UInt64(shift)
            if byte < 128:
                return value
        raise Error("invalid ONNX protobuf varint")

    def field(mut self) raises -> Tuple[Int, Int]:
        var tag = self.varint()
        if tag < 8 or tag > UInt64(UInt32.MAX):
            raise Error("invalid ONNX protobuf field")
        return (Int(tag >> 3), Int(tag & 7))

    def take(mut self, count: UInt64) raises -> Span[UInt8, Self.origin]:
        if count > UInt64(len(self.data) - self.pos):
            raise Error("truncated ONNX protobuf field")
        var start = self.pos
        self.pos += Int(count)
        return self.data[start : self.pos]

    def integer(mut self, wire: Int) raises -> Int:
        if wire != 0:
            raise Error("expected an ONNX protobuf varint field")
        return Int(Int64(self.varint()))

    def payload(mut self, wire: Int) raises -> Span[UInt8, Self.origin]:
        if wire != 2:
            raise Error("expected an ONNX protobuf length-delimited field")
        var length = self.varint()
        return self.take(length)

    def message(mut self, wire: Int) raises -> Self:
        return Self(self.payload(wire), 0)

    def text(mut self, wire: Int) raises -> String:
        return String(from_utf8=self.payload(wire))

    def skip(mut self, wire: Int) raises:
        match wire:
            case 0:
                _ = self.varint()
            case 1:
                _ = self.take(8)
            case 2:
                _ = self.payload(wire)
            case 5:
                _ = self.take(4)
            case _:
                raise Error("unsupported ONNX protobuf wire type")


@fieldwise_init
struct _Dim(Copyable):
    var extent: Int
    var name: String


def _dimension[origin: ImmOrigin](var message: _Proto[origin]) raises -> _Dim:
    var dim = _Dim(-1, "")
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                dim.extent = message.integer(field[1])
                if dim.extent < 0 or dim.name:
                    raise Error("invalid ONNX fixed dimension")
            case 2:
                dim.name = message.text(field[1])
                if not dim.name or dim.extent >= 0:
                    raise Error("invalid ONNX symbolic dimension")
            case _:
                message.skip(field[1])
    return dim^


def _shape[origin: ImmOrigin](var message: _Proto[origin]) raises -> List[_Dim]:
    var shape = List[_Dim]()
    while message.more():
        var field = message.field()
        if field[0] == 1:
            shape.append(_dimension(message.message(field[1])))
        else:
            message.skip(field[1])
    return shape^


def _tensor_type[
    origin: ImmOrigin
](var tensor_type: _Proto[origin]) raises -> Optional[List[_Dim]]:
    var dtype = 0
    var shape: Optional[List[_Dim]] = None
    while tensor_type.more():
        var field = tensor_type.field()
        match field[0]:
            case 1:
                dtype = tensor_type.integer(field[1])
            case 2:
                shape = _shape(tensor_type.message(field[1]))
            case _:
                tensor_type.skip(field[1])
    if dtype != 1:
        raise Error("ONNX runner supports FP32 tensor values")
    return shape^


def _type[
    origin: ImmOrigin
](var message: _Proto[origin]) raises -> Optional[List[_Dim]]:
    var shape: Optional[List[_Dim]] = None
    var found = False
    while message.more():
        var field = message.field()
        if field[0] == 1 and not found:
            shape = _tensor_type(message.message(field[1]))
            found = True
        elif field[0] in (1, 4, 5, 7, 8, 9):
            raise Error("ONNX supports exactly one tensor type")
        else:
            message.skip(field[1])
    if not found:
        raise Error("missing ONNX tensor type")
    return shape^


@fieldwise_init
struct _Value(Copyable):
    var name: String
    var shape: Optional[List[_Dim]]

    def check(self, tensor: Tensor, mut symbols: Dict[String, Int]) raises:
        if case .Some(expected) = self.shape:
            var actual = tensor.shape()
            if len(actual) != len(expected):
                raise Error(t"ONNX tensor {self.name} rank mismatch")
            for axis in range(len(actual)):
                ref dim = expected[axis]
                var extent = dim.extent
                if dim.name:
                    if dim.name not in symbols:
                        symbols[dim.name.copy()] = actual[axis]
                    extent = symbols[dim.name]
                if extent >= 0 and extent != actual[axis]:
                    raise Error(
                        t"ONNX tensor {self.name} shape mismatch at axis {axis}"
                    )


def _value[origin: ImmOrigin](var message: _Proto[origin]) raises -> _Value:
    var name = String("")
    var shape: Optional[List[_Dim]] = None
    var typed = False
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                name = message.text(field[1])
            case 2:
                shape = _type(message.message(field[1]))
                typed = True
            case _:
                message.skip(field[1])
    if not name or not typed:
        raise Error("ONNX input/output requires a name and type")
    return _Value(name^, shape^)


def _external_field[
    origin: ImmOrigin
](var message: _Proto[origin],) raises -> Tuple[String, String]:
    var key = String("")
    var value = String("")
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                key = message.text(field[1])
            case 2:
                value = message.text(field[1])
            case _:
                message.skip(field[1])
    if not key or not value:
        raise Error("invalid ONNX external data entry")
    return (key^, value^)


def _decimal(text: String) raises -> Int:
    var result = 0
    for byte in text.as_bytes():
        var digit = Int(byte) - 48
        if digit < 0 or digit > 9 or result > (Int.MAX - digit) // 10:
            raise Error("invalid ONNX external data length or offset")
        result = result * 10 + digit
    return result


def _external_bytes(
    external: Dict[String, String], directory: String, count: Int
) raises -> List[UInt8]:
    ref name = external["location"]
    if name in (".", ".."):
        raise Error("ONNX external data location must be a sibling file")
    for byte in name.as_bytes():
        if byte == 0 or byte == 47 or byte == 92:
            raise Error("ONNX external data location must be a sibling file")
    var offset = _decimal(external["offset"]) if "offset" in external else 0
    var file = open(directory + name, "r")
    var available = _file_size(file) - offset
    var length = (
        _decimal(external["length"]) if "length" in external else available
    )
    if length != count or length > available:
        raise Error("ONNX external data region disagrees with tensor size")
    return _read_at(file, offset, length)


def _initializer[
    origin: ImmOrigin
](
    var message: _Proto[origin], directory: String, device: Optional[GPU]
) raises -> Tuple[String, Tensor]:
    var shape = List[Int]()
    var dtype = 0
    var name = String("")
    var raw = List[UInt8]()
    var data_field = 0
    var location = 0
    var external = Dict[String, String]()
    while message.more():
        var field = message.field()
        var id = field[0]
        var wire = field[1]
        match id:
            case 1:
                if wire == 2:
                    var packed = message.message(wire)
                    while packed.more():
                        shape.append(packed.integer(0))
                else:
                    shape.append(message.integer(wire))
            case 2:
                dtype = message.integer(wire)
            case 4 | 9:
                if data_field and (id == 9 or data_field != id):
                    raise Error("ONNX initializer mixes data fields")
                data_field = id
                if id == 4 and wire == 5:
                    raw.extend(message.take(4))
                else:
                    var payload = message.payload(wire)
                    if len(payload) % 4:
                        raise Error("misaligned ONNX FP32 tensor payload")
                    raw.extend(payload)
            case 8:
                name = message.text(wire)
            case 3 | 5 | 6 | 7 | 10 | 11:
                raise Error("unsupported ONNX initializer encoding")
            case 13:
                var item = _external_field(message.message(wire))
                if item[0] in external or item[0] not in (
                    "location",
                    "offset",
                    "length",
                ):
                    raise Error(
                        "unsupported or duplicate ONNX external data field"
                    )
                external[item[0].copy()] = item[1].copy()
            case 14:
                location = message.integer(wire)
            case _:
                message.skip(wire)
    var count = _size(shape)
    if not name or dtype != 1 or count > Int.MAX // 4:
        raise Error("invalid ONNX FP32 initializer")
    if location == 1 and not data_field:
        raw = _external_bytes(external, directory, count * 4)
    elif location != 0 or external:
        raise Error("ONNX initializer mixes embedded and external storage")
    if len(raw) != count * 4:
        raise Error("ONNX FP32 initializer byte count mismatch")
    return (name^, Tensor.from_typed(_decode[.float32](raw^, shape, device)))


@fieldwise_init
struct _Attribute(Copyable):
    var name: String
    var integer: Optional[Int]
    var number: Optional[Float32]


def _attribute[
    origin: ImmOrigin
](var message: _Proto[origin]) raises -> _Attribute:
    var option = _Attribute("", None, None)
    var kind = 0
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                option.name = message.text(field[1])
            case 2:
                if field[1] != 5:
                    raise Error("ONNX attribute requires an FP32 field")
                var bytes = message.take(4)
                var bits: UInt32 = 0
                for i in reversed(range(4)):
                    bits = (bits << 8) | UInt32(bytes[i])
                option.number = bitcast[.float32](bits)
            case 3:
                option.integer = message.integer(field[1])
            case 20:
                kind = message.integer(field[1])
            case _:
                message.skip(field[1])
    if not option.name or not (
        (kind == 1 and option.number and not option.integer)
        or (kind == 2 and option.integer and not option.number)
    ):
        raise Error("unsupported ONNX node attribute")
    return option^


@fieldwise_init
struct _Node(Copyable):
    var op: String
    var inputs: List[String]
    var output: String
    var axis: Int
    var alpha: Float32
    var beta: Float32
    var trans_a: Bool
    var trans_b: Bool

    def run(self, values: Dict[String, Tensor]) raises -> Tensor:
        ref x = values[self.inputs[0]]
        match self.op:
            case "Identity":
                return x.copy()
            case "Relu":
                return x.relu()
            case "Tanh":
                return x.tanh()
            case "Sigmoid":
                return x.sigmoid()
            case "Exp":
                return x.exp()
            case "Softmax":
                return x.softmax(self.axis)
        ref y = values[self.inputs[1]]
        match self.op:
            case "Add":
                return x + y
            case "Sub":
                return x - y
            case "Mul":
                return x * y
            case "Div":
                return x / y
            case "MatMul":
                return x @ y
        if len(x.shape()) != 2 or len(y.shape()) != 2:
            raise Error("ONNX Gemm requires two matrices")
        var a = x.permute([1, 0]) if self.trans_a else x.copy()
        var b = y.permute([1, 0]) if self.trans_b else y.copy()
        var out = (a @ b)._scaled(self.alpha)
        if len(self.inputs) == 3 and self.inputs[2]:
            var bias = values[self.inputs[2]].expand(out.shape())
            out = out + bias._scaled(self.beta)
        return out^


def _node[origin: ImmOrigin](var message: _Proto[origin]) raises -> _Node:
    var inputs = List[String]()
    var outputs = List[String]()
    var op = String("")
    var attrs = Dict[String, _Attribute]()
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                inputs.append(message.text(field[1]))
            case 2:
                outputs.append(message.text(field[1]))
            case 4:
                op = message.text(field[1])
            case 5:
                var attr = _attribute(message.message(field[1]))
                if attr.name in attrs:
                    raise Error("duplicate ONNX node attribute")
                attrs[attr.name.copy()] = attr^
            case 7:
                var domain = message.text(field[1])
                if domain and domain != "ai.onnx":
                    raise Error("unsupported ONNX operator domain")
            case _:
                message.skip(field[1])
    if len(outputs) != 1 or not outputs[0]:
        raise Error("ONNX operator requires exactly one named output")
    var node = _Node(
        op.copy(), inputs^, outputs[0].copy(), -1, 1, 1, False, False
    )
    var arity: Int
    match op:
        case "Identity" | "Relu" | "Tanh" | "Sigmoid" | "Exp" | "Softmax":
            arity = 1
        case "Add" | "Sub" | "Mul" | "Div" | "MatMul" | "Gemm":
            arity = 2
        case _:
            raise Error(t"unsupported ONNX operator {op}")
    if len(node.inputs) != arity and (op != "Gemm" or len(node.inputs) != 3):
        raise Error(t"incorrect input count for ONNX {op}")
    for i in range(arity):
        if not node.inputs[i]:
            raise Error(t"missing required ONNX input for {op}")
    for item in attrs.items():
        ref opt = item.value
        if op == "Softmax" and opt.name == "axis":
            if case .Some(axis) = opt.integer:
                node.axis = axis
                continue
        if op == "Gemm":
            if case .Some(value) = opt.number:
                if opt.name == "alpha":
                    node.alpha = value
                    continue
                if opt.name == "beta":
                    node.beta = value
                    continue
            if case .Some(value) = opt.integer:
                if value in (0, 1):
                    if opt.name == "transA":
                        node.trans_a = value == 1
                        continue
                    if opt.name == "transB":
                        node.trans_b = value == 1
                        continue
        raise Error(t"unsupported ONNX attribute {opt.name} for {op}")
    return node^


def _opset[origin: ImmOrigin](var message: _Proto[origin]) raises -> Int:
    var domain = String("")
    var version = 0
    while message.more():
        var field = message.field()
        match field[0]:
            case 1:
                domain = message.text(field[1])
            case 2:
                version = message.integer(field[1])
            case _:
                message.skip(field[1])
    if (domain and domain != "ai.onnx") or version < 13:
        raise Error(
            "ONNX runner requires the standard ONNX domain and opset 13 or"
            " newer"
        )
    return version


struct OnnxRunner(Movable):
    """Load an ONNX file and run its supported inference operators on FP32 tensors.
    """

    var _inputs: List[_Value]
    var _outputs: List[_Value]
    var _nodes: List[_Node]
    var _weights: Dict[String, Tensor]
    var _device: Optional[GPU]

    def __init__(
        out self, path: String, *, device: Optional[GPU] = None
    ) raises:
        var path_bytes = path.as_bytes()
        var end = 0
        for i in range(len(path_bytes)):
            if path_bytes[i] == 47:
                end = i + 1
        var directory = String(from_utf8=path_bytes[:end])
        var file = open(path, "r")
        var data = _read_at(file, 0, _file_size(file))
        var model = _Proto(Span(data), 0)
        var body = _Proto(Span(data)[:0], 0)
        var has_graph = False
        var version = 0
        while model.more():
            var field = model.field()
            match field[0]:
                case 7:
                    if has_graph:
                        raise Error("duplicate graph in ONNX model")
                    body = model.message(field[1])
                    has_graph = True
                case 8:
                    if version:
                        raise Error("duplicate standard ONNX opset")
                    version = _opset(model.message(field[1]))
                case 20 | 25:
                    raise Error(
                        "ONNX training and custom functions are unsupported"
                    )
                case _:
                    model.skip(field[1])
        if not version:
            raise Error("ONNX model is missing its opset")
        if not has_graph:
            raise Error("ONNX model is missing its graph")
        var inputs = List[_Value]()
        var outputs = List[_Value]()
        var nodes = List[_Node]()
        var weights = Dict[String, Tensor]()
        while body.more():
            var field = body.field()
            match field[0]:
                case 1:
                    nodes.append(_node(body.message(field[1])))
                case 5:
                    var item = _initializer(
                        body.message(field[1]), directory, device
                    )
                    if item[0] in weights:
                        raise Error("duplicate ONNX initializer name")
                    weights[item[0].copy()] = item[1].copy()
                case 11:
                    inputs.append(_value(body.message(field[1])))
                case 12:
                    outputs.append(_value(body.message(field[1])))
                case 15:
                    raise Error("ONNX sparse initializers are unsupported")
                case _:
                    body.skip(field[1])
        if not outputs:
            raise Error("ONNX graph has no outputs")
        var available = Dict[String, Bool]()
        for name in weights:
            available[name] = True
        var feed = List[_Value]()
        var input_names = Dict[String, Bool]()
        for input in inputs:
            if input.name in input_names:
                raise Error(t"duplicate ONNX input {input.name}")
            input_names[input.name.copy()] = True
            if input.name not in available:
                feed.append(input.copy())
                available[input.name.copy()] = True
        for node in nodes:
            for name in node.inputs:
                if name and name not in available:
                    raise Error(t"undefined ONNX value {name}")
            if node.output in available:
                raise Error(t"duplicate ONNX value {node.output}")
            available[node.output.copy()] = True
        var output_names = Dict[String, Bool]()
        for output in outputs:
            if output.name not in available or output.name in output_names:
                raise Error(t"undefined or duplicate ONNX output {output.name}")
            output_names[output.name.copy()] = True
        self._inputs = feed^
        self._outputs = outputs^
        self._nodes = nodes^
        self._weights = weights^
        self._device = device.copy()

    def run(self, inputs: Dict[String, Tensor]) raises -> Dict[String, Tensor]:
        """Execute with fresh input bindings and return the named outputs.
        """
        if len(inputs) != len(self._inputs):
            raise Error("incorrect number of ONNX graph inputs")
        var symbols = Dict[String, Int]()
        var values = self._weights.copy()
        for input in self._inputs:
            ref tensor = inputs[input.name]
            if not _same_device(tensor.device(), self._device):
                raise Error(t"ONNX input {input.name} is on a different device")
            input.check(tensor, symbols)
            values[input.name.copy()] = tensor.copy()
        for node in self._nodes:
            values[node.output.copy()] = node.run(values)
        var outputs = Dict[String, Tensor]()
        for output in self._outputs:
            ref tensor = values[output.name]
            output.check(tensor, symbols)
            # Isolate exposed values from immutable initializers and prior calls.
            outputs[output.name.copy()] = tensor.clone()
        return outputs^

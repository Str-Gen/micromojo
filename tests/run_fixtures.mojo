"""Run named differential fixtures through native Mojo."""

from std.sys import argv

from mojograd import AdamW, GPU, Muon, Tensor


@fieldwise_init
struct TensorInput(Copyable):
    var shape: List[Int]
    var values: List[Float32]


def read_inputs(path: String) raises -> Dict[String, TensorInput]:
    var inputs = Dict[String, TensorInput]()
    with open(path, "r") as file:
        var contents = file.read()
        for line in contents.split("\n"):
            if line.byte_length() == 0:
                continue
            var fields = line.split("\t")
            if len(fields) != 3:
                raise Error(
                    t"expected fixture name, shape and values in {line}"
                )
            var name = String(fields[0])
            if name in inputs:
                raise Error(t"duplicate fixture input {name}")
            var shape = List[Int]()
            var values = List[Float32]()
            if String(fields[1]) != "-":
                for dim in fields[1].split(","):
                    shape.append(Int(String(dim)))
            if String(fields[2]) != "-":
                for value in fields[2].split(","):
                    values.append(Float32(Float64(String(value))))
            inputs[name] = TensorInput(shape^, values^)
    return inputs^


@fieldwise_init
struct Fixture:
    var name: String
    var inputs: Dict[String, TensorInput]
    var device: Optional[GPU]

    def tensor(self, name: String, *, tracked: Bool = False) raises -> Tensor:
        ref input = self.inputs[self.name + "." + name]
        if case .Some(device) = self.device:
            return Tensor.on_gpu(
                device, input.values, input.shape.copy(), requires_grad=tracked
            )
        return Tensor(
            input.values.copy(), input.shape.copy(), requires_grad=tracked
        )

    def emit_tensor(
        self,
        name: String,
        shape: List[Int],
        values: List[Float32],
        on_gpu: Bool,
    ):
        # FP32 is the element type of the native data and gradient buffers.
        var device = "GPU" if on_gpu else "CPU"
        print(
            t'{self.name}.{name}\t{{"shape": {shape}, "dtype": "float32", '
            t'"device": "{device}", "values": {values}}}'
        )

    def emit(self, name: String, tensor: Tensor) raises:
        self.emit_tensor(
            name, tensor.shape(), tensor.values(), Bool(tensor._node[].data.gpu)
        )

    def emit_gradient(self, name: String, tensor: Tensor) raises:
        self.emit_tensor(
            name, tensor.shape(), tensor.grad(), Bool(tensor._node[].grad.gpu)
        )


def layer_relu_backward(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var y = (x @ weight + bias).relu()
    var loss = (y * y).mean()
    loss.backward()
    fixture.emit("loss", loss)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dw", weight)
    fixture.emit_gradient("db", bias)


def train_sgd(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var target = fixture.tensor("target")
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    for epoch in range(101):
        var error = (x @ weight + bias).relu() - target
        var loss = (error * error).mean()
        if epoch % 25 == 0:
            fixture.emit(String(t"loss_{epoch}"), loss)
        loss.backward()
        weight = weight.sgd(0.1)
        bias = bias.sgd(0.1)
    fixture.emit("weight", weight)
    fixture.emit("bias", bias)


def train_muon_adamw(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var target = fixture.tensor("target")
    var weights = Muon(
        fixture.tensor("weight", tracked=True), lr=0.04, weight_decay=0.01
    )
    var biases = AdamW(fixture.tensor("bias", tracked=True), lr=0.02)
    for epoch in range(51):
        var error = (
            x @ weights.parameter() + biases.parameter()
        ).relu() - target
        var loss = (error * error).mean()
        if epoch % 10 == 0:
            fixture.emit(String(t"loss_{epoch}"), loss)
        loss.backward()
        weights.step()
        biases.step()
    fixture.emit("weight", weights.parameter())
    fixture.emit("bias", biases.parameter())


def empty_view(fixture: Fixture) raises:
    var x: Tensor
    try:
        x = fixture.tensor("x")
    except error:
        if (
            String(error)
            != "shape must have positive dimensions and fit in Int"
        ):
            raise error
        print(
            t'empty_view.construction_error\t"shape must have positive'
            t' dimensions and fit in Int"'
        )
        return
    fixture.emit("input", x)
    fixture.emit("output", x.reshape([7, 0]))


def stored_parameter(fixture: Fixture) raises:
    var stored = fixture.tensor("weight", tracked=True)
    var optimizer = AdamW(stored, lr=0.02)
    fixture.emit("before", stored)
    (stored * fixture.tensor("gradient")).sum().backward()
    optimizer.step()
    var registered = optimizer.parameter()
    fixture.emit("stored", stored)
    fixture.emit("registered", registered)
    var same_handle = Pointer(to=stored._node[]) == Pointer(
        to=registered._node[]
    )
    var same_handle_json = "true" if same_handle else "false"
    print(t"stored_parameter.same_handle\t{same_handle_json}")


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("usage: run_fixtures <input-file> <cpu|gpu> <case>...")
    var device: Optional[GPU] = None
    match args[2]:
        case "cpu":
            pass
        case "gpu":
            device = GPU()
        case _:
            raise Error("backend must be cpu or gpu")
    var fixture = Fixture("", read_inputs(String(args[1])), device^)
    for index in range(3, len(args)):
        fixture.name = String(args[index])
        match fixture.name:
            case "layer_relu_backward":
                layer_relu_backward(fixture)
            case "train_sgd":
                train_sgd(fixture)
            case "train_muon_adamw":
                train_muon_adamw(fixture)
            case "axis_sum":
                print(
                    'axis_sum.unsupported\t"axis reduction and seeded backward"'
                )
            case "empty_view":
                empty_view(fixture)
            case "stored_parameter":
                stored_parameter(fixture)
            case _:
                raise Error(t"unknown fixture {fixture.name}")

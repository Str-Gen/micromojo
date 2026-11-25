from std.sys import argv
from std.testing import assert_equal, assert_raises

from mojograd import GPU, OnnxRunner, SafeWriter, Tensor, TypedTensor


def make_feeds(rows: Int, device: Optional[GPU]) raises -> Dict[String, Tensor]:
    var x = List[Float32]()
    var shift = List[Float32]()
    for i in range(rows):
        x.extend([Float32(i - 2) / 8, Float32(i + 5) / 4, Float32(3 - i) / 2])
        shift.extend([Float32(i + 1) / 16, Float32(-i - 3) / 32])
    var feeds = Dict[String, Tensor]()
    feeds["x"] = Tensor.from_typed(
        TypedTensor[.float32](x^, [rows, 3], device=device)
    )
    feeds["shift"] = Tensor.from_typed(
        TypedTensor[.float32](shift^, [rows, 2], device=device)
    )
    return feeds^


def check_model(directory: String, device: Optional[GPU]) raises:
    var model = OnnxRunner(directory + "/model.onnx", device=device)
    var writer = SafeWriter()
    for rows in [1, 3, 1]:
        var feeds = make_feeds(rows, device)
        var results = model.run(feeds)
        assert_equal(len(results), 5)
        for item in results.items():
            assert_equal(item.value.is_gpu(), Bool(device))
        if rows == 3:
            for item in results.items():
                writer.add(item.key, item.value.as_typed())
        else:
            assert_equal(results["probs"].shape(), [1, 2])
        var initializer = results["original_bias"].copy()
        assert_equal(initializer.values()[0], Float32(0.5))
        initializer.set_element(0, -10)
        var fresh = model.run(feeds)
        assert_equal(fresh["original_bias"].values()[0], Float32(0.5))

    var feeds = make_feeds(2, device)
    feeds["shift"] = Tensor.from_typed(
        TypedTensor[.float32].zeros([1, 2], device=device)
    )
    with assert_raises():
        _ = model.run(feeds)
    with assert_raises():
        _ = model.run(Dict[String, Tensor]())
    assert_equal(model.run(make_feeds(2, device))["probs"].shape(), [2, 2])
    writer.save(directory + "/result.safetensors")


def main() raises:
    var args = argv()
    var directory = String(args[1])
    var device: Optional[GPU] = None
    if args[2] == "gpu":
        device = GPU()
    check_model(directory, device)
    for name in [
        "truncated",
        "overflow",
        "type",
        "opset",
        "op",
        "domain",
        "input",
        "output",
        "attribute",
        "payload",
        "external-range",
        "external-path",
    ]:
        with assert_raises():
            _ = OnnxRunner(directory + "/" + name + ".onnx", device=device)

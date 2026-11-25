from std.sys import argv
from std.testing import assert_equal, assert_raises

from mojograd import (
    GGUFArchive,
    GGUFTokenizer,
    GGUFTransformer,
    GPU,
    SafeWriter,
    TypedTensor,
)


def check_archive(directory: String, device: Optional[GPU]) raises:
    var archive = GGUFArchive(directory + "/weights-00001-of-00002.gguf")
    var writer = SafeWriter()
    assert_equal(archive.scalar("general.name").text(), "Tiny archive ☃")
    assert_equal(archive.scalar("split.count").integer(), 2)
    assert_equal(archive.scalar("signed").integer(), -123)
    assert_equal(archive.scalar("wide").unsigned(), UInt64.MAX)
    assert_equal(archive.scalar("double").number(), -0.125)
    assert_equal(archive.scalar("flag").boolean(), True)
    assert_equal(archive.array_element_type("empty"), 5)
    assert_equal(len(archive.array("empty")), 0)
    var descriptions = archive.array("strings")
    assert_equal(descriptions[0].text(), "")
    assert_equal(descriptions[1].text(), "é😃")
    assert_equal(archive.array("integers")[1].integer(), -20)
    with assert_raises():
        _ = archive.array("flag")
    with assert_raises():
        _ = archive.scalar("strings")
    with assert_raises():
        _ = archive.load[.float16]("native-0")
    with assert_raises():
        _ = archive.load[.float32]("missing")
    comptime kinds = (
        (0, DType.float32),
        (1, DType.float16),
        (24, DType.int8),
        (25, DType.int16),
        (26, DType.int32),
        (27, DType.int64),
        (28, DType.float64),
        (30, DType.bfloat16),
        (2, DType.float32),
        (3, DType.float32),
        (6, DType.float32),
        (7, DType.float32),
        (8, DType.float32),
        (12, DType.float32),
        (13, DType.float32),
        (14, DType.float32),
        (23, DType.float32),
        (39, DType.float32),
        (41, DType.float16),
    )
    comptime for i in range(len(kinds)):
        comptime pair = kinds[i]
        var name = ("native-" if i < 8 else "quant-") + String(pair[0])
        assert_equal(archive.ggml_type(name), pair[0])
        var tensor = archive.load[pair[1]](name, device=device)
        assert_equal(tensor.is_gpu(), Bool(device))
        writer.add(name, tensor)
    assert_equal(len(archive.names()), len(kinds))
    var first = archive.load[.float32]("native-0", device=device)
    first.set_element(0, 123)
    var reread = archive.load[.float32]("native-0", device=device)
    assert_equal(reread.values()[0], Float32(0))
    writer.save(directory + "/weights-result.safetensors")

    for name in [
        "bad-magic",
        "bad-version",
        "short-header",
        "bad-count",
        "bad-align",
        "invalid-utf8",
        "overlap",
        "out-of-file",
        "bad-block",
        "duplicate-key",
        "duplicate-tensor",
        "missing-00001-of-00002",
        "wrong-00002-of-00002",
    ]:
        with assert_raises():
            _ = GGUFArchive(directory + "/" + name + ".gguf")


def check_model(directory: String, arch: String, device: Optional[GPU]) raises:
    var archive = GGUFArchive(directory + "/" + arch + ".gguf")
    var tokenizer = GGUFTokenizer(archive)
    assert_equal(tokenizer.bos_id.or_else(-1), 262 if arch == "llama" else -1)
    assert_equal(tokenizer.eos_id, 263)
    assert_equal(tokenizer.eot_id.or_else(-1), 264)
    assert_equal(tokenizer.is_end(264), True)
    assert_equal(tokenizer.is_end(1), False)
    var writer = SafeWriter()
    var ids = tokenizer.encode("hi<|bos|> there")
    var prompt = List[Int64]()
    for id in ids:
        prompt.append(Int64(id))
    var prompt_size = len(prompt)
    writer.add("prompt", TypedTensor[.int64](prompt^, [prompt_size]))
    var samples = List[Int64]()
    var boundaries = List[Int64]()
    for sample in [
        "Hi!  there  1234\r\n\t   ",
        "I'M don't\nagain?!",
        "//, a<|im_end|>z",
        "one  two \tthree",
    ]:
        var tokens = tokenizer.encode(sample)
        boundaries.append(Int64(len(tokens)))
        for token in tokens:
            samples.append(Int64(token))
        var decoded = tokenizer.decode_bytes(tokens)
        assert_equal(String(from_utf8=Span(decoded)), sample)
    var sample_size = len(samples)
    var boundary_count = len(boundaries)
    writer.add("samples", TypedTensor[.int64](samples^, [sample_size]))
    writer.add("boundaries", TypedTensor[.int64](boundaries^, [boundary_count]))
    with assert_raises():
        _ = tokenizer.encode("é")
    with assert_raises():
        _ = tokenizer.decode_bytes([-1])

    var transformer = GGUFTransformer(
        archive, max_context=prompt_size + 2, device=device
    )
    var dense = GGUFTransformer(archive, device=device)
    assert_equal(transformer.max_context(), prompt_size + 2)
    with assert_raises():
        _ = transformer.decode(1)
    with assert_raises():
        _ = transformer.prefill([])
    assert_equal(transformer.position(), 0)
    var prefill = transformer.prefill(ids)
    assert_equal(prefill.is_gpu(), Bool(device))
    assert_equal(transformer.position(), prompt_size)
    with assert_raises():
        _ = transformer.prefill([265])
    with assert_raises():
        _ = transformer.decode(-1)
    assert_equal(transformer.position(), prompt_size)
    var decode1 = transformer.decode(121)
    var decode2 = transformer.decode(122)
    assert_equal(transformer.position(), prompt_size + 2)
    with assert_raises():
        _ = transformer.decode(0)
    assert_equal(transformer.position(), prompt_size + 2)
    var reset = transformer.prefill([4, 5])
    assert_equal(transformer.position(), 2)
    var full1 = ids.copy()
    full1.append(121)
    var full2 = full1.copy()
    full2.append(122)
    writer.add("prefill", prefill.as_typed())
    writer.add("decode1", decode1.as_typed())
    writer.add("decode2", decode2.as_typed())
    writer.add("full1", dense.prefill(full1).as_typed())
    writer.add("full2", dense.prefill(full2).as_typed())
    writer.add("reset", reset.as_typed())
    writer.add("fresh", dense.prefill([4, 5]).as_typed())
    writer.save(directory + "/" + arch + "-result.safetensors")


def main() raises:
    var args = argv()
    var directory = String(args[1])
    var device: Optional[GPU] = None
    if args[2] == "gpu":
        device = GPU()
    check_archive(directory, device)
    check_model(directory, "llama", device)
    check_model(directory, "qwen2", device)
    check_model(directory, "qwen3", device)

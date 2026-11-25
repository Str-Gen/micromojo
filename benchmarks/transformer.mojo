"""Run one offline GGUF inference workload and emit its token IDs and logits."""

from std.sys import argv

from mojograd import GGUFArchive, GGUFTokenizer, GGUFTransformer


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("usage: transformer <gguf-file> <prompt>")
    var archive = GGUFArchive(String(args[1]))
    var tokenizer = GGUFTokenizer(archive)
    var ids = tokenizer.encode(String(args[2]))
    var model = GGUFTransformer(archive, max_context=24)
    var prefill = model.prefill(ids).values()
    var decode1 = model.decode(121).values()
    var decode2 = model.decode(122).values()
    print(
        t'{{"tokens": {ids}, "prefill": {prefill}, "decode1": {decode1}, '
        t'"decode2": {decode2}}}'
    )

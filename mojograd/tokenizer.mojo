"""Byte-level BPE for the ASCII prompt path of GGUF tokenizers."""

from ._safe_header import _append_utf8
from .gguf import GGUFArchive


def _direct_byte(byte: Int) -> Bool:
    return (33 <= byte <= 126) or (161 <= byte <= 172) or (174 <= byte <= 255)


def _symbols() raises -> List[String]:
    var symbols = List[String](capacity=256)
    var escaped = 256
    for byte in range(256):
        var code = byte
        if not _direct_byte(byte):
            code = escaped
            escaped += 1
        var data = List[UInt8]()
        _append_utf8(data, code)
        symbols.append(String(from_utf8=Span(data)))
    return symbols^


def _letter(c: UInt8) -> Bool:
    return (c >= 65 and c <= 90) or (c >= 97 and c <= 122)


def _digit(c: UInt8) -> Bool:
    return c >= 48 and c <= 57


def _space(c: UInt8) -> Bool:
    return c == 32 or (c >= 9 and c <= 13)


def _linebreak(c: UInt8) -> Bool:
    return c == 10 or c == 13


def _punctuation(c: UInt8) -> Bool:
    return not (_letter(c) or _digit(c) or _space(c))


def _word_end(bytes: Span[UInt8, _], start: Int) -> Int:
    var first = bytes[start]
    var end = start + 1
    if first == 39:
        comptime suffixes = ("s", "t", "re", "ve", "m", "ll", "d")
        comptime for i in range(len(suffixes)):
            var suffix = String(suffixes[i])
            var n = suffix.byte_length()
            if n <= len(bytes) - end:
                var same = True
                for j in range(n):
                    same = (
                        same and (bytes[end + j] | 32) == suffix.as_bytes()[j]
                    )
                if same:
                    return end + n
    if not (_linebreak(first) or _letter(first) or _digit(first)):
        if end < len(bytes) and _letter(bytes[end]):
            end += 1
    if _letter(bytes[end - 1]):
        while end < len(bytes) and _letter(bytes[end]):
            end += 1
        return end
    if _digit(first):
        while end < len(bytes) and end - start < 3 and _digit(bytes[end]):
            end += 1
        return end
    if _punctuation(first) or (
        first == 32 and end < len(bytes) and _punctuation(bytes[end])
    ):
        while end < len(bytes) and _punctuation(bytes[end]):
            end += 1
        while end < len(bytes) and _linebreak(bytes[end]):
            end += 1
        return end
    var last_break = start if _linebreak(first) else -1
    while end < len(bytes) and _space(bytes[end]):
        if _linebreak(bytes[end]):
            last_break = end
        end += 1
    if last_break >= 0:
        return last_break + 1
    if end < len(bytes) and end > start + 1:
        return end - 1
    return end


def _optional_token(
    archive: GGUFArchive, key: String, count: Int
) raises -> Optional[Int]:
    if not archive.has_metadata(key):
        return None
    var token = archive.scalar(key).integer()
    if token < 0 or token >= count:
        raise Error(t"GGUF token ID out of range for {key}")
    return token


struct GGUFTokenizer(Movable):
    """Read GGUF byte-level BPE vocabulary, special tokens and stop IDs."""

    var _normal: Dict[String, Int]
    var _special: List[Tuple[String, Int]]
    var _decoded: List[List[UInt8]]
    var _symbols: List[String]
    var bos_id: Optional[Int]
    var eos_id: Int
    var eot_id: Optional[Int]

    def __init__(out self, archive: GGUFArchive) raises:
        var preset = archive.scalar("tokenizer.ggml.pre").text()
        if preset not in (
            "llama3",
            "llama-v3",
            "llama-bpe",
            "qwen2",
            "qwen35",
            "qwen35moe",
            "olmo",
            "kimi-k2",
            "tekken",
            "glm4",
        ):
            raise Error(t"unsupported GGUF tokenizer preset {preset}")
        var tokens = archive.array("tokenizer.ggml.tokens")
        var types = archive.array("tokenizer.ggml.token_type")
        if len(tokens) == 0 or len(tokens) != len(types):
            raise Error("invalid GGUF tokenizer vocabulary")
        var symbols = _symbols()
        var bytes = Dict[String, UInt8]()
        for i in range(len(symbols)):
            bytes[symbols[i].copy()] = UInt8(i)
        var normal = Dict[String, Int]()
        var special = List[Tuple[String, Int]]()
        var fallback_eot: Optional[Int] = None
        var decoded = List[List[UInt8]](capacity=len(tokens))
        for i in range(len(tokens)):
            var token = tokens[i].text()
            if token.byte_length() == 0:
                raise Error("GGUF tokenizer vocabulary contains an empty token")
            var data = List[UInt8]()
            if types[i].integer() == 1:
                for symbol in token.codepoint_slices():
                    var key = String(symbol)
                    if key not in bytes:
                        raise Error(
                            "GGUF normal token is outside the byte alphabet"
                        )
                    data.append(bytes[key])
                normal[token^] = i
            else:
                data.extend(token.as_bytes())
                if token == "<|im_end|>":
                    fallback_eot = i
                special.append((token^, i))
            decoded.append(data^)
        var bos = _optional_token(
            archive, "tokenizer.ggml.bos_token_id", len(tokens)
        )
        if (
            archive.has_metadata("tokenizer.ggml.add_bos_token")
            and not archive.scalar("tokenizer.ggml.add_bos_token").boolean()
        ):
            bos = None
        var eot = _optional_token(
            archive, "tokenizer.ggml.eot_token_id", len(tokens)
        )
        self.bos_id = bos
        self.eos_id = _optional_token(
            archive, "tokenizer.ggml.eos_token_id", len(tokens)
        ).or_else(0)
        self.eot_id = eot if eot else fallback_eot
        self._normal = normal^
        self._special = special^
        self._decoded = decoded^
        self._symbols = symbols^

    def is_end(self, token: Int) -> Bool:
        if case .Some(eot) = self.eot_id:
            if token == eot:
                return True
        return token == self.eos_id

    def _encode_word(self, bytes: Span[UInt8, _], mut ids: List[Int]) raises:
        var parts = List[String](capacity=len(bytes))
        for byte in bytes:
            parts.append(self._symbols[Int(byte)].copy())
        var word = String("").join(parts)
        if word in self._normal:
            ids.append(self._normal[word])
            return
        while len(parts) > 1:
            var index = -1
            var best = Int.MAX
            for i in range(len(parts) - 1):
                var pair = parts[i] + parts[i + 1]
                if pair in self._normal and self._normal[pair] < best:
                    best = self._normal[pair]
                    index = i
            if index == -1:
                break
            parts[index] = parts[index] + parts[index + 1]
            _ = parts.pop(index + 1)
        for part in parts:
            if part not in self._normal:
                raise Error("GGUF tokenizer is missing a byte token")
            ids.append(self._normal[part])

    def _encode_chunk(self, bytes: Span[UInt8, _], mut ids: List[Int]) raises:
        for byte in bytes:
            if byte >= 128:
                raise Error(
                    "GGUF tokenizer supports ASCII ordinary prompt text"
                )
        var start = 0
        while start < len(bytes):
            var end = _word_end(bytes, start)
            self._encode_word(bytes[start:end], ids)
            start = end

    def encode(self, prompt: String) raises -> List[Int]:
        """Encode ordinary ASCII text and literal special tokens."""
        var data = prompt.as_bytes()
        var ids = List[Int]()
        var start = 0
        var pos = 0
        while pos < len(data):
            var matched = False
            for item in self._special:
                ref token = item[0]
                var width = token.byte_length()
                if (
                    width <= len(data) - pos
                    and data[pos : pos + width] == token.as_bytes()
                ):
                    self._encode_chunk(data[start:pos], ids)
                    ids.append(item[1])
                    pos += width
                    start = pos
                    matched = True
                    break
            if not matched:
                pos += 1
        self._encode_chunk(data[start:], ids)
        return ids^

    def decode_bytes(self, ids: List[Int]) raises -> List[UInt8]:
        """Decode IDs to bytes, including tokens representing partial UTF-8."""
        var data = List[UInt8]()
        for id in ids:
            if id < 0 or id >= len(self._decoded):
                raise Error("GGUF tokenizer ID is outside the vocabulary")
            data.extend(Span(self._decoded[id]))
        return data^

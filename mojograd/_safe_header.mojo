"""JSON syntax used by safetensors headers."""

from std.collections import Dict


@fieldwise_init
struct _HeaderReader:
    var data: List[UInt8]
    var cursor: Int

    def peek(mut self) -> UInt8:
        while self.cursor < len(self.data):
            var byte = self.data[self.cursor]
            if Int(byte) not in (9, 10, 13, 32):
                return byte
            self.cursor += 1
        return 0

    def take(mut self, byte: UInt8) -> Bool:
        if self.peek() != byte:
            return False
        self.cursor += 1
        return True

    def expect(mut self, byte: UInt8) raises:
        if not self.take(byte):
            raise Error("invalid safetensors JSON header")

    def _byte(mut self) raises -> UInt8:
        if self.cursor >= len(self.data):
            raise Error("truncated safetensors JSON string")
        var byte = self.data[self.cursor]
        self.cursor += 1
        return byte

    def _hex4(mut self) raises -> Int:
        var code = 0
        for _ in range(4):
            var byte = self._byte()
            var digit = Int(byte) - 48
            if byte >= 65 and byte <= 70:
                digit = Int(byte) - 55
            elif byte >= 97 and byte <= 102:
                digit = Int(byte) - 87
            elif digit < 0 or digit > 9:
                raise Error("invalid safetensors JSON unicode escape")
            code = 16 * code + digit
        return code

    def string(mut self) raises -> String:
        self.expect(34)
        var bytes = List[UInt8]()
        while True:
            var byte = self._byte()
            if byte == 34:
                return String(from_utf8=Span(bytes))
            if byte < 32:
                raise Error("unescaped control byte in safetensors JSON")
            if byte != 92:
                bytes.append(byte)
                continue
            match self._byte():
                case 34:
                    bytes.append(34)
                case 47:
                    bytes.append(47)
                case 92:
                    bytes.append(92)
                case 98:
                    bytes.append(8)
                case 102:
                    bytes.append(12)
                case 110:
                    bytes.append(10)
                case 114:
                    bytes.append(13)
                case 116:
                    bytes.append(9)
                case 117:
                    var code = self._hex4()
                    if 0xD800 <= code and code <= 0xDBFF:
                        if self._byte() != 92 or self._byte() != 117:
                            raise Error(
                                "missing low surrogate in safetensors JSON"
                            )
                        var low = self._hex4()
                        if low < 0xDC00 or low > 0xDFFF:
                            raise Error(
                                "invalid low surrogate in safetensors JSON"
                            )
                        code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
                    elif 0xDC00 <= code and code <= 0xDFFF:
                        raise Error(
                            "unexpected low surrogate in safetensors JSON"
                        )
                    _append_utf8(bytes, code)
                case _:
                    raise Error("invalid safetensors JSON escape")

    def integers(mut self) raises -> List[Int]:
        self.expect(91)
        var values = List[Int]()
        if not self.take(93):
            while True:
                values.append(self._integer())
                if self.take(93):
                    break
                self.expect(44)
        return values^

    def _integer(mut self) raises -> Int:
        var byte = self.peek()
        if byte < 48 or byte > 57:
            raise Error(
                "safetensors dimensions and offsets must be nonnegative"
                " integers"
            )
        if byte == 48:
            self.cursor += 1
            return 0
        var value = 0
        while self.cursor < len(self.data):
            byte = self.data[self.cursor]
            if byte < 48 or byte > 57:
                break
            var digit = Int(byte) - 48
            if value > (Int.MAX - digit) // 10:
                raise Error("safetensors integer exceeds Int")
            value = value * 10 + digit
            self.cursor += 1
        return value

    def metadata(mut self) raises -> Dict[String, String]:
        self.expect(123)
        var pairs = Dict[String, String]()
        if not self.take(125):
            while True:
                var key = self.string()
                self.expect(58)
                if key in pairs:
                    raise Error("duplicate safetensors metadata key")
                pairs[key^] = self.string()
                if self.take(125):
                    break
                self.expect(44)
        return pairs^


def _append_utf8(mut bytes: List[UInt8], code: Int):
    if code < 0x80:
        bytes.append(UInt8(code))
        return
    var continuation = 1 if code < 0x800 else (2 if code < 0x10000 else 3)
    var prefix = 0xC0 if continuation == 1 else (
        0xE0 if continuation == 2 else 0xF0
    )
    bytes.append(UInt8(prefix | (code >> (6 * continuation))))
    for i in reversed(range(continuation)):
        bytes.append(UInt8(0x80 | ((code >> (6 * i)) & 63)))


def _json_quote(name: String) raises -> String:
    var bytes: List[UInt8] = [34]
    var hex = String("0123456789abcdef")
    for byte in name.as_bytes():
        if byte == 34 or byte == 92:
            bytes.append(92)
            bytes.append(byte)
        elif byte < 32:
            bytes.extend(String("\\u00").as_bytes())
            bytes.append(hex.as_bytes()[Int(byte) >> 4])
            bytes.append(hex.as_bytes()[Int(byte) & 15])
        else:
            bytes.append(byte)
    bytes.append(34)
    return String(from_utf8=Span(bytes))

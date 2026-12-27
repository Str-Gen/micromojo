"""Export each stage of the mixed encoder for independent input-matched checks."""

from std.sys import argv
from std.testing import assert_equal
from micromojo import Device
from micromojo.nn import gelu, layer_norm, scaled_dot_product_attention
from jepa import PatchGrid
from jepa_steps import sample
from steps import save


def main() raises:
    var args = argv()
    if len(args) != 4:
        raise Error("usage: jepa-audit side width snapshot.bin")
    var side, width = Int(args[1]), Int(args[2])
    if side < 2 or side % 2 or width < 64 or width % 64:
        raise Error("need even side and a positive multiple of 64 channels")
    var d = Device.gpu(cache_bytes=256 << 20)
    var x, model = sample(d, PatchGrid(1, side, side), 0, 4, 4, width)
    ref enc = model.encoder
    ref p = enc.block
    with d.no_grad():
        var z = enc._project[.bfloat16](x)
        var h = layer_norm(z)
        var q = h.matmul[.bfloat16](p.q)
        var k = h.matmul[.bfloat16](p.k)
        var v = h.matmul[.bfloat16](p.v)
        var a = scaled_dot_product_attention(q, k, v, heads=p.heads)
        var skip = a.matmul[.bfloat16](p.out_proj, bias=z.copy())
        var u = layer_norm(skip)
        var up = u.matmul[.bfloat16](p.up)
        var act = gelu(up)
        var down = act.matmul[.bfloat16](p.down, bias=skip.copy())
        var output = layer_norm(down)
        assert_equal(output.values(), enc[.bfloat16](x).values())
        save(String(args[3]), [x^, enc.position.copy(), z^, h^, q^, k^, v^, a^, skip^, u^, up^, act^, down^, output^])

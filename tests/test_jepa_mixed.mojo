"""Independent BF16 projection and adjoint oracle for two visual prediction updates."""

from std.testing import assert_true
from micromojo import AdamW, Device, RNG, gpu_target_available, update_ema
from micromojo.nn import gelu, layer_norm, scaled_dot_product_attention, smooth_l1_loss
from jepa import BlockMask, MaskedPrediction, PatchEncoder, PatchGrid, VisionBlock
from ramp_common import F32, I32
from test_bf16 import rounded
from test_jepa import close


def adjoint(result: F32, g: F32, inputs: List[F32]) raises -> List[Optional[F32]]:
    ref x = inputs[0]
    ref w = inputs[1]
    var grad = rounded(g)
    var dx = grad.matmul(rounded(w), transpose_b=True)
    var cols = w.shape()
    var dw = rounded(x).reshape([-1, cols[0]]).matmul(grad.reshape([-1, cols[1]]), transpose_a=True)
    return [dx^, dw^]


def product(x: F32, w: F32) raises -> F32:
    # Round manually from the FP32 bits before each of the three FP32
    # products. Only matrix operands round, never a bias or residual.
    return (rounded(x) @ rounded(w)).with_vjp([x.copy(), w.copy()], adjoint)


def block(z: F32, weights: VisionBlock) raises -> F32:
    var h = layer_norm(z)
    var a = scaled_dot_product_attention(
        product(h, weights.q), product(h, weights.k), product(h, weights.v), heads=weights.heads,
    )
    var skip = z + product(a, weights.out_proj)
    return layer_norm(skip + product(gelu(product(layer_norm(skip), weights.up)), weights.down))


def reference(x: F32, model: MaskedPrediction, teacher: PatchEncoder) raises -> Tuple[F32, F32]:
    # Evaluate all teacher and predictor rows before gathering the targets.
    ref mask = model.mask
    var dense = block(product(x, teacher.projection) + teacher.position, teacher.block)
    var y = mask.split_targets(mask.select(dense))
    ref enc = model.encoder
    var patches = mask.select(x, visible=True)
    var z = product(patches, enc.projection) + enc.position.gather(mask.context_pos)
    var ctx = product(block(z, enc.block), model.project) + model.position.gather(mask.context_pos)
    var queries = model.position.gather(mask.target_pos) + model.mask_token
    var repeated = ctx.gather(I32([Int32(0), 0, 1, 1], [4], x.device()))
    var tokens = F32.cat([repeated^, queries.copy()], axis=1)
    var selected = block(tokens, model.predictor).narrow(1, ctx.shape()[1], queries.shape()[1])
    return y^, product(selected, model.head)


def check(d: Device) raises:
    var rng = RNG(32)
    var x = rng.uniform([2, 16, 12], -1, 1, d, requires_grad=False)
    var grid = PatchGrid(1, 4, 4)
    var hidden: List[List[Int]] = [grid.quadrant(0) + grid.quadrant(3), grid.quadrant(2) + grid.quadrant(1)]
    var mask = BlockMask(d, grid.size(), hidden, 2)
    var first = RNG(234)
    var second = RNG(234)
    var a = MaskedPrediction(grid, mask, 12, 16, 8, d, first)
    var b = MaskedPrediction(grid, mask, 12, 16, 8, d, second)
    var ta = a.encoder.frozen()
    var tb = b.encoder.frozen()
    var frozen_a = ta.parameters()
    var frozen_b = tb.parameters()
    var oa = AdamW(a.parameters())
    var ob = AdamW(b.parameters())
    for _ in range(2):
        oa.zero_grad()
        ob.zero_grad()
        var y = ta.targets[.bfloat16](x, mask)
        var pred = a.predict[.bfloat16](x)
        var ref_y, ref_pred = reference(x, b, tb)
        assert_true(not y.requires_grad() and not ref_y.requires_grad())
        close(y, ref_y)
        close(pred, ref_pred)
        var loss = smooth_l1_loss(pred, y)
        var ref_loss = smooth_l1_loss(ref_pred, ref_y)
        close(loss, ref_loss)
        loss.backward()
        ref_loss.backward()
        oa.step()
        ob.step()
        for i in range(len(oa.params)):
            close(oa.params[i].grad(), ob.params[i].grad())
            close(oa.params[i], ob.params[i])
            close(oa.m[i], ob.m[i], 3e-7)
            close(oa.v[i], ob.v[i], 1e-8)
        update_ema(frozen_a, a.encoder.parameters(), 0.95)
        update_ema(frozen_b, b.encoder.parameters(), 0.95)
        for i in range(len(frozen_a)):
            close(frozen_a[i], frozen_b[i])
        close(ta[.bfloat16](x), block(product(x, tb.projection) + tb.position, tb.block))
    print("Mixed JEPA projections, gradients, AdamW and EMA PASS", d.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())

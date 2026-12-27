"""From image classification to prediction of masked image and video features."""

from std.testing import assert_equal, assert_true
from micromojo import Device, Linear, RNG, update_ema
from micromojo.nn import l1_loss, mse_loss, smooth_l1_loss
from jepa import BlockMask, MaskedPrediction, PatchEncoder, PatchGrid, patchify
from dense_jepa import DenseVideo
from jepa_actions import ActionPredictor
from lejepa import LeJEPA, local_crops
from ramp_common import BATCH, F32, I32, Model, Objective, probe, run_probe


struct PatchClassifier(Model):
    var encoder: PatchEncoder
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.encoder = PatchEncoder(PatchGrid(1, 4, 4), 12, 12, 2, device, rng)
        self.head = Linear(12, 3, device, rng)

    def __call__(self, x: F32) raises -> F32:
        return self.head(self.encoder(patchify(x, 2)).mean(1))

    def parameters(self) -> List[F32]:
        return self.encoder.parameters() + self.head.parameters()


def _advance(online: List[F32], frozen: List[F32], step: Int) raises:
    var decay = 0.9 if step == 0 else 0.95
    var before = [p.values() for p in frozen]
    update_ema(frozen, online, decay)
    for i in range(len(frozen)):
        var actual = frozen[i].values()
        var source = online[i].values()
        for j in range(len(actual)):
            var expected = decay * Float64(before[i][j]) + (1 - decay) * Float64(source[j])
            assert_true(abs(Float64(actual[j]) - expected) < 2e-6, "incorrect teacher update")


def _feature_probe(
    name: String, model: MaskedPrediction, x: F32, loss: Objective[.float32].Loss,
    *, redraw: Optional[PatchGrid] = None,
) raises:
    var teacher = model.encoder.frozen()
    var target = teacher.targets(x, model.mask)
    var online = model.encoder.parameters()
    var frozen = teacher.parameters()
    for i in range(len(frozen)):
        assert_true(not frozen[i].requires_grad())
        assert_equal(frozen[i].values(), online[i].values())

    var masks = RNG(418)

    def update(step: Int) raises {mut masks, imm}:
        _advance(online, frozen, step)
        if step == 0 and redraw:
            var before = model.mask.target.values()
            model.mask.resample_tubes(redraw.value(), 1, masks)
            assert_true(before != model.mask.target.values(), "expected a new set of strips")
        # Objective holds the same tensor handle. All finite differences for
        # the next step must use the same detached targets.
        var next = teacher.targets(x, model.mask)
        assert_true(not next.requires_grad() and next.device() == x.device())
        assert_true((next - target).square().sum().item() > 0, "stale teacher features")
        target.assign(next)

    run_probe(name, model, x, Objective(target, loss), update)


def _weighted_sum(terms: F32, weights: F32) raises -> F32:
    return (terms * weights).sum()


def _dense_video(device: Device, patches: F32, grid: PatchGrid, probes: List[Int]) raises:
    # Vary only the depth, then the supervised levels of that same stack.
    # Unlike masked-only prediction, the predictor must evaluate every row.
    var hidden: List[List[Int]] = [grid.quadrant(0), grid.quadrant(3)]
    var weights = F32([1, 0.2], [2], device)
    for number, depth, multi, name in [
        (55, 1, False, "V-JEPA 2.1 / weighted visible and masked patches"),
        (56, 4, False, "V-JEPA 2.1 / deeper encoder, final targets"),
        (57, 4, True, "V-JEPA 2.1 / three intermediate levels + final features"),
    ]:
        if probes and number not in probes:
            continue
        var rng = RNG(455)
        var model = DenseVideo(grid, hidden, 24, 12, 8, device, rng, depth=depth, multi=multi)
        var online = model.encoder.parameters()
        var frozen = model.teacher.parameters()

        def advance(step: Int) raises {imm}:
            _advance(online, frozen, step)

        run_probe(name, model, patches, Objective(weights, _weighted_sum), advance)


@fieldwise_init
struct _MultiCrop(Model):
    var network: LeJEPA
    var crops: F32
    var positions: F32

    def __call__(self, x: F32) raises -> F32:
        var z = self.network.project_crops(x, self.crops, self.positions)
        return self.network.loss(z, x.shape()[0])

    def parameters(self) -> List[F32]:
        return self.network.parameters()


def _views(device: Device, *, multi_crop: Bool = False) raises:
    var rng = RNG(712)
    var images = rng.uniform([6, 8, 8, 3], -1, 1, device, requires_grad=False)
    var flip = I32([Int32(7 - i) for i in range(8)], [8], device)
    var augmented = images.gather(flip, axis=2) * 0.8 + 0.1
    var views = F32.stack([patchify(images, 2), patchify(augmented, 2)])
    var model = LeJEPA(PatchGrid(1, 4, 4), 12, 12, 8, 16, device, rng)
    var weights = F32([0.95, 0.05], [2], device)

    var sketch = model.regularizer.copy()

    def redraw(step: Int) raises {mut rng, imm}:
        sketch.resample(rng)

    if multi_crop:
        # Keep the global views, weights and draws from probe 54.
        var positions = PatchGrid(1, 2, 2).positions(12, device)
        var multi = _MultiCrop(model^, local_crops(images, 2), positions^)
        run_probe(
            "LeJEPA / two global views and six local crops",
            multi, views, Objective(weights, _weighted_sum), redraw,
        )
        return

    run_probe(
        "LeJEPA / view consistency + sketched Gaussian regularization",
        model, views, Objective(weights, _weighted_sum), redraw,
    )


def _actions(device: Device, clip: F32, mut rng: RNG, probes: List[Int]) raises:
    # Each frame gets its own encoder attention. Joint video features
    # here would leak future observations into the causal predictor.
    var encoder = PatchEncoder(PatchGrid(1, 2, 2), 48, 12, 2, device, rng).frozen()
    var frames = encoder(patchify(clip.reshape([BATCH * 4, 8, 8, 3]), 4)).reshape([BATCH, 4, 4, 12])
    assert_true(not frames.requires_grad())
    var actions = rng.uniform([BATCH, 3, 7], -1, 1, device, requires_grad=False)
    var states = rng.uniform([BATCH, 3, 7], -1, 1, device, requires_grad=False)
    var next_frames = frames.narrow(1, 1, 3)
    for number, rollout in [(52, False), (53, True)]:
        if probes and number not in probes:
            continue
        var init = RNG(709)
        var predictor = ActionPredictor(actions, states, 4, 12, 8, device, init, rollout=rollout)
        run_probe(
            "V-JEPA 2-AC / three-step rollout" if rollout else "V-JEPA 2-AC / teacher-forced next frame",
            predictor, frames.narrow(1, 0, 1 if rollout else 3), Objective(next_frames, l1_loss[.float32]),
        )


def run_jepa(device: Device, probes: List[Int] = []) raises:
    """Run selected probes in ramp order, preserving the full run's random stream."""
    def take(number: Int) {imm} -> Bool:
        return not probes or number in probes

    var rng = RNG(174)
    var images = rng.uniform([BATCH, 8, 8, 3], -1, 1, device, requires_grad=False)
    # Initialize models using the shared RNG even when their steps are skipped.
    var classifier = PatchClassifier(device, rng)
    if take(46):
        probe("vision / patch Transformer + mean pooling", classifier, images, I32([0, 2], [BATCH], device), 3)
    var grid = PatchGrid(1, 4, 4)
    var x = patchify(images, 2)
    var single = BlockMask(device, grid.size(), [grid.quadrant(0), grid.quadrant(3)])
    # Keep student initialization, visible tokens and predictor width fixed
    # when replacing the pixel objective with a momentum feature target.
    var pixels = RNG(411)
    var features = RNG(411)
    if take(47):
        run_probe(
            "vision / asymmetric masked pixel reconstruction",
            MaskedPrediction(grid, single, 12, 12, 8, device, pixels, pixels=True),
            x, Objective(single.split_targets(single.select(x)), mse_loss[.float32]),
        )
    if take(48):
        _feature_probe(
            "I-JEPA / one target block + smooth L1",
            MaskedPrediction(grid, single, 12, 12, 8, device, features), x, smooth_l1_loss[.float32],
        )
    var rectangles: List[List[Int]] = [grid.quadrant(0) + grid.quadrant(3), grid.quadrant(2) + grid.quadrant(1)]
    var multi = BlockMask(device, grid.size(), rectangles, 2)
    var four = RNG()
    four.state = rng.state
    var shared = MaskedPrediction(grid, multi, 12, 12, 8, device, rng)
    if take(49):
        _feature_probe("I-JEPA / two predictions from shared context", shared, x, smooth_l1_loss[.float32])

    var clip = rng.uniform([BATCH, 4, 8, 8, 3], -1, 1, device, requires_grad=False)
    var video = patchify(clip, 2, 2)
    var space_time = PatchGrid(2, 4, 4)
    var tubes = BlockMask(
        device, space_time.size(),
        [space_time.quadrant(0) + space_time.quadrant(2), space_time.quadrant(3) + space_time.quadrant(0)],
    )
    var spatial = MaskedPrediction(space_time, tubes, 24, 12, 8, device, rng)
    if take(50):
        _feature_probe("V-JEPA / space-time tubelets + full-duration masks", spatial, video, l1_loss[.float32])
    var future = BlockMask(device, space_time.size(), [List(range(16, 32)) for _ in range(BATCH)])
    var temporal = MaskedPrediction(space_time, future, 24, 12, 8, device, rng)
    if take(51):
        _feature_probe("video / predict future tubelets from a visible prefix", temporal, video, l1_loss[.float32])
    if take(52) or take(53):
        _actions(device, clip, rng, probes)
    if take(54):
        _views(device)
    if take(55) or take(56) or take(57):
        _dense_video(device, video, space_time, probes)

    # Split each rectangle into two rows. Match probe 49's inputs, target
    # order and initialization while changing only the attention boundaries.
    var strips = BlockMask(device, grid.size(), rectangles, 4)
    var changing = RNG()
    changing.state = four.state
    if take(58):
        _feature_probe(
            "I-JEPA / four target strips with shared key and value projections",
            MaskedPrediction(grid, strips, 12, 12, 8, device, four), x, smooth_l1_loss[.float32],
        )
    if take(59):
        _feature_probe(
            "I-JEPA / resample four target strips between updates",
            MaskedPrediction(grid, strips, 12, 12, 8, device, changing), x, smooth_l1_loss[.float32], redraw=grid,
        )
    if take(60):
        _views(device, multi_crop=True)

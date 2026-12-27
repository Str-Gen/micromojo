"""A small V-JEPA 2-AC style predictor over frozen, per-frame visual features."""

from micromojo import Device, RNG
from micromojo.nn import layer_norm
from jepa import PatchGrid, VisionBlock, weight
from ramp_common import F32, Model


struct ActionPredictor(Model):
    """Predict next-frame features given an action and state at each time.

    A time step contains both condition tokens followed by the visual
    features. Attention can mix all tokens within a step and look back
    across steps. A rollout feeds predictions back with gradients intact.
    """

    var actions: F32
    var states: F32
    var action_proj: F32
    var state_proj: F32
    var visual_proj: F32
    var position: F32
    var block: VisionBlock
    var head: F32
    var patches: Int
    var rollout: Bool

    def __init__(
        out self, actions: F32, states: F32, patches: Int, width: Int, hidden: Int,
        device: Device, mut rng: RNG, *, rollout: Bool = False,
    ) raises:
        var a = actions.shape()
        var s = states.shape()
        if len(a) != 3 or len(s) != 3 or a[0] != s[0] or a[1] != s[1] or min(a[0], a[1], patches) < 1:
            raise Error("expected actions and states with matching nonempty batch and time axes")
        if actions.device() != device or states.device() != device:
            raise Error("actions, states and weights must share one device")
        self.actions = actions.copy()
        self.states = states.copy()
        self.action_proj = weight(a[2], hidden, device, rng)
        self.state_proj = weight(s[2], hidden, device, rng)
        self.visual_proj = weight(width, hidden, device, rng)
        self.position = PatchGrid(a[1], 1, patches + 2).positions(hidden, device).reshape([a[1], patches + 2, hidden])
        self.block = VisionBlock(hidden, 2, device, rng)
        self.head = weight(hidden, width, device, rng)
        self.patches = patches
        self.rollout = rollout

    def _predict(self, frames: F32) raises -> F32:
        var b, t = frames.shape()[0], frames.shape()[1]
        var step, hidden = self.patches + 2, self.head.shape()[0]
        var actions = self.actions.narrow(1, 0, t) @ self.action_proj
        var states = self.states.narrow(1, 0, t) @ self.state_proj
        var tokens = F32.cat([
            actions.reshape([b, t, 1, hidden]), states.reshape([b, t, 1, hidden]), frames @ self.visual_proj,
        ], axis=2)
        var x = (tokens + self.position.narrow(0, 0, t)).reshape([b, t * step, hidden])
        var y = self.block(x, x, causal_block=step).reshape([b, t, step, hidden])
        return layer_norm(y.narrow(2, 2, self.patches)) @ self.head

    def __call__(self, x: F32) raises -> F32:
        var b, steps = self.actions.shape()[0], self.actions.shape()[1]
        var length = 1 if self.rollout else steps
        if x.shape() != [b, length, self.patches, self.visual_proj.shape()[0]]:
            raise Error("expected the first frame for a rollout or one input frame per action")
        if not self.rollout:
            return self._predict(x)
        var history = x.copy()
        for t in range(steps):
            var prediction = self._predict(history).narrow(1, t, 1)
            history = F32.cat([history.copy(), prediction^], axis=1)
        return history.narrow(1, 1, steps)

    def parameters(self) -> List[F32]:
        var params: List[F32] = [self.action_proj.copy(), self.state_proj.copy(), self.visual_proj.copy()]
        params.extend(self.block.parameters())
        params.append(self.head.copy())
        return params^

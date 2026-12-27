"""A small V-JEPA 2-AC style predictor over frozen, per-frame visual features."""

from micromojo import Device, RNG
from micromojo.nn import KVCache, layer_norm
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

    def _rollout(self, first: F32, *, preallocate: Bool = True) raises -> F32:
        """Project each step once. Preserve all gradient paths through the prefix."""
        var conditions = F32.stack([self.actions @ self.action_proj, self.states @ self.state_proj], 2)
        var frame = first.select(1, 0)
        var keys: Optional[F32] = None
        var values: Optional[F32] = None
        var cache: Optional[KVCache] = None
        if preallocate and not first.device().grad_enabled():
            cache = KVCache(
                first.shape()[0], (self.patches + 2) * self.actions.shape()[1], self.head.shape()[0], first.device(),
            )
        var predictions = List[F32]()
        for t in range(self.actions.shape()[1]):
            var tokens = F32.cat([conditions.select(1, t), frame @ self.visual_proj], 1)
            var x = tokens + self.position.select(0, t)
            var h = layer_norm(x)
            var k = h @ self.block.k
            var v = h @ self.block.v
            # Every key in the prefix is visible to the last frame. Only
            # its visual queries contribute to the next prediction.
            var q = h.narrow(1, 2, self.patches) @ self.block.q
            var residual = x.narrow(1, 2, self.patches)
            var y: F32
            if cache:
                cache.value().append(k, v)
                y = self.block.finish(residual, cache.value().attend(q, heads=self.block.heads))
            else:
                # Functional appends keep earlier buffers alive for backward.
                if t:
                    k = F32.cat([keys.value().copy(), k^], 1)
                    v = F32.cat([values.value().copy(), v^], 1)
                y = self.block.attend(residual, q, k, v)
                keys = k^
                values = v^
            frame = layer_norm(y) @ self.head
            predictions.append(frame.copy())
        return F32.stack(predictions, 1)

    def __call__(self, x: F32) raises -> F32:
        var b, steps = self.actions.shape()[0], self.actions.shape()[1]
        var length = 1 if self.rollout else steps
        if x.shape() != [b, length, self.patches, self.visual_proj.shape()[0]]:
            raise Error("expected the first frame for a rollout or one input frame per action")
        return self._rollout(x) if self.rollout else self._predict(x)

    def parameters(self) -> List[F32]:
        var params: List[F32] = [self.action_proj.copy(), self.state_proj.copy(), self.visual_proj.copy()]
        params.extend(self.block.parameters())
        params.append(self.head.copy())
        return params^

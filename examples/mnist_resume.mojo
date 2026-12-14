"""Save a LinearModel between AdamW updates. OneCycle uses the next update index."""

from std.memory import bitcast
from micromojo import AdamW, Device, LAMB, OneCycle, RNG, Tensor, cross_entropy
from mnist import F32, LinearModel


struct LinearTraining(Movable):
    var model: LinearModel
    var opt: LAMB
    var cycle: OneCycle
    var step: Int
    var rng: RNG

    def __init__(out self, device: Device, steps: Int, seed: Int) raises:
        self.rng = RNG(seed)
        self.model = LinearModel(device, self.rng)
        self.opt = AdamW(self.model.parameters(), weight_decay=0)
        self.cycle = OneCycle(steps, 3e-3)
        self.step = 0
        self.cycle.apply(self.opt, 0)

    def update(mut self, images: F32, labels: Tensor[.int32]) raises -> F32:
        self.cycle.apply(self.opt, self.step)
        self.opt.zero_grad()
        var loss = cross_entropy(self.model(images), labels)
        loss.backward()
        self.opt.step()
        self.step += 1
        return loss.detach()

    def _buffers(self) -> List[F32]:
        var buffers = self.model.parameters()
        buffers.extend(self.opt.m.copy())
        buffers.extend(self.opt.v.copy())
        return buffers^

    def _header(self) -> String:
        # Fixed parameter order for this model. Reject incompatible optimizer/schedule settings.
        ref c = self.cycle
        ref o = self.opt
        var header = String(t"mnist-v1 weight,bias params,m,v {o.adam} {o.b2} {o.eps} {o.weight_decay}")
        header += String(t" {c.total_steps} {c.peak_step} {c.anneal_step} {c.max_lr} {c.initial_lr} {c.final_lr}")
        header += String(t" {c.max_momentum} {c.min_momentum}")
        for t in self._buffers():
            header += String(t" {t.dtype}{t.shape()}")
        return header^

    def save(self, path: String) raises:
        # Store integer bit patterns so text formatting cannot round a moment or beta product.
        var data = self._header()
        data += String(t"\n{self.step}\n{bitcast[.int64](self.rng.state)}")
        for product in [self.opt.b1_t, self.opt.b2_t]:
            data += String(t"\n{bitcast[.int64](product)}")
        for t in self._buffers():
            for value in t.values():
                data += String(t"\n{bitcast[.uint32](value)}")
        with open(path, "w") as f:
            f.write(data)

    def load(mut self, path: String) raises:
        var data: String
        with open(path, "r") as f:
            data = f.read()
        var fields = data.split("\n")
        var buffers = self._buffers()
        var count = 5
        for t in buffers:
            count += t.numel()
        if len(fields) != count or fields[0] != self._header():
            raise Error("incompatible MNIST checkpoint")
        var step = Int(fields[1])
        if step < 0 or step > self.cycle.total_steps:
            raise Error("invalid update index")
        var state = bitcast[.uint64](Int64(Int(fields[2])))
        var b1_t = bitcast[.float64](Int64(Int(fields[3])))
        var b2_t = bitcast[.float64](Int64(Int(fields[4])))
        if not (b1_t >= 0 and b1_t <= 1 and b2_t >= 0 and b2_t <= 1):
            raise Error("invalid AdamW beta products")
        var staged = List[F32]()
        var cursor = 5
        for t in buffers:
            var values = List[Float32](capacity=t.numel())
            for _ in range(t.numel()):
                var bits = Int(fields[cursor])
                if bits < 0 or bits > 0xFFFFFFFF:
                    raise Error("invalid FP32 word")
                values.append(bitcast[.float32](UInt32(bits)))
                cursor += 1
            staged.append(F32(values, t.shape(), t.device()))

        # Commit only after checking every buffer, preserving existing parameter handles.
        for i in range(len(buffers)):
            buffers[i].assign(staged[i])
        self.opt.zero_grad()
        self.step = step
        self.rng.state = state
        self.opt.b1_t = b1_t
        self.opt.b2_t = b2_t
        self.cycle.apply(self.opt, max(0, step - 1))

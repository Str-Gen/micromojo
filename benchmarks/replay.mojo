"""Run the same resident workloads using optional MAX device graphs."""

from std.memory import ArcPointer
from std.time import perf_counter_ns
from micromojo import AdamW, Device
from steps import F, Workload, report, save, save_update, sweep, windows


def measure(device: Device, name: String, batch: Int, train: Bool, reps: Int, output: String) raises:
    var model = Workload(name, batch, device, train)
    var mode = "train" if train else "infer"
    var label = String(t"{name},{batch},{mode}")
    var result = ArcPointer(List[F]())

    def compute() raises {imm}:
        var pred = model.scores() if train else model.forward()
        if pred.requires_grad() != train or pred.device() != device:
            raise Error("wrong tracking or device")
        # Host code binds these views once. Replay writes the same storage.
        result[].append(pred.detach())
        if train:
            var loss = model.objective(pred)
            result[].append(loss.detach())
            loss.backward()

    device.synchronize()
    var begin = perf_counter_ns()
    var graph = device.capture(compute)
    var setup = perf_counter_ns() - begin
    if train:
        var opt = AdamW(model.weights, lr=1e-4)

        def update() raises {mut opt, imm}:
            # Empty gradient slots at capture make every replay overwrite
            # them. The optimizer advances its host beta powers on each step.
            graph.replay()
            opt.step()

        if output:
            for i in range(1, 3):
                update()
                save_update(output, model, result[][0], result[][1], opt, i)
            return
        windows(device, label, reps, update, setup)
        report(label, model, model.forward())
    else:
        def predict() raises {imm}:
            graph.replay()

        if output:
            predict()
            save(String(t"{output}/{name}-infer-{batch}.bin"), result[])
            return
        windows(device, label, reps, predict, setup)
        report(label, model, result[][0])


def main() raises:
    sweep[measure](Device.gpu(cache_bytes=128 << 20), 1)

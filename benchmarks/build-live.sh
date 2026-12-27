#!/usr/bin/env bash
# Instrument the two allocation sites in a private copy. No library build flags.
set -euo pipefail
src=$(mktemp -d)
trap 'rm -rf -- "$src"' EXIT
mkdir -p build
cp -R micromojo "$src/"
cp benchmarks/{live,attention,steps,jepa_steps}.mojo "$src/"
sed -e '/^from std.atomic/i\
from live import Live
' -e '/^    var _state: ArcPointer/i\
    var live: ArcPointer[Live]
' -e '/^        self._state = ArcPointer/i\
        self.live = ArcPointer(Live())
' -e 's/return ArcPointer(self.alloc\[dt\](n))/return self.live[].watch(ArcPointer(self.alloc[dt](n)))/' \
    micromojo/device.mojo >"$src/micromojo/device.mojo"
sed 's/ArcPointer(device.upload(values))/device.live[].watch(ArcPointer(device.upload(values)))/' \
    micromojo/tensor.mojo >"$src/micromojo/tensor.mojo"
cat >"$src/measure.mojo" <<'MOJO'
from std.sys import argv
from micromojo import AdamW, Device
from steps import Workload, sweep
import attention
import jepa_steps


def steps(d: Device, name: String, batch: Int, train: Bool, reps: Int, output: String) raises:
    def run() raises {imm}:
        var model = Workload(name, batch, d, train)
        if train:
            var opt = AdamW(model.weights, lr=1e-4)
            for _ in range(2):
                opt.zero_grad()
                model.loss(model.forward()).backward()
                opt.step()
        else:
            _ = model.forward()

    run()
    d.synchronize()
    var mode = "train" if train else "infer"
    d.live[].report(String(t"{name},{batch},{mode}"))


def main() raises:
    var args = argv()
    if (len(args) not in (2, 3) or (args[1] != "cpu" and args[1] != "gpu")
        or (len(args) == 3 and args[2] != "jepa")):
        raise Error("usage: live cpu|gpu [jepa]")
    var d = Device(gpu=args[1] == "gpu")
    if len(args) == 3:
        for side in [8, 14, 24, 32]:
            for mode in ["encoder", "predict", "train"]:
                for full in [False, True]:
                    if full and mode == "encoder":
                        continue
                    jepa_steps.measure(d, side, 4, mode, full, False, 0, "")
                    d.synchronize()
                    var variant = "unmasked" if mode == "encoder" else "full" if full else "selected"
                    d.live[].report(String(t"{mode},4,{side * side},{variant}"))
        return
    sweep[steps](d, 2)
    for length in [512, 1024, 2048]:
        for method in ["dense", "online", "causal", "window"]:
            attention.run(d, length, method, True, True, report=False)
            d.live[].report(String(t"{method},{length},vjp"))
MOJO
mojo build -O3 -I "$src" -I examples "$@" "$src/measure.mojo" -o build/live

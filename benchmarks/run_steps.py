"""Reproduce the short step sweep on one device. See steps.md for build and verification."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def schedule(profile, binaries, mixed, replay_before=None):
    cuda = profile in ("rtx", "cuda")
    gpu = cuda or profile == "metal"
    target = "gpu" if gpu else "cpu"
    suffix = "-bf16" if mixed else ""
    steps = binaries / ("steps" + suffix)
    settings = {}
    if not gpu:
        settings = dict(MODULAR_ENABLE_AFFINITY="false" if profile == "intel" else "true",
                        MODULAR_THREAD_BUSY_WAIT_US="0" if profile == "m2cpu" else "2000")
        yield "before-default", [binaries / "steps-before", target], {}
        yield "default", [steps, target], {}
    if not mixed:
        yield "before", [binaries / "steps-before", target], settings
    yield "eager", [steps, target], settings
    if cuda:
        if replay_before:
            yield "before-replay", [replay_before], {}
        yield "replay", [binaries / ("replay" + suffix)], {}

    def reference(engine, opt, threads):
        cmd = [sys.executable, "benchmarks/reference.py", engine, target, "--optimizer", opt]
        if mixed:
            cmd.append("--bf16")
        return (f"{engine}-{opt}-{threads}", cmd,
                dict(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads)))

    if not mixed:
        env = dict(PYTHONPATH=os.getenv("TINYGRAD", "../tinygrad"))
        if profile == "rtx":
            runtime = Path(".pixi/envs/bench").resolve()
            env.update(LD_LIBRARY_PATH=str(runtime / "lib"), PATH=f"{runtime / 'bin'}:{os.environ['PATH']}")
        elif profile == "cuda":
            # Use the caller's CUDA toolkit, including its tinygrad backend.
            env.update(DEV=os.getenv("DEV", "CUDA"))
        for opt in ("auto", "fused"):
            yield f"tinygrad-{opt}", [sys.executable, "benchmarks/reference.py", "tinygrad",
                                     target, "--optimizer", opt], env
    if cuda:
        threads = int(os.getenv("OMP_NUM_THREADS", "8")) if profile == "cuda" else 8
        for kind in ("graph", "torch", "compile", "compile-graph"):
            for opt in ("auto", "fused", "foreach"):
                if opt != "foreach" or kind.endswith("graph"):
                    yield reference(kind, opt, threads)
    elif profile == "metal":
        for opt in ("auto", "foreach", "fused"):
            yield reference("torch", opt, 4)
        yield reference("compile", "auto", 4)
    elif profile == "cpu":
        # A scheduler may grant fewer cores than the machine profiles.
        threads = int(os.getenv("OMP_NUM_THREADS", "1"))
        if threads < 1:
            raise ValueError("use a positive OMP_NUM_THREADS")
        for opt in ("auto", "fused"):
            for count in sorted({1, threads}):
                yield reference("torch", opt, count)
            yield reference("compile", opt, threads)
    else:
        for thread in ([1, 4, 8] if profile == "m2cpu" else [1, 4, 8, 16]):
            for opt in ("auto", "fused"):
                yield reference("torch", opt, thread)
        yield reference("compile", "auto", 8)
        yield reference("compile", "fused", 4)
        if profile == "ryzen":
            yield reference("compile", "fused", 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["cpu", "ryzen", "intel", "m2cpu", "rtx", "cuda", "metal"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("build"))
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--reps", type=int, default=2, help="steps per synchronized window")
    parser.add_argument("--replay-before", type=Path, help="optional CUDA replay baseline executable")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--only", choices=["references", "candidate"])
    args = parser.parse_args()
    if min(args.trials, args.reps) < 1:
        parser.error("use positive trial and repetition counts")
    if (args.bf16 or args.replay_before) and args.profile not in ("rtx", "cuda"):
        parser.error("use a CUDA profile for BF16 or replay")
    out = args.out / args.profile / ("bf16" if args.bf16 else "fp32")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTORCH_ENABLE_MPS_FALLBACK="0", ALLOW_TF32="0", PARALLEL="4")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    for key in ("MODULAR_ENABLE_AFFINITY", "MODULAR_THREAD_BUSY_WAIT_US", "DEV"):
        env.pop(key, None)
    runs = list(schedule(args.profile, args.bin, args.bf16, args.replay_before))
    for trial in range(1, args.trials + 1):
        for name, cmd, settings in runs:
            group = "references" if cmd[0] == sys.executable else "candidate"
            if args.only and group != args.only:
                continue
            path = out / f"{name}.{trial}.csv"
            print(path, flush=True)
            reps = ["--reps", str(args.reps)] if group == "references" else [str(args.reps)]
            data = subprocess.check_output(cmd + reps, env=env | settings)
            if data.count(b",loss,") != 15:
                raise ValueError(f"{name} returned incomplete data")
            path.write_bytes(data)
        # Reverse the order, then rotate the starting point for the next pair.
        runs.reverse()
        if trial % 2 == 0:
            runs = runs[len(runs)//2:] + runs[:len(runs)//2]


if __name__ == "__main__":
    main()

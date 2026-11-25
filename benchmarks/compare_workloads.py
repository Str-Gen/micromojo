# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Measure checked CPU workloads in fresh processes on Linux."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT / "tests"))


def classifier_reference():
    from tinygrad.helpers import Context
    from compare_tinygrad import INPUTS, read_inputs, reference_case

    case = "offline_classifier"
    with Context(DEV="CPU"):
        for name, result in reference_case(read_inputs(INPUTS), case).items():
            print(f"{case}.{name}\t{json.dumps(result, allow_nan=False)}")


def transformer_reference(path, prompt):
    from tinygrad.helpers import Context
    from tinygrad.llm.cli import SimpleTokenizer
    from tinygrad.llm.model import Transformer
    from compare_gguf import logits

    with Context(DEV="CPU"):
        model, metadata = Transformer.from_gguf(path, max_context=24, realize=True)
        ids = SimpleTokenizer.from_gguf_kv(metadata).encode(prompt)
        print(json.dumps({
            "tokens": ids,
            "prefill": logits(model, ids, 0),
            "decode1": logits(model, [121], len(ids)),
            "decode2": logits(model, [122], len(ids) + 1),
        }, allow_nan=False))


def measure(meter, command, output, env=None):
    metrics = output.with_suffix(".metrics")
    with output.open("wb") as stdout:
        subprocess.run([meter, metrics, *command], cwd=ROOT, env=env, stdout=stdout, check=True)
    wall_ms, peak_rss_kib = metrics.read_text().split()
    return {"wall_ms": float(wall_ms), "peak_rss_kib": int(peak_rss_kib)}


def compare_classifier(actual, expected):
    from compare_tinygrad import compare_case, parse_mojo

    case = "offline_classifier"
    compare_case(case, parse_mojo(actual, (case,))[case],
                 parse_mojo(expected, (case,))[case], "CPU")


def compare_transformer(actual, expected):
    from compare_gguf import close

    actual, expected = json.loads(actual), json.loads(expected)
    if actual.keys() != expected.keys() or actual["tokens"] != expected["tokens"]:
        raise AssertionError("transformer token IDs or output fields differ")
    for field in ("prefill", "decode1", "decode2"):
        close(actual[field], expected[field], field)


def summarize(samples):
    return {
        "median_wall_ms": median(sample["wall_ms"] for sample in samples),
        "median_peak_rss_kib": median(sample["peak_rss_kib"] for sample in samples),
        "samples": samples,
    }


def benchmark(workspace, mojo, repetitions):
    from compare_gguf import PROMPT, write_model
    from compare_tinygrad import INPUTS

    meter = workspace / "measure"
    subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", str(ROOT / "benchmarks/measure.c"),
                    "-o", meter], cwd=ROOT, check=True)
    write_model(workspace, "llama")
    archive = workspace / "llama.gguf"
    runner = [sys.executable, "-B", str(SCRIPT)]
    workloads = {
        "classifier": (
            "tests/run_fixtures.mojo", [str(INPUTS), "cpu", "offline_classifier"],
            [], compare_classifier,
        ),
        "transformer": (
            "benchmarks/transformer.mojo", [str(archive), PROMPT],
            [str(archive), PROMPT], compare_transformer,
        ),
    }
    report = {}
    for name, (source, native_args, oracle_args, compare) in workloads.items():
        binary = workspace / name
        compile_output = workspace / f"{name}.build.log"
        build = measure(meter, [*mojo, "build", "-I", str(ROOT), str(ROOT / source),
                                "-o", str(binary)], compile_output)
        spec = {
            "mojograd_aot": ([str(binary), *native_args], []),
            "tinygrad_cold_cache": ([*runner, "_reference", name, *oracle_args], []),
            "tinygrad_warm_cache": ([*runner, "_reference", name, *oracle_args], []),
        }
        for sample in range(repetitions):
            outputs = {}
            for implementation, (command, samples) in spec.items():
                environment = os.environ.copy()
                if implementation.startswith("tinygrad"):
                    cache = sample if implementation == "tinygrad_cold_cache" else 0
                    environment.update(CACHEDB=str(workspace / f"{name}-{cache}.db"),
                                       HALF="1", CACHELEVEL="2")
                path = workspace / f"{implementation}.out"
                samples.append(measure(meter, command, path, environment))
                outputs[implementation] = path.read_text()
            for cache in ("cold", "warm"):
                compare(outputs["mojograd_aot"], outputs[f"tinygrad_{cache}_cache"])
        report[name] = {"mojograd_build": build} | {
            implementation: summarize(samples) for implementation, (_, samples) in spec.items()
        }
    return report


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "_reference":
        if sys.argv[2] == "classifier":
            classifier_reference()
        elif sys.argv[2] == "transformer":
            transformer_reference(*sys.argv[3:])
        else:
            raise SystemExit("unknown reference workload")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "pixi.toml",
                        help="Pixi manifest for the locked Mojo/MAX environment")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if sys.platform != "linux" or args.repetitions < 1:
        parser.error("requires Linux and at least one repetition")
    if version("tinygrad") != "0.14.0":
        parser.error("the oracle requires tinygrad 0.14.0")
    mojo = ["pixi", "run", "--locked", "--manifest-path", str(args.manifest.resolve()), "mojo"]
    with TemporaryDirectory(prefix="mojograd-workloads-") as directory:
        result = {
            "python": sys.version.split()[0],
            "tinygrad": version("tinygrad"),
            "mojo": subprocess.check_output([*mojo, "--version"], cwd=ROOT, text=True).strip(),
            "repetitions": args.repetitions,
            "workloads": benchmark(Path(directory), mojo, args.repetitions),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

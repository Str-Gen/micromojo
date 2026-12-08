"""Replay precisely mapped tinygrad tests and record per-test evidence as TSV.

Run it with the checkout's own env: tinygrad/.venv/bin/python scripts/replay_upstream.py OUTPUT
"""

import argparse
import csv
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from inventory_tinygrad import CHECKOUT, REPORT, oracle_source

# These modules exercise their own runtime or compiler. Run them under
# the indicated default device rather than treating a CPU run as evidence.
MODULE_TARGETS = {
    "test/device/test_amd_llvm.py": {"AMD"},
    "test/device/test_hcq.py": {"AMD", "NV", "QCOM"},
    "test/null/test_schedule.py": {"NULL"},
    "test/unit/test_cpu.py": {"CPU"},
}

# TestDType's setUpClass skips the base class. These subclasses cover the
# concrete types in the local matrix and inherit the mapped test methods.
DTYPE_CLASSES = (
    "TestBoolDType", "TestInt8DType", "TestInt16DType", "TestInt32DType", "TestInt64DType",
    "TestUint8DType", "TestUint16DType", "TestUint32DType", "TestUint64DType",
    "TestHalfDType", "TestBFloat16Type", "TestFloatDType", "TestDoubleDType",
)


def mappings():
    with REPORT.open(newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if all(row[key] != "-" for key in ("mojo", "local_test", "upstream_test")):
                yield row


def executable_tests(spec):
    suite, _, name = spec.partition("::")
    if suite == "test/backend/test_dtype.py" and name.startswith("TestDType."):
        return [f"{suite}::{cls}.{name.split('.', 1)[1]}" for cls in DTYPE_CLASSES]
    return [spec]


def pytest_outcomes(path):
    results = defaultdict(list)
    if path.exists():
        for case in ET.parse(path).iter("testcase"):
            name = case.attrib["name"]
            # Match parametrized instances back to their exact mapped method.
            if "file" not in case.attrib:
                continue  # Pytest can emit synthetic entries for collection errors.
            module = case.attrib["file"].removesuffix(".py").replace("/", ".")
            owner = case.attrib["classname"].removeprefix(module).lstrip(".")
            key = ".".join(filter(None, (owner, name.split("[", 1)[0])))
            events = [(event.tag, event.get("message", "")) for event in case
                      if event.tag in ("failure", "error", "skipped")]
            results[key].extend(events or [("pass", "")])
    return results


def replay(source, output, device, timeout, selected_suites):
    links = defaultdict(list)
    for row in mappings():
        for spec in executable_tests(row["upstream_test"]):
            links[spec].append(row)
    suites = defaultdict(set)
    for spec in links:
        suite, _, name = spec.partition("::")
        if name:
            suites[suite].add(name)
    if unknown := set(selected_suites) - suites.keys():
        raise ValueError(f"unmapped suites: {', '.join(sorted(unknown))}")
    if selected_suites:
        suites = {suite: suites[suite] for suite in selected_suites}
        links = {spec: rows for spec, rows in links.items() if spec.partition("::")[0] in suites}

    results = {}
    logs = output / "upstream"
    logs.mkdir()
    env = os.environ | {
        "DEV": device,
        "PYTHONPATH": str(source),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "CACHEDB": str(output / "upstream-cache.db"),
        "XDG_CACHE_HOME": str(output / "cache"),
    }
    for suite, names in sorted(suites.items()):
        if suite in MODULE_TARGETS and device not in MODULE_TARGETS[suite]:
            for name in names:
                results[f"{suite}::{name}"] = ("unrun", "target: " + ", ".join(sorted(MODULE_TARGETS[suite])))
            continue
        prefix = logs / suite.removeprefix("test/").removesuffix(".py")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        xml_path = prefix.with_suffix(".xml")
        selections = [f"{suite}::{name.replace('.', '::')}" for name in sorted(names)]
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "-o", "junit_family=xunit1", "--junitxml", str(xml_path), *selections]
        with prefix.with_suffix(".log").open("w") as log:
            print(f"{device} {suite} ({len(names)} selected)", flush=True)
            try:
                process = subprocess.run(cmd, cwd=source, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, timeout=timeout, check=False)
                exit_code = process.returncode
                missing = f"no test result (pytest exit {process.returncode})"
            except subprocess.TimeoutExpired:
                exit_code = None
                missing = f"suite exceeded {timeout}s"
        try:
            tests = pytest_outcomes(xml_path)
        except ET.ParseError:
            tests = {}
            missing = "pytest left an incomplete JUnit report"
        recorded_failure = any(status in ("error", "failure")
                               for cases in tests.values() for status, _ in cases)
        for name in names:
            cases = tests.get(name, [])
            counts = Counter(status for status, _ in cases)
            status = next((status for status in ("error", "failure", "skipped", "pass") if counts[status]), "missing")
            details = ", ".join(f"{count} {event}" for event, count in sorted(counts.items()))
            messages = sorted({message for _, message in cases if message})
            if status == "pass" and exit_code != 0 and not (exit_code == 1 and recorded_failure):
                status = "missing"
                messages.append(f"suite did not complete successfully (pytest exit {exit_code})")
            results[f"{suite}::{name}"] = (status, ", ".join([details, *messages]) if cases else missing)
    with (output / "upstream.tsv").open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(("upstream_test", "default_device", "status", "detail", "inventory_ids"))
        for spec in sorted(links):
            status, detail = results.get(spec, ("unrun", "suite link has no exact test ID"))
            ids = ",".join(row["id"] for row in links[spec])
            writer.writerow((spec, device, status, " ".join(detail.split()), ids))
    counts = Counter(results.get(spec, ("unrun", ""))[0] for spec in links)
    print(f"{device} {dict(sorted(counts.items()))} ({output / 'upstream.tsv'})")
    return any(counts[status] for status in ("error", "failure", "missing"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new report directory")
    parser.add_argument("--source", type=Path, default=CHECKOUT, help="tinygrad source tree (default: the local checkout)")
    parser.add_argument("--device", default="CPU", help="tinygrad runtime (default CPU)")
    parser.add_argument("--suite", action="append", default=[], help="restrict replay to a mapped test file")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per upstream module")
    args = parser.parse_args()
    source = args.source.resolve()
    oracle_source(source)
    output = args.output.resolve()
    output.mkdir()
    return replay(source, output, args.device, args.timeout, args.suite)


if __name__ == "__main__":
    sys.exit(main())

"""Reproduce the paper studies using only the archived measurements."""

import argparse
import csv
import contextlib
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {p.name[3:]: p for p in sorted((ROOT / "experiments").glob("0[1-7]_*"))}
AUDIT = ROOT / "tests/audit"
RESULTS = ROOT / "results"


def run(*args):
    """Use a fresh interpreter to isolate the study-specific CUDA and CPU modules."""
    cmd = [sys.executable, "-B", *map(str, args)]
    job = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(job.stdout, end="", flush=True)
    job.check_returncode()
    return job.stdout


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files():
    inputs = (ROOT / "data/checksums.sha256").read_text().splitlines()
    for line in inputs:
        expected, name = line.split("  ", 1)
        if sha(ROOT / name) != expected:
            raise ValueError(f"Changed input or reference result: {name}")
    print(f"Checked {len(inputs)} archived inputs and reference files.", flush=True)


def same(path, reference):
    if path.read_bytes() != reference.read_bytes():
        raise ValueError(f"Recomputed {path.name} differs from {reference}")


def compare_values(actual, expected, location):
    """Allow floating-point library roundoff but keep counts and categories exact."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), location
        for key in expected:
            compare_values(actual[key], expected[key], f"{location}/{key}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_values(a, b, f"{location}/{i}")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-14), location
    else:
        assert actual == expected, location


def read_table(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())

    def scalar(text):
        if text.isdecimal():
            return int(text)
        try:
            return float(text)
        except ValueError:
            return text

    with path.open(newline="") as stream:
        return [{k: scalar(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def timing(folder):
    run(STUDIES["gpu_timing"] / "validate.py", folder)
    files = (
        "summary.json",
        "bounds.json",
        "combined.json",
        "rates.csv",
        "fixed_rates.csv",
        "audit.csv",
        "fixed_audit.csv",
        "recalibration.csv",
        "costs.csv",
    )
    for filename in files:
        compare_values(
            read_table(folder / filename), read_table(RESULTS / "gpu_timing" / filename), filename
        )
    print("All nine timing tables and summaries agree.")


def design(spec, inputs, out):
    run("-m", "ied.cli", "design", spec, inputs, "--out", out)
    report = json.loads((out / "report.json").read_text())
    for mode, value in (("fixed", 3), ("switch", 2)):
        b = report["minimum"][mode]
        assert b["low"] == b["high"] == value, (mode, b)


def qick(folder):
    study = STUDIES["qick"]
    data = ROOT / "data/qick/frozen"
    ref = RESULTS / "qick"
    run(study / "check.py")
    run(AUDIT / "check_qick.py", "--holdout")
    run(AUDIT / "check_qick_ci.py")
    design(data / "method.json", data / "calibration.csv", folder / "calibration")
    frozen = ref / "integration/frozen.json"
    same(folder / "calibration/frozen.json", frozen)
    run(
        "-m",
        "ied.cli",
        "validate",
        frozen,
        ref / "observed/test.csv",
        "--out",
        folder / "holdout",
        "--expected-sha256",
        sha(frozen),
    )
    for stage, source in [("calibration", "integration"), ("holdout", "bridge")]:
        for table in ("scores.csv", "decision.csv"):
            compare_values(
                read_table(folder / stage / table), read_table(ref / source / table), table
            )


def fermi(folder):
    study = STUDIES["fermi_gbm"]
    ref = RESULTS / "fermi_gbm/fermi"
    run(AUDIT / "check_fermi.py", "--holdout")
    run(study / "fermi/bridge.py", folder / "inputs")
    for filename in ("plan.json", "counts.csv"):
        same(folder / "inputs" / filename, ref / "method_input" / filename)
    design(folder / "inputs/plan.json", folder / "inputs/counts.csv", folder / "design")
    run(study / "fermi/bit_optimum.py", folder)
    same(folder / "posthoc_bounds.csv", ref / "supplement/posthoc_bounds.csv")
    run(AUDIT / "check_supplement.py")
    run(study / "crossyear/verify.py")
    for name in (
        "test_policy",
        "certify",
        "replicate",
        "review",
        "references",
        "region",
        "inspect_background",
    ):
        flags = ["--verify"] if name == "inspect_background" else []
        run(study / "robust" / f"{name}.py", *flags)


def verify(name):
    study = STUDIES[name]
    with tempfile.TemporaryDirectory(prefix="ied-") as work:
        if name == "growth_law":
            run(study / "audit.py")
        elif name == "gpu_timing":
            timing(Path(work))
        elif name == "gpu_power":
            run(study / "analyze.py", "check")
            run(study / "check_power.py")
        elif name == "fermi_gbm":
            fermi(Path(work))
        elif name == "qick":
            qick(Path(work))
        else:
            transcript = run(study / "verify.py")
            assert transcript == (RESULTS / name / "verification.txt").read_text(), name


def main():
    if not __debug__:
        raise SystemExit("Reproduction requires assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", choices=[*STUDIES, "all"], default="all")
    selected = parser.parse_args().study
    verify_files()
    names = list(STUDIES) if selected == "all" else [selected]
    logs = ROOT / "build/verification"
    logs.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"Checking {name:16}", end=" ", flush=True)
        log = logs / f"{name}.log"
        try:
            with log.open("w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
                verify(name)
        except Exception:
            print("FAILED", flush=True)
            print(log.read_text(encoding="utf-8"), file=sys.stderr)
            raise
        print(f"ok    {log.relative_to(ROOT)}", flush=True)
    print("All selected results agree with the reference calculations.")


if __name__ == "__main__":
    main()

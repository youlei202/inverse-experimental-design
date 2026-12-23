"""Use the published command line on previously unseen labelled records."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.check_inputs import provide
from audit.new_cases import F, PLANS


def command(action, plan, data, out, succeeds=True, extra=()):
    p = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ied.cli",
            action,
            str(plan),
            str(data),
            "--out",
            str(out),
            *extra,
        ],
        cwd=out.parent,
        env=dict(os.environ, PYTHONPATH=""),
        capture_output=True,
        text=True,
    )
    if not succeeds:
        assert p.returncode and "Traceback" not in p.stderr, p.stderr
        return
    assert p.returncode == 0, (p.returncode, p.stderr)
    expected = ["report.json", "summary.md", "scores.csv", "decision.csv", "SHA256SUMS"]
    if action == "design":
        expected.extend(("mapping.csv", "frontier.csv", "frozen.json"))
    assert all((out / item).is_file() for item in expected)
    return json.loads((out / "report.json").read_text())


def run():
    cases = 0
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for operation in ("deterministic", "randomized", "contiguous"):
            for mode in ("fixed", "switch"):
                spec, plan, data = provide(root, mode=mode, readout=operation)
                out = root / f"{operation}-{mode}"
                info = command("design", plan, data, out)
                minima = info["minimum"]
                expected_switch = 3 if operation == "contiguous" else 2
                assert minima["fixed"]["low"] == minima["fixed"]["high"] == 4
                assert minima["switch"]["low"] == minima["switch"]["high"] == expected_switch
                action = (
                    "switch_before_run"
                    if mode == "switch" and expected_switch == 2
                    else "upgrade_exact"
                )
                assert info["recommendation"]["action"] == action
                for i, (_, n, a, b) in enumerate(PLANS, 1):
                    rows = [
                        r
                        for r in info["scores"]
                        if r["id"] == "fixed_4" and r["plan"] == f"plan-{i}"
                    ]
                    assert sorted(r["n"] for r in rows) == [n]
                    assert F(rows[0]["power_exact"]) == b and F(rows[0]["size_exact"]) == a
                assert any(r["sweep"] and r["n"] == 3 for r in info["scores"])
                cases += 1
        spec, plan, data = provide(root)
        out = root / "freeze"
        design = command("design", plan, data, out)
        command("design", plan, data, out, False)
        frozen = out / "frozen.json"
        command("validate", frozen, data, root / "same", False)
        # A labelled shift makes the old decision rule worse. Reoptimizing the
        # detector weights in validation would hide this deliberate reversal.
        with data.open() as f:
            rows = list(csv.reader(f))
        rows[5][2], rows[7][2] = rows[7][2], rows[5][2]
        changed = root / "new.csv"
        with changed.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        scored = command("validate", frozen, changed, root / "scored")
        (x,) = [r for r in scored["scores"] if r["id"] == "fixed_4" and r["plan"] == "plan-1"]
        assert F(x["power_exact"]) == F(2, 100)
        assert x["reoptimized_power_at_alpha"] > 0.5 and x["empirical"] == "fail"
        assert scored["verified_digest"] and scored["frozen_sha256"] == design["frozen_sha256"]
        command(
            "validate",
            frozen,
            changed,
            root / "bad-external",
            False,
            ("--expected-sha256", "0" * 64),
        )
        value = frozen.read_text()
        frozen.write_text(value + "\n")
        command("validate", frozen, changed, root / "bad-digest", False)
        doc = json.loads(value)
        # A fresh file without a digest must still keep the same map for all
        # directions. Permuting labels of only one task preserves its row sums.
        bad = next(r for r in doc["recipes"] if r["id"] == "fixed_4" and r["plan"] == "plan-2")
        if "map" in bad:
            bad["map"][0], bad["map"][1] = bad["map"][1], bad["map"][0]
        else:
            bad["kernel"][0], bad["kernel"][1] = bad["kernel"][1], bad["kernel"][0]
        broken = root / "altered.json"
        broken.write_text(json.dumps(doc))
        command("validate", broken, changed, root / "bad-structure", False)
        csvtext = data.read_text()
        for i, v in enumerate(
            (
                csvtext.replace("count", "counts"),
                csvtext.replace("count", "cnt"),
                csvtext.replace("cal,m0,", "cal,m0,5,"),
                csvtext.replace("cal,m0,", "cal,m0," + "-"),
            )
        ):
            malformed = root / f"bad-{i}.csv"
            malformed.write_text(v)
            command("design", plan, malformed, root / f"bad-csv-{i}", False)
        operating = {}
        for scale in (1, 10**7):
            _, plan, data = provide(root, scale=scale, sampling="iid")
            r = command("design", plan, data, root / f"iid-{scale}")
            operating[scale] = r["minimum"]["fixed"]
        assert operating[1]["at_capacity"] == "unresolved"
        assert operating[10**7]["at_capacity"] == "impossible"
        assert operating[10**7]["low"] <= 4 <= operating[10**7]["high"]
    return {
        "new_device_choices": cases,
        "frozen_power_after_shift": x["power_exact"],
        "small_sample": "unresolved",
        "large_sample": "reject current capacity",
    }


if __name__ == "__main__":
    print(run())

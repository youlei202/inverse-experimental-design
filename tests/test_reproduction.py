"""Keep the claims on the project page synchronized with the reported tables."""

import csv
import json
from pathlib import Path
import unittest

from ied.cli import design

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class Paper(unittest.TestCase):
    def test_example(self):
        examples = ROOT / "examples"
        report, _ = design(examples / "detector.json", examples / "detector.csv")
        for mode, cost in [("fixed", 3), ("switch", 2)]:
            limits = report["minimum"][mode]
            self.assertEqual((limits["low"], limits["high"]), (cost, cost))

    def test_equal_cardinality_menus(self):
        with (RESULTS / "gpu_timing/costs.csv").open(newline="") as stream:
            costs = {int(r["N"]): r for r in csv.DictReader(stream) if r["K"] == "3"}
        for n, labels in [(4, "2"), (3456, "3"), (12288000, "4")]:
            row = costs[n]
            self.assertEqual(
                (row["lower"], row["upper"], row["fixed_strength"]), (labels, labels, "2")
            )

    def test_february_transfer(self):
        result = json.loads((RESULTS / "fermi_gbm/robust/february/report.json").read_text())
        years = result["summary"].values()
        self.assertEqual(sum(r["reference499"]["passed_count"] for r in years), 54)
        self.assertEqual(result["summary"]["2026"]["missing"], ["2026-02-02"])
        self.assertFalse(result["met"])

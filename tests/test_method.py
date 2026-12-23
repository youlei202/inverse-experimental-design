"""Small independent checks. Run python3 -B -m unittest discover -s tests."""

import csv
import json
from itertools import product
from math import prod
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ied import apply_table, test_table as make_table, power, replay
from ied.cli import design, validate, save
from ied.model import Model, radius
from ied.search import partitions, stirling

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def by_words(p, q, n, alpha):
    """Independent enumeration of ordered words, including infinite ratios."""
    pairs = [
        (prod(p[i] for i in w), prod(q[i] for i in w)) for w in product(range(len(p)), repeat=n)
    ]
    result = sum(b for a, b in pairs if not a)
    for ratio, a in sorted(((b / a, a) for a, b in pairs if a), reverse=True):
        v = min(a, alpha)
        result += ratio * v
        alpha -= v
    return result


class Method(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = self.root / "spec.json"
        self.data = self.root / "cal.csv"

    def case(self, *, device=None, plans=None, law=None, sampling="empirical", extra=None):
        law = law or {"bg": [80, 16, 4], "s": [10, 40, 50]}
        cfg = {
            "states": list(range(len(law["bg"]))),
            "null": "bg",
            "device": device or {"labels": 2, "mode": "fixed", "readout": "randomized"},
            "sampling": sampling,
            "plans": plans
            or [
                {"name": str(n), "alt": "s", "n": n, "alpha": 0.04, "epsilon": 0.05} for n in (1, 2)
            ],
        }
        cfg.update(extra or {})
        self.spec.write_text(json.dumps(cfg))
        with self.data.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("class", "x", "count"))
            for k, row in law.items():
                writer.writerows((k, i, v) for i, v in enumerate(row))
        return design(self.spec, self.data)

    def test_exact_np(self):
        for p, q in [([1, 1, 2], [0, 0, 4]), ([0, 3, 1], [1, 2, 1]), ([1, 1, 2], [1, 1, 2])]:
            p, q = [[F(x, 4) for x in d] for d in (p, q)]
            for n in (1, 2, 4):
                for a in map(F, (0, "0.05", "0.75", 1)):
                    tab = make_table(p, q, n, a)
                    self.assertEqual(apply_table(p, tab), a)
                    self.assertEqual(apply_table(q, tab), by_words(p, q, n, a))

    def test_partitions(self):
        for d in range(1, 8):
            for m in range(1, d + 1):
                out = set(partitions(d, m, False))
                self.assertEqual(len(out), stirling(d, m))
                self.assertTrue(all(set(t) == set(range(m)) for t in out))

    def test_roc_and_switch(self):
        result, _ = self.case()
        self.assertEqual(result["minimum"]["fixed"]["low"], 3)
        f = result["minimum"]["fixed"]["one_fewer"]
        self.assertLessEqual(f["gap_lower"], 0.267425848764 - 0.05)
        self.assertGreaterEqual(f["gap_upper"], 0.267425848764 - 0.05)
        self.assertLess(f["gap_upper"] - f["gap_lower"], 0.00000011)
        self.assertEqual(result["recommendation"]["action"], "upgrade_exact")
        result, _ = self.case(device=dict(labels=2, mode="switch", readout="contiguous"))
        self.assertEqual(result["recommendation"]["action"], "switch_before_run")
        self.assertEqual(result["minimum"]["switch"]["low"], 2)

    def test_lamps(self):
        r, _ = design(EXAMPLES / "lamps.json", EXAMPLES / "lamps.csv")
        self.assertEqual((r["minimum"]["fixed"]["low"], r["minimum"]["fixed"]["high"]), (7, 7))
        self.assertGreater(r["minimum"]["fixed"]["one_fewer"]["unavoidable_loss_lower"], 0.01)
        self.assertEqual(r["minimum"]["switch"]["high"], 2)

    def test_lund_real(self):
        r, _ = design(EXAMPLES / "lund.json", EXAMPLES / "lund.csv")
        self.assertEqual((r["minimum"]["fixed"]["low"], r["minimum"]["fixed"]["high"]), (3, 3))
        self.assertEqual(r["minimum"]["switch"]["high"], 2)
        variant = next(
            t
            for t in r["scores"]
            if t["sweep"] and t["id"] == "existing" and t["plan"] == "short" and t["n"] == 4
        )
        self.assertTrue(variant["matches_original_power_empirical"])
        self.assertEqual(variant["empirical"], "fail")

    def test_iid_uncertain_and_certain(self):
        small, _ = self.case(sampling="iid")
        self.assertEqual(small["recommendation"]["action"], "unresolved")
        large, _ = self.case(
            sampling="iid",
            law={"bg": [800000000, 160000000, 40000000], "s": [100000000, 400000000, 500000000]},
        )
        self.assertEqual(large["minimum"]["fixed"]["low"], 3)
        self.assertEqual(large["minimum"]["fixed"]["high"], 3)
        self.assertLess(radius(3, 1000000000, 2, F(19, 20)), F(1, 10000))

    def test_unattainable_absolute_floor(self):
        r, _ = self.case(
            plans=[dict(name="floor", alt="s", n=1, alpha=0.04, epsilon=0.9, min_power=0.51)]
        )
        self.assertEqual(r["minimum"]["fixed"]["claim"], "infeasible_even_full")
        self.assertEqual(r["recommendation"]["action"], "change_sample_or_sensor")

    def test_preserve_existing(self):
        r, _ = self.case(
            plans=[dict(name="event", alt="s", n=1, alpha=0.04, epsilon=0)],
            device=dict(
                labels=2, mode="fixed", readout="deterministic", existing=[0, 0, 1], rate_hz=123
            ),
        )
        self.assertEqual(r["recommendation"]["action"], "keep_existing")
        self.assertEqual(
            next(row for row in r["summary"] if row["id"] == "existing")["payload_bps"], 123.0
        )

    def test_freeze_validation_and_integrity(self):
        info, frozen = self.case()
        out = self.root / "frozen"
        save(out, info, frozen)
        with self.assertRaises(ValueError):
            validate(out / "frozen.json", self.data)
        validate_data = self.root / "hold.csv"
        validate_data.write_text("class,x,count\nbg,0,80\nbg,1,16\nbg,2,4\ns,0,1\ns,1,99\n")
        scores = validate(out / "frozen.json", validate_data)
        self.assertTrue(scores["verified_digest"])
        t = next(v for v in scores["scores"] if v["id"] == "raw" and v["plan"] == "1")
        self.assertEqual(t["power"], 0)
        self.assertGreater(t["reoptimized_power_at_alpha"], 0.2)
        raw = next(x for x in frozen["recipes"] if x["id"] == "fixed_2")
        if "kernel" in raw:
            raw.pop("kernel")
        raw["map"] = [0, 1, 0]
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate(out / "frozen.json", validate_data, "0" * 64)
        altered = self.root / "changed.json"
        altered.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "fixed readout"):
            validate(altered, validate_data)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            self.case(law={"bg": [0, 1], "s": [1, 0]})
        with self.assertRaises(ValueError):
            self.case(device=dict(labels=2, mode="fixed", readout="contiguous", existing=[0, 1, 0]))
        with self.assertRaises(ValueError):
            self.case(plans=[dict(name="bad", n=4, epsilon=0.01, alpha=0, alt="s")])
        with self.assertRaisesRegex(ValueError, "count outcomes"):
            power([F(1, 10)] * 10, [F(1, 10)] * 10, 10, 0.5)
        with self.assertRaisesRegex(ValueError, "rectangular"):
            replay([0.4, 0.6], [[1], [1, 0]], {"n": 1})

    def test_validation_null_free_cell_with_uncertain_background(self):
        self.case(sampling="iid")
        # A rare state may be absent from the validation background. If the
        # sampling radius exceeds alpha, empirical size zero does not suffice.
        hold = self.root / "hold.csv"
        hold.write_text("class,x,count\nbg,0,1\ns,2,10000000\n")
        m = Model(json.loads(self.spec.read_text()), hold, validation=True)
        self.assertTrue(all(t.full == 1 and t.full_low == t.alpha for t in m.plans))

    def test_strict_csv(self):
        self.case()
        spec = json.loads(self.spec.read_text())
        text = self.data.read_text()
        for bad in (
            text.replace("count", "cnt"),
            text.replace("count", "counts"),
            text.replace("bg,0,80", "bg,0,80,2"),
            text.replace("bg,0,80", "bg,0"),
        ):
            self.data.write_text(bad)
            with self.assertRaisesRegex(ValueError, "CSV"):
                Model(spec, self.data)
        self.data.write_text("x,class\n0,bg\n1,bg\n2,bg\n2,s\n")
        self.assertEqual(Model(spec, self.data).N, {"bg": 3, "s": 1})


if __name__ == "__main__":
    unittest.main()

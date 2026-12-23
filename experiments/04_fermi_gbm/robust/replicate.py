"""Recompute the February transfer on the archived backgrounds."""

import hashlib
import json
from evaluate import RESULTS, BASE, ROOT, Case, OLD, load, require, joint
from policy import ENERGIES

OUT = BASE / "february"
DATES = [f"{y}-02-{d:02}" for y in [2025, 2026] for d in range(1, 29)]
NAMES = ["reference499", "reference234", "known4", "old3", "retuned_old3"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(obj):
    return json.dumps(obj, default=float, sort_keys=True, allow_nan=False, indent=2) + "\n"


def scores(block):
    if "counts" not in block:
        return {"missing": block["error"]}
    c = Case(block)
    metrics = {"binary_lower": c.binary_bound, "full": c.beta}
    for key in NAMES:
        fn = {
            "reference499": lambda i: c.ranks(i, 499)[0],
            "reference234": lambda i: c.ranks(i, 234)[0],
            "known4": lambda i: c.four(i)[0],
            "old3": c.fixed_old,
            "retuned_old3": lambda i: c.best_on(i, OLD)[0],
        }[key]
        pair = [fn(i) for i in range(len(ENERGIES))]
        metrics[key] = {"passes": joint(pair), "by_energy": pair}
    return metrics


def compute(blocks):
    require([b["day"] for b in blocks] == DATES, "dates")
    seen = set()
    last = -1
    for b in sorted(load(ROOT / "crossyear/blocks.json") + blocks, key=lambda b: b["day"]):
        if "counts" in b:
            require(
                b["sha256"] not in seen
                and b["start"] > last
                and b["day"].replace("-", "")[2:] + "_00z_v" in b["key"],
                "duplicate or overlap",
            )
            seen.add(b["sha256"])
            last = b["end"]
    details = {b["day"]: scores(b) for b in blocks}
    result = {}
    for year in ["2025", "2026"]:
        items = {day: m for day, m in details.items() if day.startswith(year)}
        result[year] = {
            "events": sum(b.get("events", 0) for b in blocks if b["day"].startswith(year)),
            "missing": [k for k, m in items.items() if "missing" in m],
        }
        for key in NAMES:
            bad = [day for day, m in items.items() if "missing" in m or not m[key]["passes"]]
            result[year][key] = {"passed_count": 28 - len(bad), "failed_dates": bad}
    return {
        "summary": result,
        "days": details,
        "met": all(y["reference499"]["passed_count"] == 28 for y in result.values()),
    }


def verify():
    seal = load(OUT / "seal.json")
    require(seal["dates"] == DATES, "unexpected schedule")
    for key in ("crossyear/blocks.json", "fermi/frozen.json", "fermi/protocol.json"):
        require(sha(ROOT / key) == seal["files"][key], "input drift " + key)
    start = load(OUT / "started.json")
    end = load(OUT / "acquired.json")
    require(
        start["seal"] == sha(OUT / "seal.json")
        and seal["utc"] < start["utc"] < end["utc"]
        and end["sha256"] == sha(OUT / "blocks.json"),
        "acquisition",
    )
    result = compute(load(OUT / "blocks.json"))
    require(
        dump(result) == (RESULTS / "robust/february/report.json").read_text(), "February results"
    )
    return result


if __name__ == "__main__":
    print(verify()["summary"])

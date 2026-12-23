"""Plan and freeze shared or preselected finite readouts, then score independently."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ied.model import Model
from ied.search import Search
from ied.report import (
    all_scores,
    check_recipes,
    decision,
    frozen_recipes,
    mappings,
    model_summary,
    summarize,
)


def load(path):
    def unique(rows):
        if len(dict(rows)) != len(rows):
            raise ValueError(f"Duplicate key in {path}")
        return dict(rows)

    with open(path, encoding="utf-8-sig") as file:
        return json.load(file, parse_float=str, object_pairs_hook=unique)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(doc):
    return (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def put_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def label_count(count):
    return "one label" if count == 1 else f"{count} labels"


def describe(info):
    """Explain the numerical decision without strengthening the certificate."""
    model = info["model"]
    empirical = model["sampling"] == "empirical"
    lines = ["# Readout assessment", ""]
    if empirical:
        lines += [
            "The decision is conditional on the supplied frequencies. The simultaneous "
            "intervals assume fixed bins and independent, identically distributed draws "
            "within each class. They need separate justification for fitted bins, "
            "correlated recordings or counts derived from a fitted template.",
            "",
        ]
    else:
        lines += ["The decision includes uncertainty in the calibration samples.", ""]
    if "recommendation" in info:
        rec = info["recommendation"]
        message = {
            "keep_existing": "Keep the existing mapping.",
            "keep_capacity": "Use the proposed shared mapping with the existing label budget.",
            "switch_before_run": "Choose the mapping before recording each plan. The label budget suffices.",
            "upgrade_exact": "The current budget fails. The proposed readout uses the minimum number of labels.",
            "upgrade_feasible": "The current budget fails. The larger proposed readout works. A gap remains between the bounds.",
            "change_sample_or_sensor": "Even the raw readings miss a target. Reconsider the run length or sensor.",
            "unresolved": "The bounds leave the current budget undecided. More calibration data or a wider search may help.",
        }[rec["action"]]
        lines += [message, ""]
        if rec["selected"]:
            lines += [f"See `mapping.csv` for the verified configuration `{rec['selected']}`.", ""]
        for mode, title in [
            ("fixed", "Plan chosen after recording"),
            ("switch", "Plan known before recording"),
        ]:
            result = info["minimum"][mode]
            low, high = result["low"], result["high"]
            if low is None:
                desc = "No label budget meets the targets."
            elif low == high:
                desc = f"The minimum is {label_count(low)}."
            elif high is None:
                desc = f"The lower bound is {label_count(low)}. No feasible upper bound was found."
            else:
                desc = f"The minimum lies between {low} and {high} labels."
            lines += [f"* **{title}**. {desc} Current budget status is `{result['at_capacity']}`."]
            if result["one_fewer"]:
                z = result["one_fewer"]
                lines += [
                    f"  With {label_count(z['budget'])}, the worst loss is at least "
                    f"{100 * z['unavoidable_loss_lower']:.6g} percentage points "
                    f"by the `{z['proof']}` bound."
                ]
        lines += [
            "",
            "Switching requires knowledge of the plan at acquisition. Check that the "
            "device can implement the selected groups and any required randomization.",
        ]
    else:
        lines += [
            "Scores apply to these frozen configurations. A single failed configuration "
            "cannot rule out all readouts with the same number of labels."
        ]
        if not info.get("verified_digest"):
            lines += ["No reference digest was available to verify the frozen configuration."]
    capacity = min(model["device"]["labels"], len(model["states"]))
    keep = {f"{m}_{capacity}" for m in ("fixed", "switch")}
    for r in info.get("minimum", {}).values():
        for boundary in (r["low"], r["high"]):
            if boundary:
                keep.update(
                    f"{m}_{i}" for i in (boundary - 1, boundary) for m in ("fixed", "switch")
                )
    lines += [
        "",
        "| Rule | Labels | Fixed bits | Max false alarm | Worst loss (pp) | Empirical | Simultaneous |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in info["summary"]:
        if (
            row["id"].startswith(("fixed_", "switch_"))
            and int(row["id"].split("_")[1]) > 8
            and row["id"] not in keep
        ):
            continue
        lines += [
            f"| {row['id']} | {row['labels']} | {row['bits_per_reading']} | "
            f"{100 * row['max_size']:.5g}% | {100 * row['worst_loss']:.6g} | "
            f"{row['empirical']} | {row['iid']} |"
        ]
    if len(model["states"]) > 8:
        lines += ["", "See `decision.csv` for budgets omitted here."]
    variants = [row for row in info["scores"] if row["sweep"]]
    if variants:
        lines += [
            "",
            "## Changing the run length",
            "",
            "Each alternative length keeps the readout and uses its own frozen test. "
            "The original target uses the original run length. The new target uses the full "
            "data at the new length. Both comparisons require false alarm control.",
            "",
            "| Rule | Plan | Length | Original target met | New target |",
            "|---|---|---:|---|---|",
        ]
        for r in variants[:30]:
            criterion = model["sampling"]
            original = "yes" if r["matches_original_power_" + criterion] else "unconfirmed"
            lines += [f"| {r['id']} | {r['plan']} | {r['n']} | {original} | {r[criterion]} |"]
    lines += [
        "",
        f"The simultaneous coverage target is {100 * model['confidence']:.5g}%. "
        "It assumes fixed bins, independent draws within each class and known mixture weights. "
        "Power differences are meaningful at the specified false alarm limit. "
        "Fixed-width bits exclude transport overhead.",
        "",
        "See `scores.csv` for plan-specific intervals. Rows with `sweep=True` use the "
        "same readout with a test chosen at calibration for the new run length.",
    ]
    return "\n".join(lines) + "\n"


def design(spec_path, data):
    spec = load(spec_path)
    model = Model(spec, data)
    search = Search(model).run()
    recipes = frozen_recipes(search)
    check_recipes(model, recipes)
    frozen = {
        "format": "ied/1",
        "spec": spec,
        "calibration_sha256": digest(data),
        "spec_sha256": digest(spec_path),
        "recipes": recipes,
    }
    scores = all_scores(model, recipes)
    summary = summarize(model, scores)
    info = {
        "stage": "calibration",
        "model": model_summary(model),
        "summary": summary,
        "scores": scores,
        **decision(search, scores, summary),
    }
    return info, frozen


def validate(frozen_path, data, expected_sha256=None):
    frozen_path = Path(frozen_path)
    fingerprint = digest(frozen_path)
    manifest = frozen_path.with_name("SHA256SUMS")
    if expected_sha256 is None and manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            fingerprint_saved, name = line.split(maxsplit=1)
            if name == frozen_path.name:
                expected_sha256 = fingerprint_saved
                break
    if expected_sha256 is not None and fingerprint != expected_sha256:
        raise ValueError("Frozen readout failed checksum verification")
    payload = load(frozen_path)
    if payload["format"] != "ied/1":
        raise ValueError("Unsupported frozen configuration")
    if digest(data) == payload["calibration_sha256"]:
        raise ValueError(
            "The record file is identical to calibration. Use distinct validation data."
        )
    model = Model(payload["spec"], data, validation=True)
    check_recipes(model, payload["recipes"])
    scores = all_scores(model, payload["recipes"])
    info = {
        "stage": "validation",
        "model": model_summary(model),
        "frozen_sha256": fingerprint,
        "verified_digest": expected_sha256 is not None,
        "validation_sha256": digest(data),
        "summary": summarize(model, scores),
        "scores": scores,
    }
    return info


def save(out, info, frozen=None):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output must be an empty or new directory to preserve previous runs")
    out.mkdir(parents=True, exist_ok=True)
    if frozen:
        (out / "frozen.json").write_bytes(json_bytes(frozen))
        info["frozen_sha256"] = digest(out / "frozen.json")
        put_csv(out / "mapping.csv", mappings(info["model"]["states"], frozen["recipes"]))
        put_csv(out / "frontier.csv", info["frontier"])
    (out / "report.json").write_bytes(json_bytes(info))
    (out / "summary.md").write_text(describe(info), encoding="utf-8")
    put_csv(out / "decision.csv", info["summary"])
    put_csv(out / "scores.csv", info["scores"])
    checks = "".join(f"{digest(path)}  {path.name}\n" for path in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_text(checks, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(prog="ied", description=__doc__)
    parser.add_argument("stage", choices=("design", "validate"))
    parser.add_argument("settings", type=Path, help="plan.json (design) or frozen.json (validate)")
    parser.add_argument("records", type=Path, help="class,x[,count] CSV")
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination")
    parser.add_argument("--expected-sha256", help="External hash for validation")
    args = parser.parse_args()
    try:
        if args.stage == "design":
            info, frozen = design(args.settings, args.records)
            save(args.out, info, frozen)
        else:
            info = validate(args.settings, args.records, args.expected_sha256)
            save(args.out, info)
        print(describe(info))
    except (ValueError, KeyError, TypeError, ArithmeticError, csv.Error, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

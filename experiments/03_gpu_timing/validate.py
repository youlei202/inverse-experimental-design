"""Reproduce the two series and finite cost diagram from recorded measurements."""

import csv, json, sys
from itertools import chain
from pathlib import Path
from settings import CARDS, PLANS
import analyze as a


def dump(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def finite_grid(bounds):
    # A dedicated threshold is sufficient on every individual plan, even
    # allowing the 0.002 deviation. The three forcing plans have disjoint
    # open intervals in the address-likelihood experiment.
    plans = bounds["plans"]
    forced = bounds["primary"]["rows"]
    assert [r["n"] for r in forced] == [2, 3456, 12288000]
    assert all(
        r["physical_size_ceiling"] < 0.05 and r["physical_power_floor"] > 0.96 for r in plans
    )
    assert all(r["loss_floor"] > 0.05 for r in forced)
    out = []
    for plan in plans:
        N = plan["n"]
        available = [p for p in plans if p["n"] <= N]
        for K in range(1, len(plans) + 1):
            # The maximum is over nonempty lists of AT MOST K plans.
            costs = {x["cycles"] for x in available}
            upper = 1 + min(len(costs), K)
            witness = [r["n"] for r in forced if r["n"] <= N][:K]
            lower = len(witness) + 1
            assert lower == upper
            # At fixed strength a single threshold serves every plan.
            # A constant label has power at most size, yielding necessity.
            out.append(
                dict(
                    K=K,
                    N=N,
                    lower=lower,
                    upper=upper,
                    fixed_strength=2,
                    forcing_lengths=" ".join(map(str, witness)),
                )
            )
    return out


def main(folder):
    primary = a.check()
    bounds, main = primary[:2]
    assert main["reject_predictions"] == 0
    a.save(folder, primary)
    seal = a.check_seal("control.json")
    assert seal > a.check_seal()
    tab = {p["n"]: p for p in bounds["plans"]}
    rows = []
    audits = []
    for card in CARDS:
        s, b, _ = a.check_card(card, seal, tab, constant=True)
        rows += s
        audits += b
    assert len(rows) == 20 and len(audits) == 12
    assert not any(t["mismatches"] for t in audits)
    assert sum(t["measurements"] for t in audits) == main["observations"] + main["matched_control"]
    assert all(row["runs"] == row0["runs"] for row, row0 in zip(rows, primary[2]))
    total = dict(
        fixed_min_power=min(r["observed"] for r in rows if r["law"] == "signal"),
        fixed_max_size=max(r["observed"] for r in rows if r["law"] == "null"),
        fixed_min_p=min(r["p_value"] for r in rows),
        combined_measurements=sum(r["measurements"] for r in chain(primary[3], audits)),
        combined_mismatches=sum(t["mismatches"] for t in chain(primary[3], audits)),
        combined_failure_bound=2 * main["failure_probability_bound"],
    )
    assert total["combined_failure_bound"] < 0.01
    (folder / "combined.json").write_text(json.dumps(total, indent=2) + "\n")
    dump(folder / "fixed_rates.csv", rows)
    dump(folder / "fixed_audit.csv", audits)
    dump(folder / "costs.csv", finite_grid(bounds))
    print(json.dumps(dict(primary=main, additional=total), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "build/timing"))

"""Design from calibration only. Validate by decoding the files written online."""

from fractions import Fraction as F
import bisect
import itertools
import json
import statistics
import sys
from record import BASE as CODE, P, WIDTH, digest, encode, schedule, store

BASE = CODE if (CODE / "calibration").exists() else CODE.parents[1] / "data/gpu_power"
RESULT = (
    CODE / "results.json" if BASE == CODE else CODE.parents[1] / "results/gpu_power/results.json"
)

A, T, E, R = [F(str(P[k])) for k in ("alpha", "min_power", "epsilon", "shared_decoder_probability")]
TASKS = ["light", "heavy"]
ROLES = ["control"] + TASKS


def load(p):
    return json.loads(p.read_text())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(manifest, base):
    m = load(manifest)
    for name, h in m["files"].items():
        # Historical seals also refer to the original write-up and analysis.
        # The public analysis has separate input paths and is checked by recomputation.
        if base == BASE and BASE != CODE and name in ("prediction.md", "analyze.py"):
            continue
        source = (
            CODE if base == BASE and (name.endswith(".py") or name == "protocol.json") else base
        )
        check(digest(source / name) == h, "changed " + name)
    return m["utc"]


def observation(row):
    return statistics.median(v for _, v in row["polls"])


def quant(mw):
    return bisect.bisect_right(P["cuts_mw"], mw)


def unpack(path, w, n):
    data = path.read_bytes()
    check(len(data) == (w * n + 7) // 8, "size")
    bits = "".join(format(x, "08b") for x in data)
    check("1" not in bits[n * w :], "padding")
    return [int(bits[i : i + w], 2) for i in range(0, n * w, w)]


def read(name, cuts=None):
    base = BASE / name
    start = load(base / "start.json")
    seal = BASE / ("initial.json" if name == "calibration" else "frozen.json")
    committed = verify(seal, BASE)
    check(start["seal"] == digest(seal) and start["run"] == name, "invalid seal")
    end = verify(base / "end.json", base)
    check(committed < start["utc"] < end, "wrong time order")
    entries = [json.loads(line) for line in (base / "audit.jsonl").read_text().splitlines()]
    cursor = start["utc"]
    last_energy = 0
    for row, tag in zip(entries, schedule(name), strict=True):
        check(all(row[k] == v for k, v in tag.items()), "bad schedule")
        check(cursor < row["utc"] < end and row["temp"] < 78, "time / temperature")
        check(last_energy <= row["energy_mj"][0] <= row["energy_mj"][1], "energy")
        last_energy = row["energy_mj"][1]
        cursor = row["utc"]
        a, b, c = row["polls"]
        check(
            0 < a[0] < b[0] < c[0] <= row["wall_ns"] and all(0 < v < 700000 for t, v in (a, b, c)),
            "polls",
        )
        row["raw"] = quant(observation(row))
    if cuts is not None:
        for key, w in WIDTH.items():
            seq = unpack(base / (key + ".bin"), w, len(entries))
            for val, row in zip(seq, entries, strict=True):
                x = row["raw"]
                check(val == encode(x, cuts)[key], "wrong online bits")
                row[key] = val
        same = (
            start["device"]["uuid_hash"]
            == load(BASE / "calibration/start.json")["device"]["uuid_hash"]
        )
        check(same == (name == "same"), "device identity")
    return entries


def np(p, q):
    # Neyman-Pearson oracle. Include non-null cells that have no empirical background.
    rem = A
    val = F(0)
    for a, b in sorted(
        zip(p, q), key=lambda ab: (not ab[0], ab[1] / ab[0] if ab[0] else 0), reverse=True
    ):
        f = min(1, rem / a) if a else 1
        val += b * f
        rem -= a * f
    return val


def mean(a):
    return sum(a, F(0)) / len(a)


def groups(rows, steady):
    return [
        [r for r in rows if r["role"] == k and (not steady or k != "control" or r["mode"] == "M")]
        for k in ROLES
    ]


def metrics(rows, steady=False):
    sets = groups(rows, steady)
    counts = [[sum(r["raw"] == j for r in group) for j in range(8)] for group in sets]
    p, *qs = [[F(v, sum(vals)) for v in vals] for vals in counts]
    o = [np(p, q) for q in qs]
    mix = [(u + v) / 2 for u, v in zip(*qs)]
    bound = max(0, min(mean(o) - np(p, mix), min(o) - 2 * A))

    def score(key, i):
        if key == "joint":
            h = lambda r: int(r["joint"] == i + 1)
        elif key == "switch":
            h = lambda r: r[("low", "high")[i]]
        else:
            h = lambda r: r["shared"] * (1 if steady else R)
        size = mean([h(x) for x in sets[0]])
        power = mean([h(x) for x in sets[i + 1]])
        loss = o[i] - power
        return dict(
            size=size, power=power, loss=loss, passes=size <= A and power >= T and loss <= E
        )

    details = {k: [score(k, i) for i in (0, 1)] for k in ("joint", "switch", "flag")}
    check(details["joint"] == details["switch"], "switch and three disagree")
    flag = details["flag"]
    binary_failure = max(r["size"] for r in flag) <= A and max(r["loss"] for r in flag) > E
    ok = (
        all(r["passes"] for r in flag)
        if steady
        else (bound > E and binary_failure and all(r["passes"] for r in details["joint"]))
    )
    return dict(counts=counts, oracle=o, lower=bound, success=ok, **details)


def label(rows, cuts):
    return [dict(r, **encode(r["raw"], cuts)) for r in rows]


def design():
    rows = read("calibration")
    bymode = [[observation(x) for x in rows if x["mode"] == k] for k in "LMH"]
    midpoints = [F(max(a) + min(b), 2) for a, b in zip(bymode, bymode[1:])]

    def objective(cuts):
        m = metrics(label(rows, cuts))["joint"]
        violations = [max(0, d) for r in m for d in (r["size"] - A, T - r["power"], r["loss"] - E)]
        distance = sum(abs(P["cuts_mw"][c - 1] - x) for c, x in zip(cuts, midpoints))
        return (
            max(violations),
            sum(violations),
            max(r["loss"] for r in m),
            max(r["size"] for r in m),
            distance,
            cuts,
        )

    cuts = list(min(itertools.combinations(range(1, 8), 2), key=objective))
    return dict(
        cuts=cuts,
        cuts_mw=[P["cuts_mw"][i - 1] for i in cuts],
        ranges_mw=[[min(vals), max(vals)] for vals in bymode],
        forecast=summary(label(rows, cuts), cuts),
    )


def summary(rows, cuts):
    overall = metrics(rows)
    stable = metrics(rows, True)
    parts = [metrics(list(group)) for _, group in itertools.groupby(rows, lambda r: r["block"])]
    successes = sum(m["success"] for m in parts)
    energy = [
        dict(r, raw=quant(F((r["energy_mj"][1] - r["energy_mj"][0]) * 10**9, r["wall_ns"])))
        for r in rows
    ]
    return dict(
        n=len(rows),
        pooled=overall,
        steady=stable,
        blocks=parts,
        block_successes=successes,
        gate=overall["success"]
        and successes * 20 >= P["required_blocks_per_validation"] * len(parts),
        alternative_energy=metrics(label(energy, cuts)),
        max_temperature=max(r["temp"] for r in rows),
        late_slots=sum(r["late"] for r in rows),
        seconds=sum(r["wall_ns"] for r in rows) / 1e9,
    )


def numeric(obj):
    return json.loads(json.dumps(obj, default=float, allow_nan=False))


def validate():
    verify(BASE / "frozen.json", BASE)
    d = load(BASE / "design.json")
    check(d == numeric(design()), "calibration refit changed")
    check(
        load(BASE / "calibration/end.json")["utc"] < load(BASE / "frozen.json")["utc"],
        "calibration time order",
    )
    out = {}
    for name in ("same", "transfer"):
        rows = read(name, d["cuts"])
        out[name] = summary(rows, d["cuts"])
        out[name]["bytes"] = {key: (BASE / name / (key + ".bin")).stat().st_size for key in WIDTH}
    out["passed"] = sum(m["gate"] for m in out.values()) >= P["minimum_validations"]
    return numeric(out)


if __name__ == "__main__":
    if sys.argv[1] == "design":
        d = numeric(design())
        store(BASE / "design.json", d)
        print(
            d["cuts_mw"], d["ranges_mw"], d["forecast"]["pooled"], d["forecast"]["block_successes"]
        )
    elif sys.argv[1] == "validate":
        out = validate()
        store(BASE / "results.json", out)
        print("Combined GPU gate", out["passed"])
    elif sys.argv[1] == "check":
        check(load(RESULT) == validate(), "result mismatch")
        print("Verified schedules, power measurements, packed streams and predictions")
    else:
        raise SystemExit("choose design / validate / check")

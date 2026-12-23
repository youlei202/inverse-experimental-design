"""Reproduce the two externally specified PHA tests. Python 3.11+.

The design command only accepts calibration dates. The holdout command requires
the archived calibration and readout files. All counterfactual costs in model() use the
same nominal source response and background. No validation-time fit is deployed.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from astropy.io import fits


HERE = Path(__file__).resolve().parents[3] / "data/fermi_gbm/fermi"
ROOT = HERE.parent
P = json.loads((HERE / "protocol.json").read_text())
S3 = "https://nasa-heasarc.s3.amazonaws.com/"
ARCHIVE = "https://heasarc.gsfc.nasa.gov/FTP/"
LEVEL, GUARD, EPS = P["alpha"], P["guard"], P["epsilon"]
LINES = P["lines_keV"]


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, sort_keys=True, default=lambda x: x.tolist())
        + "\n"
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(cache, key):
    path = cache / Path(key).name
    for i in range(4):
        if path.is_file():
            return path
        try:
            with urlopen((S3, ARCHIVE)[i % 2] + key, timeout=60) as res:
                body = res.read()
                if res.headers.get("Content-Length"):
                    assert len(body) == int(res.headers["Content-Length"])
            assert body.startswith(b"SIMPLE") or body.startswith(b"\x1f\x8b")
            partial = path.with_suffix(".partial")
            partial.write_bytes(body)
            partial.replace(path)
            return path
        except Exception:
            if i == 3:
                raise
            time.sleep(i + 1)


def file_for(day, cache):
    date = dt.date.fromisoformat(day)
    prefix = f"fermi/data/gbm/daily/{date:%Y/%m/%d}/current/glg_tte_n0_{date:%y%m%d}_00z_v"
    key = prefix + "00.fit.gz"
    try:
        return key, fetch(cache, key)
    except Exception:
        with urlopen(S3 + "?list-type=2&prefix=" + prefix, timeout=45) as res:
            listing = ElementTree.fromstring(res.read())
        keys = sorted(
            e.text
            for e in listing.findall(".//{*}Key")
            if e.text.startswith(prefix) and e.text.endswith(".fit.gz")
        )
        if not keys:
            raise FileNotFoundError(prefix)
        selected = key if key in keys else keys[-1]
        return selected, fetch(cache, selected)


def templates(cache):
    path = fetch(cache, P["response"])
    profiles = []
    with fits.open(path) as h:
        assert h[0].header["DETNAM"] == "NAI_00"
        assert np.array_equal(h[1].data["CHANNEL"], np.arange(128))
        for energy in LINES:
            (row,) = [r for r in h[2].data if r[0] <= energy < r[1]]
            assert row[2] == 1 and row[3][0] == 1 and row[4][0] == 128
            rates = row["MATRIX"].astype(float)
            assert len(rates) == 128 and rates.min() >= 0 and rates.sum() > 0
            profiles.append(
                dict(
                    source_keV=energy,
                    low=float(row[0]),
                    high=float(row[1]),
                    probabilities=rates / rates.sum(),
                )
            )
        return dict(
            sha256=digest(path), key=P["response"], angle=h[2].header["DET_ANG"], profiles=profiles
        )


def pack_cost(pha, design, seed):
    """Actually emit and decode each bitstream, excluding metadata and timestamps."""
    rng = np.random.default_rng(seed)
    coins = rng.random(len(pha))
    out = {}
    for name in ("shared_bit", "switch50", "switch100", "joint3", "raw128"):
        start = time.perf_counter()
        if name == "raw128":
            y, bits = pha, 7
        else:
            gates = np.asarray(design[name]["lut"])
            bits = math.ceil(math.log2(gates.shape[1]))
            y = np.zeros(len(pha), dtype=np.uint8)
            for cut in gates.cumsum(1)[:, :-1].T:
                y += coins >= cut[pha]
        serial = np.packbits(((y[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).ravel())
        elapsed = time.perf_counter() - start
        back = np.unpackbits(serial, count=len(pha) * bits).reshape(-1, bits)
        assert np.array_equal(back @ (1 << np.arange(bits, dtype=np.uint8)), y)
        out[name] = dict(
            bits=bits,
            bytes=int(serial.nbytes),
            sha256=hashlib.sha256(serial.tobytes()).hexdigest(),
            seconds=elapsed,
            observed_counts=np.bincount(y),
        )
    return out


def extract(day, cache, design=None):
    key, path = file_for(day, cache)
    with fits.open(path) as h:
        assert h[0].header["DETNAM"] == "NAI_00"
        assert np.array_equal(h["EBOUNDS"].data["CHANNEL"], np.arange(128))
        events = h["EVENTS"].data
        raw = events["PHA"]
        assert raw.size > 0 and raw.min() >= 0 and raw.max() <= 127
        pha = raw.astype(np.uint8)
        counts = np.bincount(pha, minlength=128)
        result = dict(
            day=day,
            key=key,
            sha256=digest(path),
            compressed_bytes=path.stat().st_size,
            time_bytes=events["TIME"].nbytes,
            pha_bytes=raw.nbytes,
            start=float(events["TIME"].min()),
            end=float(events["TIME"].max()),
            events=int(raw.size),
            counts=counts,
        )
        if design:
            result["packed"] = pack_cost(pha, design, P["packing_seed"] + int(day.replace("-", "")))
        return result


def threshold(p, q, alpha):
    """Fractional Neyman–Pearson upper tail, including null-zero cells."""
    ratios = np.divide(q, p, out=np.full_like(q, np.inf), where=p > 0)
    h = np.zeros_like(p)
    for i in np.argsort(-ratios, kind="stable"):
        h[i] = min(1.0, max(0.0, alpha / p[i])) if p[i] else 1.0
        alpha -= p[i] * h[i]
    return h


def alternatives(p, lines):
    return (1 - P["replacement"]) * p + P["replacement"] * lines


def policy(lut, decoder, tasks=(0, 1)):
    assert np.min(lut) >= 0 and np.allclose(lut.sum(axis=1), 1)
    assert np.min(decoder) >= 0 and np.max(decoder) <= 1
    return dict(lut=lut, decoder=decoder, tasks=list(tasks))


def build(p, lines):
    qs = alternatives(p, lines)
    single = np.array([threshold(p, q, GUARD) for q in qs])
    if (single.sum(axis=0) > 1).any():
        raise ValueError("The two calibration gates overlap. Three labels are not justified.")
    joint = np.column_stack((1 - single.sum(axis=0), single.T))
    rules = {
        "joint3": policy(joint, np.array([[0, 1, 0], [0, 0, 1]])),
        "raw128": dict(
            lut="identity", decoder=np.array([threshold(p, q, LEVEL) for q in qs]), tasks=[0, 1]
        ),
    }
    mix_gate = threshold(p, qs.mean(axis=0), GUARD)
    rules["shared_bit"] = policy(
        np.column_stack((1 - mix_gate, mix_gate)), np.array([[0, 1], [0, 1]])
    )
    for i, energy in enumerate(LINES):
        g = single[i]
        rules[f"switch{energy}"] = policy(np.column_stack((1 - g, g)), np.array([[0, 1]]), (i,))
    # Contiguous in channel order. The latter cuts are specified by channel number.
    for name, cuts in [
        ("tertiles3", np.searchsorted(np.cumsum(p), [1 / 3, 2 / 3]) + 1),
        ("bands3", [25, 45]),
    ]:
        lut = np.eye(3)[np.searchsorted(cuts, np.arange(128), side="right")]
        rules[name] = policy(lut, np.array([threshold(p @ lut, q @ lut, GUARD) for q in qs]))
    return rules


def model(p, lines, rules):
    qs = alternatives(p, lines)
    oracle = np.array([threshold(p, q, LEVEL) @ q for q in qs])
    mix = qs.mean(axis=0)
    # Both binary preferences coincide, or some task prefers a label with mass >= 1/2.
    bound = min(oracle.mean() - threshold(p, mix, LEVEL) @ mix, min(oracle) - 2 * LEVEL)
    result = dict(oracle=oracle, any_binary_loss_lower=float(bound))
    rows = {}
    for name, rule in rules.items():
        lut = np.eye(128) if name == "raw128" else np.asarray(rule["lut"])
        h = np.asarray(rule["decoder"]) @ lut.T
        row = {}
        for i, f in zip(rule["tasks"], h):
            fa, power = float(p @ f), float(qs[i] @ f)
            loss = float(oracle[i] - power)
            row[str(LINES[i])] = dict(
                false_alarm=fa,
                power=power,
                loss=loss,
                passes=bool(fa <= LEVEL and power >= P["power_floor"] and loss <= EPS),
            )
        rows[name] = row
    passes = lambda name: all(z["passes"] for z in rows[name].values())
    fixed = rows["shared_bit"]
    result["success"] = bool(
        bound > EPS
        and passes("joint3")
        and passes("switch50")
        and passes("switch100")
        and max(x["false_alarm"] for x in fixed.values()) <= LEVEL
        and max(x["loss"] for x in fixed.values()) > EPS
    )
    result["rules"] = rows
    result["restored_worst_loss"] = max(x["loss"] for x in fixed.values()) - max(
        x["loss"] for x in rows["joint3"].values()
    )
    return result


def mean_p(blocks):
    return np.mean([np.asarray(b["counts"], dtype=float) / b["events"] for b in blocks], axis=0)


def lower_count(n_success):
    """Invert the upper hypergeometric tail, without any iid time assumption."""
    total, sample = len(P["universe"]), len(P["heldout"])
    for k in range(total + 1):
        favorable = sum(
            math.comb(k, j) * math.comb(total - k, sample - j) for j in range(n_success, sample + 1)
        )
        if favorable > P["tail"] * math.comb(total, sample):
            return k
    raise ArithmeticError


def verify_dates(rows):
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert all(a["end"] < b["start"] for a, b in zip(rows, rows[1:]))


def design(cache, out):
    source = templates(cache)
    lines = np.array([b["probabilities"] for b in source["profiles"]])
    blocks = [extract(day, cache) for day in P["calibration"]]
    verify_dates(blocks)
    p = mean_p(blocks)
    rules = build(p, lines)
    prediction = model(p, lines, rules)
    per_day = [model(mean_p([b]), lines, rules) for b in blocks]
    save(out / "calibration.json", dict(source=source, blocks=blocks, p=p, daily=per_day))
    save(out / "frozen.json", dict(protocol=P, source=source, rules=rules, forecast=prediction))
    with (out / "readout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pha", "p_other", "p_50", "p_100", "p_shared_bit"])
        for channel in range(128):
            writer.writerow(
                [channel, *rules["joint3"]["lut"][channel], rules["shared_bit"]["lut"][channel, 1]]
            )
    print("Calibration successes", sum(r["success"] for r in per_day), "of", len(per_day))
    print("Shared bit", prediction["rules"]["shared_bit"], "Joint", prediction["rules"]["joint3"])
    print("Loss floor", prediction["any_binary_loss_lower"])


def evaluate(frozen, blocks, out):
    cal = json.loads((HERE / "calibration.json").read_text())
    assert [b["day"] for b in blocks] == P["heldout"]
    complete = [b for b in blocks if "counts" in b]
    verify_dates(cal["blocks"] + complete)
    rules = frozen["rules"]
    lines = np.array([b["probabilities"] for b in frozen["source"]["profiles"]])
    results = {b["day"]: model(mean_p([b]), lines, rules) for b in complete}
    k = sum(m["success"] for m in results.values())
    lo = lower_count(k)
    summary = dict(
        heldout_success=k,
        selected=len(blocks),
        observed=len(complete),
        population=len(P["universe"]),
        lower_success_count=lo,
        lower_fraction=lo / len(P["universe"]),
        confidence=1 - P["tail"],
        met=lo >= P["minimum_fraction"] * len(P["universe"]),
        pool=model(mean_p(complete), lines, rules) if complete else None,
        forecast=frozen["forecast"],
        days=results,
    )
    save(out / "results.json", summary)
    with (out / "daily.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "day",
                "success",
                "binary_loss_lower",
                "method",
                "keV",
                "false_alarm",
                "power",
                "oracle",
                "loss",
                "passes",
            ]
        )
        for block in blocks:
            day = block["day"]
            if day not in results:
                writer.writerow([day, False, "", "missing"] + [""] * 6)
                continue
            row = results[day]
            for name, table in row["rules"].items():
                for energy, metrics in table.items():
                    writer.writerow(
                        [
                            day,
                            row["success"],
                            row["any_binary_loss_lower"],
                            name,
                            energy,
                            metrics["false_alarm"],
                            metrics["power"],
                            row["oracle"][LINES.index(int(energy))],
                            metrics["loss"],
                            metrics["passes"],
                        ]
                    )
    print("Joint successes", k, "/", len(blocks), "lower bound", lo, "/", len(P["universe"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["design", "holdout", "recheck"])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert P["heldout"] == sorted(random.Random(int(P["seed"])).sample(P["universe"], 28))
    assert not set(P["calibration"]).intersection(P["universe"])
    if args.action != "recheck":
        if not args.cache:
            parser.error("--cache required")
        args.cache.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "design":
        design(args.cache, args.out)
        return
    snapshot = json.loads((HERE / "snapshot.json").read_text())
    for name in ("calibration.json", "frozen.json", "protocol.json", "readout.csv"):
        if digest(HERE / name) != snapshot["sha256"]["fermi/" + name]:
            raise ValueError("Changed GBM input " + name)
    frozen = json.loads((HERE / "frozen.json").read_text())
    assert frozen["protocol"] == P
    if args.action == "recheck":
        blocks = json.loads((HERE / "validation/blocks.json").read_text())
    else:

        def capture(day):
            try:
                return extract(day, args.cache, frozen["rules"])
            except Exception as exc:
                return {"day": day, "error": repr(exc)}

        (args.out / "started.utc").open("x").write(dt.datetime.now(dt.timezone.utc).isoformat())
        with ThreadPoolExecutor(3) as pool:
            blocks = list(pool.map(capture, P["heldout"]))
        save(args.out / "blocks.json", blocks)
        (args.out / "completed.utc").write_text(dt.datetime.now(dt.timezone.utc).isoformat())
    evaluate(frozen, blocks, args.out)


if __name__ == "__main__":
    main()

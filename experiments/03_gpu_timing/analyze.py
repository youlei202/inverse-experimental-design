"""Offline checks for the held-out hardware measurements. No device required."""

import csv, datetime, hashlib, json, math, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, binom, beta
from settings import CARDS, PLANS, R
from acquire import make_inputs
import certificate as cert

HERE = Path(__file__).resolve().parent


def read(n, folder, key):
    return np.load(folder / str(n) / key, allow_pickle=False)


def check_seal(record="acquisition.json"):
    meta = json.loads((HERE / record).read_text())
    for name, digest in meta["sha256"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    return datetime.datetime.fromisoformat(meta["utc"]).timestamp()


def raw(leaf, it, j, n, cc):
    sample = np.load(leaf / f"record_{it}_{j}.npz")
    off = sample["offsets"].astype(np.int32)
    assert off.shape[1] == 32 and (off < 32).all()
    if j:
        off[:] = np.arange(32)
    predicted = 114 + 8 * np.array([np.bincount(line).max() for line in off])
    ticks = sample["ticks"].astype(np.int64)
    assert np.array_equal(predicted, ticks[: len(off)])
    saved = sample["packed"]
    z = ((saved[:, None] >> np.arange(0, 32, 2)) & 3).ravel()[: len(ticks)]
    assert np.array_equal(np.searchsorted([162, 186, 210], ticks, side="right"), z)
    for i in range(len(ticks) // n):
        y = ticks[i * n : (i + 1) * n]
        assert np.array_equal(np.bincount((y - 114) // 8, minlength=33), cc[it, j, i, :33])
        assert np.array_equal(np.bincount(z[i * n : (i + 1) * n], minlength=4), cc[it, j, i, 33:37])
        assert int(y @ np.arange(1, n + 1)) % 2**32 == cc[it, j, i, 39]


def best(p, q, n):
    k = int(binom.isf(0.05, n, p))
    c = (0.05 - binom.sf(k, n, p)) / binom.pmf(k, n, p)
    assert -0.000001 <= c <= 1.000001
    return k, c, float(binom.sf(k, n, q) + c * binom.pmf(k, n, q))


def polynomial(nbins, k):
    """Integer counts of lane assignments of length i with occupancy < k per bank."""
    row = [1] + [0] * 32
    for _ in range(nbins):
        row = [sum(math.comb(j, m) * row[j - m] for m in range(min(k, j + 1))) for j in range(33)]
    return row


def independent_null_signal(k):
    # First allocate the hot bank. Every other bin has weight 3, hot weight 35.
    r = polynomial(31, k)

    def mass(hot, other):
        return 1 - F(
            sum(math.comb(32, j) * hot**j * other ** (32 - j) * r[32 - j] for j in range(k)),
            (hot + 31 * other) ** 32,
        )

    return mass(1, 1), mass(35, 3)


def check_card(card, seal, table, constant=False):
    from fixed import SEEDS, SPECS

    directory = (
        HERE.parents[1] / "data/gpu_timing" / ("fixed" if constant else "observations") / card
    )
    plans = SPECS if constant else PLANS
    data = json.loads((directory / "device.json").read_text())
    assert data["utc"] > seal and not data["pilot"] and data["card"] == card
    assert data["seed"] == (SEEDS[card] if constant else CARDS[card][1])
    assert data["plans"] == [list(s) for s in plans]
    out = []
    audit = []
    recovered = []
    for n, r, k, m in plans:
        leaf = directory / str(n)
        lines = [json.loads(line) for line in (leaf / "log.jsonl").read_text().splitlines()]
        assert lines[0]["started"] and lines[-1]["complete"] and lines[-2]["done"] == R
        v = read(n, directory, "runs.npz")
        alt, coin = make_inputs(n, k, data["seed"])
        assert np.array_equal(alt, v["alt"]) and np.array_equal(coin, v["coin"])
        c = v["counts"]
        assert c.shape == (R, 1 + (n == 3456), 2 * k, 40)
        assert np.all(c[:, :, :, :33].sum(axis=-1) == n)
        assert np.all(c[:, :, :, 33:37].sum(axis=-1) == n)
        assert c[:, :, :, 0].sum() == 0
        assert np.array_equal(
            (c[:, :, :, :33] @ (np.arange(33, dtype="uint32") * 8 + 114)), c[:, :, :, 38]
        )
        for z, (l, h) in enumerate([(1, 6), (6, 9), (9, 12), (12, 33)]):
            assert np.array_equal(c[:, :, :, 33 + z], c[:, :, :, l:h].sum(axis=-1))
        for jj in range(c.shape[1]):
            for it in (0, R - 1):
                raw(leaf, it, jj, n, c)
            fails = c[:, jj, :, 37].sum(axis=1)
            audit.append(
                dict(
                    card=card,
                    n=n,
                    layout="transposed" if jj else "normal",
                    batches=R,
                    measurements=int(n * R * 2 * k),
                    marked=int(np.count_nonzero(fails)),
                    mismatches=int(fails.sum()),
                    peak_temp=max(t.get("temperature", 0) for t in lines),
                )
            )
            if jj:
                assert np.all(c[:, jj, :, 1] == n)
        assert lines[-2]["errors"] == int(c[:, :, :, 37].sum())
        # This version verifies exact clock agreement. Exceptions must be
        # analyzed from the error records, never discarded or silently replaced.
        assert not c[:, :, :, 37].any()
        hits = c[:, 0, :, {6: 34, 9: 35, 12: 36}[m] : 37].sum(axis=-1)
        full_clock_hits = c[:, 0, :, m:33].sum(axis=-1)
        assert np.array_equal(hits, full_clock_hits)
        reject = (hits >= 2) | ((hits == 1) & ((coin < 7) | (n != 4)))
        if constant:
            # Decision uses only the first two packed readings, even for long runs.
            labels = np.load(leaf / "prefix.npz")["labels"]
            assert labels.shape == (R, 2 * k, 2) and (labels < 4).all()
            for code in range(4):
                assert ((labels == code).sum(axis=2) <= c[:, 0, :, 33 + code]).all()
            for it in (0, R - 1):
                ticks = np.load(leaf / f"record_{it}_0.npz")["ticks"]
                starts = np.arange(0, 2 * k * n, n)
                starts = starts[starts + 1 < len(ticks)]
                z = np.searchsorted(
                    [162, 186, 210], ticks[starts[:, None] + np.arange(2)], side="right"
                )
                assert np.array_equal(z, labels[it, : len(starts)])
            reject = (labels > 0).any(axis=2)
        a = table[2 if constant else n]
        t = a["signal_fraction"]
        for target in [0, 1]:
            flag = alt == target
            rows = reject[flag]
            x = int(rows.sum())
            d = len(rows)
            theo = a["power" if target else "size"]
            bt = binomtest(x, d, theo)
            # Exact equal-tailed intervals, Bonferroni over ten rates per card.
            lo, hi = bt.proportion_ci(1 - 0.005 / 20, method="exact")
            out.append(
                dict(
                    card=card,
                    n=n,
                    law="signal" if target else "null",
                    runs=d,
                    threshold=a["cycles"],
                    rejections=x,
                    observed=x / d,
                    predicted=theo,
                    lower=float(lo),
                    upper=float(hi),
                    p_value=float(bt.pvalue),
                )
            )
        if constant:
            continue
        for b in (6, 9, 12):
            p, q = map(float, cert.tails(b))
            k0, eta, pwr = best(p, p + t * (q - p), n)
            b_hits = c[:, 0, :, b:33].sum(axis=-1)

            def freq(mode):
                z = b_hits[alt == mode]
                return float(np.mean(z > k0) + eta * np.mean(z == k0))

            recovered.append(
                dict(
                    card=card,
                    n=n,
                    cycles=114 + 8 * b,
                    expected_null=n * p,
                    boundary=k0,
                    coin=eta,
                    model_power=pwr,
                    observed_mean_size=freq(0),
                    observed_mean_power=freq(1),
                )
            )
    return out, audit, recovered


def check():
    seal = check_seal()
    bounds = cert.prove()
    for k in (6, 9, 12):
        assert independent_null_signal(k) == cert.tails(k)
    table = {r["n"]: r for r in bounds["plans"]}
    rows = []
    audits = []
    rc = []
    for card in CARDS:
        a, b, c = check_card(card, seal, table)
        rows += a
        audits += b
        rc += c
    assert len(rows) == 20 and len(audits) == 12
    failure_bound = len(audits) * math.exp(1.7 * 3 - (1 - math.exp(-1.7)) * R * 0.002)
    assert failure_bound < 0.005
    counts = dict(
        observations=sum(a["measurements"] for a in audits if a["layout"] == "normal"),
        matched_control=sum(a["measurements"] for a in audits if a["layout"] == "transposed"),
        mismatches=sum(a["mismatches"] for a in audits),
        predictions=len(rows),
        min_p_value=min(r["p_value"] for r in rows),
        empirical_min_power=min(r["observed"] for r in rows if r["law"] == "signal"),
        empirical_max_size=max(r["observed"] for r in rows if r["law"] == "null"),
        reject_predictions=sum(r["p_value"] < 0.005 / 20 for r in rows),
        failure_probability_bound=failure_bound,
    )
    return bounds, counts, rows, audits, rc


def save(output, results):
    output.mkdir(exist_ok=True, parents=True)
    for name, obj in zip(["bounds", "summary", "rates", "audit", "recalibration"], results):
        if isinstance(obj, dict):
            (output / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
        else:
            with (output / (name + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(obj[0]))
                w.writeheader()
                w.writerows(obj)


if __name__ == "__main__":
    r = check()
    print(json.dumps(r[1], indent=2))
    if len(sys.argv) > 1:
        save(Path(sys.argv[1]), r)
    assert r[1]["reject_predictions"] == 0
    print("The finite bounds and the recorded rates agree with the specified criteria.")

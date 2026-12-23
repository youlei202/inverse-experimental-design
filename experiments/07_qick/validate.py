"""Audit-gated scoring. No tuning or selection on the independently read data."""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import math
import platform
import time
from protocol import (
    ALPHA,
    EPSILON,
    HERE,
    PLANS,
    block,
    evaluate,
    fingerprint,
    laws,
    np,
    optimal,
    prob,
    project,
    save_counts,
    source_blocks,
    tally,
    write,
)
from fetch import digest, verify
from scipy.special import betaincinv

DATA = HERE.resolve().parents[1] / "data/qick"
FROZEN = DATA / "frozen"
SEED = 14427490
REPLAYS = 100_000_000
MC_RISK, SHOT_RISK = 0.005, 0.020


def decision(flo, fhi, dlo, dhi):
    if flo > ALPHA or dlo > EPSILON:
        return "fail"
    if fhi <= ALPHA and dhi <= EPSILON:
        return "pass"
    return "inconclusive"


def replay(counts, tests):
    """Direct multinomial draw of IID replay word counts, shared by every LUT."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    p, fg = laws(counts)
    result = {}
    for key, (j, n) in PLANS.items():
        # Union over all events on the 8**n words and both laws for each task.
        nwords = 8**n
        err = math.sqrt((nwords * math.log(2) + math.log(2 * len(PLANS) / MC_RISK)) / (2 * REPLAYS))
        p0, p1 = [rng.multinomial(REPLAYS, prob(x, n)) / REPLAYS for x in (p, fg[j])]
        power = float(p1 @ optimal(p0, p1, ALPHA))
        r = {}
        for rule, pol in tests[key].items():
            if len(pol.get("lifted", [])) != nwords:
                continue
            f, t = [float(x @ pol["lifted"]) for x in [p0, p1]]
            radius = (2 + 2**n) * err
            dlo, dhi = power - t - radius, power - t + radius
            r[rule] = dict(
                false_alarm=[f - err, f + err],
                power=[t - err, t + err],
                gap=[dlo, dhi],
                decision=decision(f - err, f + err, dlo, dhi),
            )
        oracle_err = (1 + 2**n) * err
        result[key] = dict(
            replay_trials_per_law=REPLAYS,
            seed=SEED,
            tv_radius=err,
            oracle=[power - oracle_err, power + oracle_err],
            rules=r,
        )
    return result


def shot_bounds(counts):
    """Conditional sensitivity assuming per-command IID shots with fixed laws."""
    # 8 cells, first two, last two, last four. Simultaneous over both commands.
    events = np.column_stack(
        [counts, counts[:, :2].sum(1), counts[:, 6:].sum(1), counts[:, 4:].sum(1)]
    )
    alpha = SHOT_RISK / (2 * events.size)
    rem = counts.sum(1, keepdims=True) - events
    lo = np.where(events == 0, 0.0, betaincinv(events, rem + 1, alpha))
    hi = np.where(rem == 0, 1.0, betaincinv(events + 1, rem, 1 - alpha))
    all_env = {}
    lower = []
    for j, key in enumerate(("G", "E")):
        c = 8 + j
        f0, f1 = lo[:, c].mean(), hi[:, c].mean()
        t0, t1 = lo[j, c], hi[j, c]
        # Bounds for alternative / mixture, with dependent numerator/denominator.
        rlo = 2 * lo[j, :8] / (lo[j, :8] + hi[1 - j, :8])
        rhi = 2 * hi[j, :8] / (hi[j, :8] + lo[1 - j, :8])
        chosen = np.arange(8) < 2 if j == 0 else np.arange(8) >= 6
        lam = rhi[~chosen].max()
        if lam <= rlo[chosen].min():
            maxloss = lam * (ALPHA - f0)
        else:
            maxloss = min(1.0, 2 * ALPHA) - t0
        minpower = t0 * min(1.0, ALPHA / f1)
        # Supplement with the best available single unused atom, when sufficient.
        if f1 <= ALPHA:
            extra = max(
                [0.0] + [rlo[i] for i in np.flatnonzero(~chosen) if lo[:, i].mean() >= ALPHA - f0]
            )
            minpower += extra * (ALPHA - f1)
        lower.append(minpower)
        all_env[key] = dict(
            false_alarm=[f0, f1],
            power=[t0, t1],
            oracle_lower=minpower,
            gap_upper=maxloss,
            lr_separation=bool(lam <= rlo[chosen].min()),
            lr_outside_upper=lam,
            lr_inside_lower=rlo[chosen].min(),
            certified=bool(f1 <= ALPHA and maxloss <= EPSILON),
        )
    opposite = bool(np.all(lo[0, :4] > hi[1, :4]) and np.all(lo[1, 4:8] > hi[0, 4:8]))
    if opposite:
        tv_upper = hi[1, 10] - lo[0, 10]
    else:
        tv_upper = min(1.0, np.maximum(0, hi[1, :8] - lo[0, :8]).sum())
    gap_lower = min(lower) - ALPHA * (1 + tv_upper)
    return dict(
        conditional_on_iid_shots=True,
        family_risk=SHOT_RISK,
        event_count=events.size,
        cell_and_tail_lower=lo,
        cell_and_tail_upper=hi,
        primary_shared3_and_switch=all_env,
        tv_upper=tv_upper,
        sign_certified=opposite,
        all_common_bits_gap_lower=gap_lower,
        all_common_bits_fail=bool(gap_lower > EPSILON),
    )


def benchmark(folder, model):
    # Same 10,000 rows, 11 repetitions. Measure warm in-memory software only.
    x = block(folder, "test", 0)
    k = model["columns"]
    w = np.asarray(model["weights"][:k])
    cuts = np.asarray(model["cuts"])
    cases = {
        "fixed_binary": [0] * 4 + [1] * 4,
        "switch_g": [1] * 2 + [0] * 6,
        "switch_e": [0] * 6 + [1] * 2,
        "shared3": [0, 0, 1, 1, 1, 1, 2, 2],
        "shared4": [0, 0, 1, 1, 2, 2, 3, 3],
        "finite8": list(range(8)),
    }
    report = {}
    for name, lut in cases.items():
        table = np.asarray(lut, dtype=np.uint8)
        bits = (len(set(lut)) - 1).bit_length()
        shifts = np.arange(bits, dtype=np.uint8)
        elapsed = []
        for _ in range(12):
            start = time.perf_counter_ns()
            z = table[np.searchsorted(cuts, x[:, :k] @ w)]
            frame = np.packbits((z[:, None] >> shifts) & 1)
            elapsed.append(time.perf_counter_ns() - start)
        report[name] = dict(
            bits=bits,
            rows=len(x),
            packed_bytes=frame.nbytes,
            median_ns_per_row=np.median(elapsed[1:]) / len(x),
            batch_ns_after_warmup=elapsed[1:],
        )
    return dict(
        kernel="single BLAS thread plus NumPy searchsorted and packbits",
        platform=platform.platform(),
        cpu=platform.processor(),
        bench=report,
    )


def ensure_snapshot():
    for line in (DATA / "lock.sha256").read_text().splitlines():
        checksum, path = line.split("  ", 1)
        if not (path.startswith("frozen/") or path == "train-hashes.json"):
            continue
        if digest(DATA / path) != checksum:
            raise ValueError(f"file changed after freeze: {path}")


def main(folder, out):
    ensure_snapshot()
    if out.exists():
        raise FileExistsError("Refusing to overwrite an existing validation.")
    model = json.loads((FROZEN / "model.json").read_text())
    tests = json.loads((FROZEN / "tests.json").read_text())
    start = datetime.now(timezone.utc).isoformat()
    verify(folder, "train")
    digests = verify(folder, "test")
    train = fingerprint(folder, "train")
    if hashlib.sha256(b"".join(sorted(train))).hexdigest() != model["training_sha256_set"]:
        raise ValueError("unexpected calibration rows")
    test = fingerprint(folder, "test")
    overlap = len(train & test)
    if overlap:
        raise ValueError("Records shared between training and test files")
    labels, data = project(folder, "test", model)
    states = np.searchsorted(model["cuts"], data[:, 0])
    counts = tally(states, labels)
    exact = evaluate(counts, labels, data, model, tests)
    draws = replay(counts, tests)
    bounds = shot_bounds(counts)
    groups = source_blocks(states, labels, tests)
    costs = benchmark(folder, model)
    out.mkdir(parents=True)
    save_counts(out / "test.csv", counts)
    write(out / "exact.json", exact)
    write(out / "iid_bounds.json", bounds)
    write(out / "conditional_replay.json", draws)
    write(out / "block_sensitivity.json", groups)
    write(out / "benchmark.json", costs)
    write(
        out / "integrity.json",
        dict(
            start_utc=start,
            end_utc=datetime.now(timezone.utc).isoformat(),
            lock=digest(DATA / "lock.sha256"),
            files=digests,
            duplicate_rows=overlap,
            train_rows=len(train),
            test_rows=len(test),
            label_transitions=np.flatnonzero(np.diff(labels))[:32],
            n_transitions=int(np.count_nonzero(np.diff(labels))),
        ),
    )
    print("Independent recorded shots", len(test), "row overlap", overlap)
    print("8-state input universal one-bit bound", exact["one_bit"])
    for key in PLANS:
        print(key, exact[key]["rules"]["shared3"], draws[key]["rules"]["shared3"]["decision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("build/qick/observed"))
    args = p.parse_args()
    main(args.folder, args.out)

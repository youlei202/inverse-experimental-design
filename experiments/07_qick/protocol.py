"""QICK record transforms, predetermined policy, fixed-rule evaluation."""

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).parent
ALPHA, TARGET, EPSILON = 0.2, 0.192, 0.03
PLANS = dict(G=(0, 1), E=(1, 1), E2=(1, 2))
PERCENTILES = [0.1, 0.192, 0.33, 0.5, 0.67, 0.808, 0.9]


def write(path, data):
    path.write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.tolist()
        )
        + chr(10)
    )


def save_counts(path, counts):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("class", "x", "count"))
        for key, row in zip("ge", counts):
            w.writerows((key, x, int(v)) for x, v in enumerate(row))


def block(folder, split, i):
    path = folder / f"{split}-{i:02d}.bin"
    return np.memmap(
        path, "<f8", "r", offset=128 if split == "test" and not i else 0, shape=(10000, 1540)
    )


def fingerprint(folder, split):
    result = set()
    for i in range(12 if split == "train" else 10):
        x = block(folder, split, i)
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite data in {split}")
        result.update(hashlib.sha256(row).digest() for row in x)
    if len(result) != (120000 if split == "train" else 100000):
        raise ValueError(f"duplicate input rows in {split}")
    return result


def fit_score(folder):
    means = [block(folder, "train", i).reshape(2, 5000, 1540).mean(1) for i in [0, 1]]
    x = block(folder, "train", 1)
    y = np.repeat([0, 1], 5000)
    choices = {}
    for k in list(range(16, 1537, 16)) + [1540]:
        m = means[0][:, :k]
        s = x[:, :k] @ (m[1] - m[0]) - m.mean(0) @ (m[1] - m[0])
        choices[k] = float(((s >= 0) == y).mean())
        if choices[k] >= 0.75:
            break
    if choices[k] < 0.75:
        raise ValueError("No acceptable prefix")
    pooled = (means[0] + means[1]) / 2
    # Stored raw columns are integer-valued float64. Integer weights make
    # thresholds and labels reproducible across different BLAS implementations.
    weights = np.rint((pooled[1] - pooled[0]) * 10000)
    return dict(
        columns=k,
        window_accuracy=choices,
        weights=weights,
        midpoint=float(weights[:k] @ pooled.mean(0)[:k]),
    )


def project(folder, split, model):
    y = np.load(folder / f"{split}Y.npy", allow_pickle=False)[:120000]
    if len(y) != (120000 if split == "train" else 100000) or set(y) != {0, 1}:
        raise ValueError("unexpected label file")
    if split == "train" and not np.array_equal(y, np.tile(np.repeat([0, 1], 5000), 12)):
        raise ValueError("unexpected training label layout")
    k, w = model["columns"], np.asarray(model["weights"])
    first = 2 if split == "train" else 0

    def run(i):
        a = block(folder, split, i)
        if np.max(abs(a)) * sum(abs(w)) >= 2**52 or (a != np.rint(a)).any():
            raise ValueError("unexpected ADC data type or range")
        return np.column_stack((a[:, :k] @ w[:k], a @ w))

    data = np.concatenate([run(i) for i in range(first, first + 10)])
    return y[first * 10000 :].astype(int), data


def tally(state, y):
    return np.array([np.bincount(state[y == j], minlength=8) for j in (0, 1)])


def laws(counts):
    fg = counts / counts.sum(1, keepdims=True)
    return fg.mean(0), fg


def prob(x, n):
    return x if n == 1 else np.outer(x, x).ravel()


def optimal(p, q, alpha):
    """Likelihood-ratio upper tail at the given operating point."""
    ratio = np.full(len(p), -1.0)
    np.divide(q, p, where=p > 0, out=ratio)
    order = np.argsort(-ratio, kind="stable")
    r = np.zeros(len(p))
    r[(p == 0) & (q > 0)] = 1.0
    available = alpha
    for i in order:
        if available < 1e-14:
            break
        if p[i] > 0:
            r[i] = min(1.0, available / p[i])
            available -= p[i] * r[i]
    return r


def frozen_table(p, q, n, mapping):
    code = np.asarray(mapping)
    d = int(max(code)) + 1
    a, b = [np.bincount(code, weights=x, minlength=d) for x in (p, q)]
    rule = optimal(prob(a, n), prob(b, n), TARGET)
    lookup = code if n == 1 else (code[:, None] * d + code).ravel()
    return dict(mapping=code.tolist(), table=rule.tolist(), lifted=rule[lookup].tolist())


def mass(pol, p, q, n):
    h = np.asarray(pol["lifted"])
    return float(h @ prob(p, n)), float(h @ prob(q, n))


def sum_survival(v, n, threshold):
    if n == 1:
        return float(np.mean(v >= threshold))
    # All ordered pairs, allowing replacement, without materialising N squared.
    v = np.sort(v)
    return float(1 - np.searchsorted(v, threshold - v, side="left").mean() / len(v))


def sum_cut(v, n):
    if n == 1:
        return float(np.sort(v)[-int(TARGET * len(v))])
    lo, hi = int(n * v.min()) - 1, int(n * v.max()) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sum_survival(v, n, mid) > TARGET:
            lo = mid
        else:
            hi = mid
    return float(hi)


def policies(counts, y, data, model):
    p, fg = laws(counts)
    scores = data[:, 0]
    midpoint = (scores >= model["midpoint"]).astype(int)
    candidates = {}
    for key, (j, n) in PLANS.items():
        q = fg[j]
        bits = [frozen_table(p, q, n, [int(i >= c) for i in range(8)]) for c in range(1, 8)]
        bestbit = max(bits, key=lambda t: mass(t, p, q, n)[1])
        binarycounts = np.stack([np.bincount(midpoint[y == i], minlength=2) for i in (0, 1)])
        bp, bfg = laws(binarycounts)
        choices = dict(
            finite8=frozen_table(p, q, n, list(range(8))),
            median_bit=frozen_table(p, q, n, [0] * 4 + [1] * 4),
            fixed_g=frozen_table(p, q, n, [0] * 2 + [1] * 6),
            fixed_e=frozen_table(p, q, n, [0] * 6 + [1] * 2),
            dedicated=bestbit,
            shared3=frozen_table(p, q, n, [0] * 2 + [1] * 4 + [2] * 2),
            shared4=frozen_table(p, q, n, [0] * 2 + [1] * 2 + [2] * 2 + [3] * 2),
            prefix_mid=frozen_table(bp, bfg[j], n, [0, 1]),
        )
        for col, name in enumerate(("prefix_score", "all_columns")):
            choices[name] = dict(
                threshold=sum_cut((2 * j - 1) * data[:, col], n), sign=2 * j - 1, column=col
            )
        candidates[key] = choices
    return candidates


def evaluate(counts, y, data, model, policies):
    p, fg = laws(counts)
    out = {}
    for key, (j, n) in PLANS.items():
        q = fg[j]
        oracle = float(prob(q, n) @ optimal(prob(p, n), prob(q, n), ALPHA))
        rows = {}
        for name, pol in policies[key].items():
            if name == "prefix_mid":
                bit = (data[:, 0] >= model["midpoint"]).astype(int)
                freq = np.array([np.bincount(bit[y == i], minlength=2) for i in range(2)])
                bp, bfg = laws(freq)
                f, t = mass(pol, bp, bfg[j], n)
            elif "threshold" in pol:
                # The two labels are exactly balanced on both complete pools.
                v = pol["sign"] * data[:, pol["column"]]
                if y.mean() != 0.5:
                    raise ValueError("unbalanced source pool")
                f = sum_survival(v, n, pol["threshold"])
                t = sum_survival(v[y == j], n, pol["threshold"])
            else:
                f, t = mass(pol, p, q, n)
            gap = oracle - t
            rows[name] = dict(
                false_alarm=f,
                power=t,
                finite_gap=gap,
                feasible=f <= ALPHA + 1e-12 and gap <= EPSILON + 1e-12,
            )
        out[key] = dict(oracle=oracle, rules=rows)
    tv = float(np.abs(fg[0] - fg[1]).sum() / 2)
    upper = ALPHA * (1 + tv)
    out["one_bit"] = dict(
        tv=tv,
        weaker_power_upper=upper,
        guaranteed_worst_gap=min(out[k]["oracle"] for k in ("G", "E")) - upper,
    )
    return out


def source_blocks(state, y, policies):
    """Separate checks per consecutive group of 5,000 shots of each class."""
    g, e = [state[y == i].reshape(10, 5000) for i in (0, 1)]
    report = []
    for left, right in zip(g, e):
        cnt = np.vstack([np.bincount(r, minlength=8) for r in (left, right)])
        p, fg = laws(cnt)
        rows = {}
        for name, (j, n) in PLANS.items():
            f, t = mass(policies[name]["shared3"], p, fg[j], n)
            alpha_power = prob(fg[j], n) @ optimal(prob(p, n), prob(fg[j], n), ALPHA)
            rows[name] = dict(false_alarm=f, power=t, gap=alpha_power - t)
        report.append(rows)
    return report

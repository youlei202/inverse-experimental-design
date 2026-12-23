"""Re-derive the exact one-bit minimax result using the packets, not analyze.py."""

from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ied.testing import power

BASE = Path(__file__).resolve().parents[2] / "data/gpu_power"
LIMIT = F(1, 20)


def unpack(path, width, n):
    b = path.read_bytes()
    assert len(b) == (width * n + 7) // 8
    whole = int.from_bytes(b, "big")
    return [(whole >> (len(b) * 8 - width * (i + 1))) % (1 << width) for i in range(n)]


def examine(rows):
    categories = []
    for role in ("control", "light", "heavy"):
        values = [x for r, x, g in rows if r == role]
        categories.append(tuple(F(values.count(x), len(values)) for x in range(8)))
    p, q, r = categories
    assert q[1] == r[6] == 1 and p[1] == p[6] == F(1, 25)
    assert power(p, q, 1, LIMIT) == power(p, r, 1, LIMIT) == 1
    mix = tuple((a + b) / 2 for a, b in zip(q, r))
    same = power(p, mix, 1, LIMIT)
    opposite = 2 * LIMIT
    cap = max(same, opposite)
    assert cap == F(5, 8)
    # This one decision rule attains the upper bound simultaneously.
    reject = lambda z: cap * int(z in (1, 6))
    rates = [sum(reject(i) * a for i, a in enumerate(law)) for law in categories]
    assert rates == [LIMIT, cap, cap]
    # The steady-control subset has no low/high mass.
    assert all(2 <= x < 6 for role, x, mode in rows if role == "control" and mode == "M")
    # A two by two minor of (q-p,r-p) stays nonzero for both nulls.
    for rho in [F(1, 25), F(0)]:
        assert (1 - rho) ** 2 - rho**2 > 0


def check(name):
    folder = BASE / name
    data = [json.loads(line) for line in (folder / "audit.jsonl").read_text().splitlines()]
    assert len(data) == 700
    packets = {
        k: unpack(folder / (k + ".bin"), w, len(data))
        for k, w in [("shared", 1), ("low", 1), ("high", 1), ("joint", 2), ("raw", 3)]
    }
    obs = []
    for i, d in enumerate(data):
        val = statistics.median(mw for _, mw in d["polls"])
        state = sum(val >= w for w in (160000, 275000, 300000, 330000, 365000, 405000, 565000))
        assert packets["raw"][i] == state
        assert packets["low"][i] == (val < 275000)
        assert packets["high"][i] == (val >= 405000)
        assert packets["shared"][i] == (val < 275000 or val >= 405000)
        assert packets["joint"][i] == (1 if val < 275000 else 2 if val >= 405000 else 0)
        obs.append((d["role"], state, d["mode"]))
    for pos in range(0, 700, 35):
        block = obs[pos : pos + 35]
        assert [sum(t == role for t, _, _ in block) for role in ("control", "light", "heavy")] == [
            25,
            5,
            5,
        ]
        examine(block)
    examine(obs)
    return json.loads((folder / "start.json").read_text())["device"]["uuid_hash"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert check("same") != check("transfer")
    print("Independent bit decoding and exact power check: 40 blocks and 2 pooled tables")

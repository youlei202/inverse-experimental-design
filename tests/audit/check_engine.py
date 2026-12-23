"""Verify count tables against ordered outcomes for random categorical laws."""

import random
from pathlib import Path
from fractions import Fraction as F
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ied as engine
from audit.new_cases import aggregate, beta, fixed_rejection, masses


def random_law(rng, d):
    a = [rng.randrange(6) for _ in range(d)]
    if not sum(a):
        a[rng.randrange(d)] = 1
    return masses(a)


def cases(trials=200):
    rng = random.Random(9711)
    zeros, random_ties = 0, 0
    for _ in range(trials):
        d, z = rng.randrange(1, 6), rng.randrange(1, 5)
        p, q = random_law(rng, d), random_law(rng, d)
        kernel = tuple(random_law(rng, z) for _ in range(d))
        pz, qz = aggregate(p, kernel), aggregate(q, kernel)
        n = rng.randrange(1, 5)
        alpha = F(rng.randrange(21), 20)
        for u, v in ((p, q), (pz, qz)):
            expected = beta(u, v, n, alpha)
            table = engine.test_table(u, v, n, alpha)
            assert table["n"] == n and table["labels"] == len(u)
            lookup = {tuple(r["counts"]): F(r["prob"]) for r in table["reject"]}

            def reject(word):
                counts = tuple(word.count(k) for k in range(len(u)))
                return lookup.get(counts, F(0))

            assert len(lookup) == len(table["reject"])
            assert fixed_rejection(u, n, reject) == alpha
            assert fixed_rejection(v, n, reject) == expected
            assert engine.power(u, v, n, alpha) == expected
            assert engine.apply_table(u, table) == alpha
            assert engine.apply_table(v, table) == expected
            zeros += 0 in u
            random_ties += any(0 < prob < 1 for prob in lookup.values())
        assert engine.replay(p, kernel, table) == alpha
        assert engine.replay(q, kernel, table) == expected
    return dict(
        correct_tables=2 * trials,
        zero_background_cells=zeros,
        tables_with_randomized_rejection=random_ties,
    )


def invalid_inputs():
    table = engine.test_table((1, 0), (0, 1), 1, "1/2")
    for kernel in (((1, 0), (1,)), ((1, 0), (0, 1, 0))):
        try:
            engine.replay(("1/2", "1/2"), kernel, table)
        except ValueError:
            continue
        raise AssertionError("A ragged stochastic matrix passed validation")


if __name__ == "__main__":
    print(cases())
    invalid_inputs()

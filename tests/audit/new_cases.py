"""Small independent oracles for the laboratory software.

The test cases do not import the design implementation. All probability checks
here use rational arithmetic and ordered observation words.
"""

from fractions import Fraction as F
from itertools import product
from math import prod


def masses(nums):
    return tuple(F(i, sum(nums)) for i in nums)


def beta(p, q, n, alpha):
    words = product(range(len(p)), repeat=n)
    rows = [(prod(p[i] for i in x), prod(q[i] for i in x)) for x in words]
    answer, budget = F(0), F(alpha)
    if not 0 <= budget <= 1:
        raise ValueError("Invalid size")
    answer += sum(v for u, v in rows if u == 0)
    for lr, mass in sorted(((v / u, u) for u, v in rows if u > 0), reverse=True):
        used = min(mass, budget)
        answer += used * lr
        budget -= used
    assert budget == 0
    return answer


def aggregate(p, kernel):
    assert len(kernel) == len(p)
    assert all(len(row) == len(kernel[0]) and sum(row) == 1 and min(row) >= 0 for row in kernel)
    return tuple(sum(u * v for u, v in zip(p, col)) for col in zip(*kernel))


def fixed_rejection(p, n, rejection_probability):
    """Evaluate the actual test on ordered words, including boundary draws."""
    answer = F(0)
    for word in product(range(len(p)), repeat=n):
        prob = rejection_probability(word)
        assert 0 <= prob <= 1
        answer += prod(p[i] for i in word) * prob
    return answer


NULL = (30, 15, 25, 30)
PLANS = (
    ((2, 8, 72, 18), 1, F(1, 4), F(72, 100)),
    ((10, 73, 4, 13), 1, F(15, 100), F(73, 100)),
    ((8, 7, 9, 76), 2, F(9, 100), F(76, 100) ** 2),
)


def three_plans():
    """Joint minimum four, switchable minimum two, tolerance .01.

    The first two decisions require reporting whether x=2, x=1.
    For the third, granting the second observation raw and fixing it to 3
    gives the decision x=3. The four response triples differ. The resulting
    lower bound is valid for stochastic encoders and decoders as well.
    """
    p = masses(NULL)
    signs, gaps = [], []
    for j, (nums, n, alpha, expected) in enumerate(PLANS):
        q = masses(nums)
        assert beta(p, q, n, alpha) == expected
        bit = (2, 1, 3)[j]
        assert p[bit] ** n == alpha and q[bit] ** n == expected
        lam = (1, 1, 4)[j]
        dual = lam * alpha + sum(
            max(F(0), prod(q[i] for i in w) - lam * prod(p[i] for i in w))
            for w in product(range(4), repeat=n)
        )
        assert dual == expected
        values = [q[i] * q[3] ** (n - 1) - lam * p[i] * p[3] ** (n - 1) for i in range(4)]
        signs.append([int(v > 0) for v in values])
        gaps.extend(map(abs, values))
    assert len(set(zip(*signs))) == 4
    assert min(gaps) == F(7, 100)
    assert min(gaps) > F(3, 100)
    return dict(
        powers=[str(row[-1]) for row in PLANS],
        fixed_minimum=4,
        switch_minimum=2,
        lower_worst_loss_at_three=str(min(gaps) / 3),
    )


def ties_and_noise():
    p = masses((10, 20, 10, 10))
    q = masses((25, 10, 5, 10))
    alpha = F(1, 8)
    assert beta(p, q, 1, alpha) == F(5, 16)
    assert beta(q, q, 4, alpha) == alpha
    t = [(F(1, 3), F(2, 3)), (0, 1), (F(1, 2), F(1, 2)), (1, 0)]
    pt, qt = aggregate(p, t), aggregate(q, t)
    assert beta(pt, qt, 3, alpha) <= beta(p, q, 3, alpha)
    return dict(random_binary=str(beta(pt, qt, 3, alpha)), full=str(beta(p, q, 3, alpha)))


if __name__ == "__main__":
    print(three_plans())
    print(ties_and_noise())

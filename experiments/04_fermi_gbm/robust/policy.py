"""One fixed PHA-to-label mapping. All analysis functions use only labels.

Call encode(channel) before a task is chosen. Then either obtain a conditional
decision from background proportions or use the randomized rank procedure.
"""

from fractions import Fraction as F
from numbers import Integral

ALPHA = F(1, 20)
GUARD = F(97, 2000)
ENERGIES = (50, 100)
CORE = {50: 1, 100: 2}
SHOULDER = 3
CODES = tuple(
    1 if 31 <= x <= 34 else 2 if 47 <= x <= 53 else 3 if x in (30, 35, 36, 45, 46) else 0
    for x in range(128)
)


def require_integer(value, upper):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < upper:
        raise ValueError(f"expected integer between 0 and {upper - 1}")
    return int(value)


def encode(channel):
    return CODES[require_integer(channel, 128)]


def core(energy):
    if energy not in ENERGIES:
        raise ValueError("the task must be 50 or 100 keV")
    return CORE[energy]


def mass4(mass):
    if len(mass) != 128 or min(mass) < 0:
        raise ValueError("128 non-negative values required")
    result = [0] * 4
    for value, code in zip(mass, CODES):
        result[code] += value
    return tuple(result)


def calibrated_test(energy, background, budget=GUARD):
    """Four rejection probabilities indexed by label. Use background label counts."""
    k = core(energy)
    counts = tuple(F(str(n)) for n in background)
    if len(counts) != 4 or min(counts) < 0 or not sum(counts) or not 0 <= budget <= ALPHA:
        raise ValueError("invalid calibration or budget")
    remaining = F(str(budget)) * sum(counts)
    h = [F(0)] * 4
    for i in (k, SHOULDER):
        h[i] = min(F(1), remaining / counts[i]) if counts[i] else F(1)
        remaining -= counts[i] * h[i]
    return tuple(h)


def rank_probability(energy, candidate, controls):
    """Probability of rejection, integrating random tie order and the last rank.

    The candidate must be chosen without inspecting its code. The reference
    positions must be drawn without replacement, excluding the candidate.
    With 499 controls, the rejection region comprises the first 25 out of 500.
    """
    k = core(energy)
    candidate = require_integer(candidate, 4)
    counts = [0] * 3

    def tier(code):
        return 0 if code == k else 1 if code == SHOULDER else 2

    for y in controls:
        counts[tier(require_integer(y, 4))] += 1
    i = tier(candidate)
    budget = ALPHA * (1 + sum(counts)) - sum(counts[:i])
    return max(F(0), min(F(1), budget / (counts[i] + 1)))


def decide(probability, rng):
    """Pass an independent RNG such as random.Random(seed)."""
    p = F(str(probability))
    if not 0 <= p <= 1:
        raise ValueError("invalid probability")
    return rng.randrange(p.denominator) < p.numerator

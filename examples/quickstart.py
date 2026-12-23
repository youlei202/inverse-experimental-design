"""Reproduce the two tests in Figure 1 using exact rational probabilities."""

from fractions import Fraction as F

from ied import power
from ied.bounds import roc_bound
from ied.model import Point

# Readings are ordered low, intermediate, high.
BACKGROUND = (F(80, 100), F(16, 100), F(4, 100))
SIGNAL = (F(10, 100), F(40, 100), F(50, 100))
SIZE = F(4, 100)


def main():
    plans = []
    for n in (1, 2):
        full = power(BACKGROUND, SIGNAL, n, SIZE)
        plans.append(Point(BACKGROUND, SIGNAL, n, SIZE, full))
        print(f"Full power at n = {n}       {float(full):.2%}")

    # The target for each plan is its own optimum. The worst shortfall is
    # therefore the largest power loss from using a single bit for both.
    low, high, flags, _ = roc_bound(plans, tol=F(1, 10**11), max_nodes=2000)
    print(f"Flag an intermediate     {float(flags[1]):.2%} of the time")
    if high - low > F(1, 10**8):
        raise ArithmeticError("Increase the search budget for a tighter bound")
    print(f"Minimum worst loss       {float(100 * high):.2f} percentage points")
    if low > F(5, 100):
        print("At five points of allowed loss, one shared bit fails.")
        print("Three labels preserve every reading and suffice for both tests.")


if __name__ == "__main__":
    main()

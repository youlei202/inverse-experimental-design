"""Finite memoryless readouts and the distributions they induce."""

from .testing import F, ZERO, apply_table, distribution


def encode(indices):
    """Return the stochastic matrix of a deterministic, zero-based mapping."""
    indices = tuple(indices)
    if (
        not indices
        or any(type(i) is not int or i < 0 for i in indices)
        or len(set(indices)) != max(indices) + 1
    ):
        raise ValueError("Supply a dense list of zero-based output labels")

    return tuple(tuple(F(int(i == j)) for j in range(max(indices) + 1)) for i in indices)


def project(p, kernel):
    """Push a distribution through a stochastic matrix."""
    p = distribution(p)
    kernel = tuple(map(distribution, kernel))
    if len(p) != len(kernel):
        raise ValueError("A readout row is required for every input")
    if not kernel or not kernel[0] or any(len(row) != len(kernel[0]) for row in kernel):
        raise ValueError("The readout must be a nonempty rectangular matrix")
    return tuple(
        sum((mass * row[j] for row, mass in zip(kernel, p) if row[j]), ZERO)
        for j in range(len(kernel[0]))
    )


def replay(p, kernel, table):
    """Calculate the rejection probability of an already chosen decision table."""
    return apply_table(project(p, kernel), table)

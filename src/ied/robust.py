"""Evaluate the same finite readout under several testing plans."""

from .testing import power
from .readouts import project


def power_losses(kernel, plans):
    """Return full power minus optimally recalibrated power for each plan.

    Each plan is (background, signal, n, alpha). Its distributions may change
    between plans. The readout is fixed before the choice of plan. The test
    may use the plan and all n labels, including randomization at the boundary.
    """
    losses = []
    for p, q, n, alpha in plans:
        full = power(p, q, n, alpha)
        recorded = power(project(p, kernel), project(q, kernel), n, alpha)
        losses.append(full - recorded)
    if not losses:
        raise ValueError("Provide at least one plan")
    return tuple(losses)

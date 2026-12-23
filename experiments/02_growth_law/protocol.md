# Finite growth experiment

This is a numerical study on synthetic probability tables. The growth theorem in section S4 predates this study. Exploratory calculations before this plan examined probability spacings and Hellinger bounds to find an informative range. The fixed twelve-octave spacing is a positive control chosen with those calculations. The other shapes and all complete sweeps will be reported. Local hashes record versions, without external preregistration.

## Frozen design

For each instrument fix one input alphabet, one full-support null P and one signal shape Q for the entire sweep. Under the alternative a reading has law (1-t)P+tQ. Draws are independent. The recorder applies one stochastic matrix with private independent coins per reading. Only the test can depend on the plan. All sizes are 0.05, all power tolerances 0.05 against the full-data optimum, with dedicated-bit slack at least 0.01.

At a knot of exponent e, upper tails have masses 0.05 / 2^e under P and v under Q. Start at e=6, v=1/2. Stop at the first knot at or above 222. Complete each law with an ordinary background category. Use the same instruments at every cap.
- Regular uses gaps of 12 and multiplies v by 1/5 at each knot.
- Irregular uses integer gaps from 12 to 17 and multipliers 0.18 to 0.22 in steps of 0.01. Use Python random.Random(20261222), drawing gap then numerator independently with randint at every step.
- Fine uses gaps of one and multiplies v by 7/8. This geometric tail has no distinguished twelve-octave scales.

Use the 1537 lengths (8+b) 2^(e-3) for e=6,...,197 and b=0,...,7, plus 2^198. Write G(u) for the upper tail of Q at background mass u, interpolating linearly within each atom. Define t(n)=3.25 / [n G(0.05/n)]. The dedicated bit selects that tail. Reject after any hit. This gives a common analytic lower bound on full power without needing to enumerate product samples.

## Targets

1. For each of 193 caps N=2^6,...,2^198 and K=1,...,24, bracket the worst minimum label count over up to K plans from that instrument and prefix of lengths. At each length allow t from t(n) to 1. Success of an increasing test at the weakest signal with power at least 0.95 is sufficient for all stronger mixtures. Report endpoints and equality, never promote a gap to a measured minimum. The unrestricted worst case in the paper can only be lower-bounded by these finite families.
2. Examine unoptimized menus for 16 caps N=2^(6+12h), h=1,...,16 and K=1,...,24. Space indices evenly from the first length to the cap, rounded to the nearest index (ties to even). For K=1 take the cap. Every plan uses t(n). Do not maximize over subsets. Compare the lower and upper curves with the extremal menus.
3. For negative controls fix t at t(64) while changing lengths only. Also check a binary sufficient statistic experiment giving the first tail alternative probability 3.25/64 and preserving both conditional distributions. Test the first 64 observations only. A constant label cannot pass.
4. Search the GPU for feasible partitions by sharing single tail counts. For lower bounds seek disjoint necessary cut intervals, using data processing of Hellinger affinity on the product law when an interval is collapsed. Recheck every reported witness independently of the GPU using exact rational inputs and outward rounding. Failure to find a rule is not an impossibility result. Check sorting, endpoints, sizes, powers and the one-bit margin.
5. Freeze candidate rules before GPU Monte Carlo. For all 193 dyadic lengths per shape, replay the shared rule under both laws with 262144 trials each. Use geometric waiting times for indicator hits. Cross-check by directly sampling original categories and applying the deployed randomization on the first six dyadic lengths per shape, 65536 trials per law. Use independent deterministic seeds. Compare prediction and frequency by simultaneous two-sided Hoeffding bounds at family error 0.01 over both replay modes. Preserve misses. Simulation checks selected rules. It cannot certify optimality, convergence or physical performance.

Acceptance of the primary regular demonstration requires strict increases with K and with the number of available scales, a resolved plateau when K exceeds the number of needed cuts, and the constant two-label controls. The irregular and fine sweeps assess dependence on the chosen geometry. No fit of an asymptotic constant or claim of empirical proof of the theorem is planned.

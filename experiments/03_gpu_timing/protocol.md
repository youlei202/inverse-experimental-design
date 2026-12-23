# Readout cost on physical GPU timing streams

The discovery card was local RTX 5090 index 0. We tested the cycle mapping and the acquisition program there, explored hotspot strengths, tail probabilities, lengths and interval bounds, then chose this specification. Index 1 and index 2 are reserved for the following two tests of these predictions. The local record is for version control. The time and authorship of this record have no independent certification.

## Randomized inputs and measurements

Each observation is a warp following four dependent 32-bit shared-memory loads per lane. All lanes access distinct words. Normally each lane selects one of 32 banks independently and uniformly. In a perturbed observation, a uniform bank is chosen for the whole warp. Each lane uses it with probability 1/4 and otherwise samples a uniform bank. The alternative produces a perturbed observation independently with probability t. The probability under the null is zero. No time delays are inserted. The term signal refers to this real intervention on addresses, not spontaneous hardware faults. A fresh input matrix is built before timing. The timing kernel has no access to the plan, rate or class. A separate recorder receives only elapsed cycles, generates a packed two-bit stream at thresholds 162, 186, 210, then a different kernel checks bank occupancy. The expected timing for maximum occupancy m is 114+8m cycles. We test the entire timing sequence for departures. The physical clock reading, saturated at 65535 cycles, is the full observation.

On each reserved card, run 8,192 independently generated paired batches at each of the five lengths. Randomly swap the conditions within each pair. The rates below are integers divided by 2^32. Random draws use the fixed seeds and generators specified in the code. Assume the pseudorandom draws model independent draws. A test may read only the packed labels for its own run and use private randomness. One recording rule acts separately on each reading with fresh private randomness, no memory and no access to the run length. Labels can be coarsened. Count observations at or above the indicated threshold. Reject on any hit, except at length four, where two hits suffice and one hit triggers rejection with probability 7/8.

|n|rate numerator|pairs per batch|cycles|expected false alarm probability|expected power|
|---:|---:|---:|---:|---:|---:|
|2|3865470566|32|162|.02657|.96656|
|3|3435973837|32|162|.03959|.97984|
|4|3092376453|32|162|.04601|.97274|
|3456|7945689|8|186|.04481|.96726|
|12288000|8590|1|210|.04202|.96812|

## Primary predictions

Test size at most .05. Power loss relative to the optimal full-clock test at most .04 for a dedicated bit and .05 for a shared readout. Across the finite menu through each length cap, a recorder can serve every plan with 2, 3 and 4 labels, respectively, at caps 4, 3456 and 12288000. The same counts are necessary even if lists are limited to three plans, with witnesses (2,3,4), (2,3,3456), (2,3456,12288000). Test on each reserved card separately. Report empirical rejection counts and fractions whether or not they fall inside the targets. Require simultaneous agreement with the ten per-card predicted rates by two-sided exact binomial tests with Bonferroni threshold .005/20, using unrounded model values. Verify label-based decisions independently of the clock check.

The design law follows by counting partitions of 32 into bank occupancies. Even after giving an ideal memoryless recorder the entire address vector, likelihood ordering forces one cut in each of (0.001,1), (0.0000003,0.001), and (0,0.0000003) for the respective lengths 2, 3456 and 12288000. Merge the corresponding interval, reveal everything else and bound power at size .052. Use multipliers .61, 1.30 for the last two, granting automatic detection below each interval and bounding the remaining affinity outside it. Require the no-cut upper bound to be more than .054 below the corresponding dedicated power. This leaves .002 on either side for timing discrepancies. Any constant label fails. The upper construction requires size at most .048 and power at least .962 on ideal timings. The calculation concerns sizes and powers over randomized runs, not an asymptotic fit.

## Controls and uncertainty

As a paired hardware control at length 3456, transpose the shared-memory array on the identical offset matrix. No two lanes now use the same bank. Predict 122 cycles for every reading, so the recorded channel loses the signal. As an analytical control, fixing t at the two-observation strength allows every run to use its first two readings under the ideal law. For the weakening sequence also calculate the best recalibrated test of the original 162-cycle bit.

Mark a batch if any timestamp differs from the stated mapping. Keep every batch including mismatches. For each of 12 card-by-length-by-layout sequences require at most three marked batches among 8192. At lambda=1.7 the probability of at most three marks when the mean conditional probability of marking exceeds .002 is bounded by exp(3 lambda - 8192*.002*(1-exp(-lambda))). A union bound over all 12 is below .005. This covers drift between batches under fresh inputs conditional on past batches. The resulting total variation guarantee concerns a run in the observed operating regimes averaged over the conditional laws, with no promise about future regimes. Test sizes and powers differ from ideal by at most .002 for every fixed decision on such a run. Under nonzero discrepancies the binomial comparison is a diagnostic of the ideal reference obtained from the logged exceptions. Keep raw observed frequencies separate. Disagreement or thermal stoppage must be reported. No replacing a card or seed after inspecting outcomes.

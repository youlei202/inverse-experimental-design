# Fig. 3 · Which memory delays should a GPU keep?

One reading measures the clock cycles for four dependent shared-memory loads per lane of a 32-thread group. A controlled perturbation makes several threads more likely to access the same memory bank. The recorder assigns each measured time to an interval.

![Observed timing tails, recalibrated bit performance, detection frequencies and the required timing partitions](../../docs/assets/timing.png)

At 5% false alarms, allowing five percentage points of power loss, the three lists of run lengths in panel D require two, three and four labels. With perturbations fixed at 90%, a single bit covers all five lengths. Panels A and C use measurements from two RTX 5090 processors in one workstation. Panel B gives model optima after recalibration. Panel D combines achievable thresholds with the lower bounds and the allowance for timing errors.

## Reproduce without a GPU

```bash
make verify STUDY=gpu_timing
python figures/render.py --figure 3
```

[validate.py](validate.py) reconstructs the assignments and decision coins, checks the measured histograms, sampled time and address records and packed labels, then regenerates nine output files. [certificate.py](certificate.py) bounds the performance of smaller stationary memoryless readouts with fresh private randomness. The observed minima depend on this readout class and these operating conditions.

To keep the regenerated tables, run `python experiments/03_gpu_timing/validate.py build/timing`. Compare [costs.csv](../../results/gpu_timing/costs.csv), [rates.csv](../../results/gpu_timing/rates.csv) and [fixed_rates.csv](../../results/gpu_timing/fixed_rates.csv).

## Read the measurements

The [input directory](../../data/gpu_timing/) separates `pilot`, `observations` and `fixed`. Only the last two series enter the reported comparisons. Each card and run length has a `runs.npz`. The primary count array has axes for batch, layout, run within batch and statistic.

| Index | Statistic |
| --- | --- |
| 0 | Times outside the reference clock lattice |
| 1–32 | Histogram counts for $114+8j$ cycles at index $j$ |
| 33–36 | Counts of the four labels unpacked from the recorded stream |
| 37 | Disagreements between measured and address-predicted cycles |
| 38–39 | Sum and position-weighted sum of cycles modulo $2^{32}$ |

The measured clock is read before encoding. The two-bit stream packs 16 labels per word, starting at the low bits. The archive retains samples from the first and last batches and all per-run summaries. The complete raw timing stream was not saved. At fixed strength, the first two labels of each ordinary run are also retained.

## Optional reconstruction and acquisition

With [the GPU environment](../../docs/reproduction.md#optional-gpu-work), run the following from the repository root on an idle compatible GPU. This reconstructs the pseudorandom addresses and checks them against the archived measurements.

```bash
study=experiments/03_gpu_timing
python "$study/replay.py" 0 build/replay-main
python "$study/replay.py" check build/replay-main
python "$study/replay.py" 0 build/replay-fixed fixed
python "$study/replay.py" check build/replay-fixed fixed
```

New acquisition uses [settings.py](settings.py) for card indices and seeds. The original host used card A at index 1 and B at index 2. Check local device assignments first. The programs require new output paths and stop on excessive temperatures. Compiler, load and hardware can change the measured clock law.

```bash
study=experiments/03_gpu_timing
python "$study/acquire.py" A build/repeat/observations/A
python "$study/fixed.py" A build/repeat/fixed/A
```

Use B in both places for the second card. Inspect discrepancies before applying the bounds to a new acquisition. The offline checks always use the files in `data/gpu_timing`.

[Protocol](protocol.md) · [Fixed-strength control](control.md) · [Figure source](../../figures/fig3_gpu_timing.py) · [Full size](../../docs/assets/timing.png)

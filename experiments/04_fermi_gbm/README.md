# Fig. 4 · When can an old encoding be recalibrated?

For each observation period the background is a 128-channel histogram from Fermi GBM detector n0. Under a signal, the channel of a uniformly sampled event is replaced with probability one half by a draw from the 50 or 100 keV detector response. Each test requires at most 5% false alarms, at least 30% power and at most five points of loss relative to full resolution.

![Performance of the old encoding and a new four-label rule over 56 January backgrounds](../../docs/assets/gbm.png)

Calibration used 2024 data. The original rule passed both tests on **51 of 56** January backgrounds in 2025 and 2026. Recalibration recovered three days. No three-label readout could cover all 56. Adding a fourth label for five edge channels kept the same two-bit storage width.

All 56 January backgrounds entered the redesign. Ranking the candidate against 499 local reference events passed on each of them. The 499 reference labels cost 998 additional bits. On the [February transfer](../../results/fermi_gbm/robust/february/report.json), 54 of 56 scheduled days passed. One segment was unavailable and the 100 keV test on 11 February 2026 lost 6.53 percentage points.

## Reproduce

```bash
make verify STUDY=fermi_gbm
python figures/render.py --figure 4
```

The offline check reconstructs the 2024 empirical tests, verifies the January histograms and scores, and recomputes the February results. [certify.py](robust/certify.py) verifies the finite lower bounds. [review.py](robust/review.py) computes the reference probabilities independently. For a check against the FITS files, see the [archive instructions](../../docs/reproduction.md#original-instrument-files).

[Data](../../data/fermi_gbm/) · [Channel map](../../results/fermi_gbm/robust/results/mapping.csv) · [Scores](../../results/fermi_gbm/robust/results/scores.csv) · [Figure source](../../figures/fig4_fermi_gbm.py) · [Full size](../../docs/assets/gbm.png)

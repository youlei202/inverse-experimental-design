# Reproduction guide

Clone the repository with Git on a system supporting symbolic links. The examples below use a POSIX shell and run from the repository root. Python 3.11 and 3.12 are tested. Keep Python assertions enabled.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper]'
make demo
make test
make verify
make figures
```

The `paper` extra installs NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.11.2. The core library and the detector example run without these dependencies. Offline reproduction uses the bundled tables and GPU records. It does not require GPU drivers, access to a cluster or an external data service.

## Follow one result

Choose a value from the second column for `make verify STUDY=gpu_timing`. Alternatively use `python experiments/verify.py gpu_timing`. Run `python figures/render.py --figure 3` for a single figure. Omitting `--figure` regenerates all six.

| Paper | Study | Source | Figure output |
| --- | --- | --- | --- |
| Fig. 1 · S2 | `shared_readout` | [Minimax loss](../experiments/01_shared_readout/) | `conflict.pdf` |
| Fig. 2 · S10 | `growth_law` | [Finite grid](../experiments/02_growth_law/) | `growth.pdf` |
| Fig. 3 · S11 | `gpu_timing` | [Clock data](../experiments/03_gpu_timing/) | `timing.pdf` |
| Fig. 4 · S8–S9 | `fermi_gbm` | [GBM backgrounds](../experiments/04_fermi_gbm/) | `gbm.pdf` |
| Fig. S1 · S3 | `signal_rank` | [Region counts](../experiments/05_signal_rank/) | `cost.pdf` |
| Fig. S2 · S6 | `gpu_power` | [Board power](../experiments/06_gpu_power/) | `gpu.pdf` |
| S7 | `qick` | [Qubit replay](../experiments/07_qick/) | [Decisions](../results/qick/bridge/decision.csv) |

`make test` checks the reusable package and command line against independent calculations. `make verify` first checks the [distributed file digests](../data/checksums.sha256), then recalculates the study results. A successful check includes reproduction of missed detection or false alarm targets where reported. Floating-point comparisons of newly computed tables allow numerical roundoff. Discrete counts and decisions must match. See `build/verification/` for a transcript of each study.

The figure scripts read the reference tables and write PDFs and PNGs to `build/figures/`. `make assets` also refreshes the README previews and both hand-coded diagrams. The [growth-law protocol](../experiments/02_growth_law/protocol.md) and [timing protocol](../experiments/03_gpu_timing/protocol.md) explain the supplementary controls.

## Supplementary tables

| Table | How to reconstruct the entries |
| --- | --- |
| S1 | In [scores.csv](../results/fermi_gbm/robust/results/scores.csv), group `old_frozen` by day and retain any day with a failed test. Use the maximum size and loss across energies. Omit loss when size exceeds 0.05. Compare minimum power and maximum loss for `old_retuned`. |
| S2 | In [model.py](../experiments/02_growth_law/model.py), enumerate the interior tail boundaries of each `Law`. One plus the boundary count is the alphabet size. |
| S3 | Select the alternative rows of [transition.csv](../results/growth_law/transition.csv) in order. Match the regular signal fraction at each length from `Law`. The readout sends the intermediate band into the rarer flag with probability 1/585. The `coin` column refers to the final decision. |
| S4 | In [grid.csv](../results/growth_law/grid.csv) select `kind=prefix`. Count `exact=1` by shape. Read label and bit bounds at `K=24` and `log2_N=198`. |
| S5 | Combine [timing thresholds](../results/gpu_timing/bounds.json) and [rejection counts](../results/gpu_timing/rates.csv) by length, card and condition. Use the [fixed-rate series](../results/gpu_timing/fixed_rates.csv) for the control. |

## Validate a frozen readout

The CLI keeps calibration and validation separate. Use the supplied QICK example with empty output directories.

```bash
ied design data/qick/frozen/method.json data/qick/frozen/calibration.csv --out build/qick-design
ied validate build/qick-design/frozen.json results/qick/observed/test.csv --out build/qick-validation
```

The validation command checks the accompanying digest and keeps the selected decisions fixed. The [reference decision table](../results/qick/bridge/decision.csv) shows the comparison. `fixed_2` fails, while `fixed_3` and `switch_2` pass in the pooled empirical model. The `iid` column requires additional sampling assumptions.

## Original instrument files

These optional checks download several gigabytes into a new local cache. Providers can change file availability. The checks use the recorded digests to identify the versions analyzed.

**Fermi GBM.** Use Python 3.12 for the pinned Astropy version. The first command installs the FITS dependencies. The second checks all 111 available 2025 and 2026 files, channel histograms and packed label streams.

```bash
python -m pip install -r experiments/04_fermi_gbm/fermi/requirements.txt
python experiments/04_fermi_gbm/robust/check_raw.py cache/january cache/february --download
```

For the 2024 replay, run `python experiments/04_fermi_gbm/fermi/gbm.py recheck --out build/gbm-2024`. To verify the original FITS files, place the files listed by key in [calibration.json](../data/fermi_gbm/fermi/calibration.json) and [blocks.json](../data/fermi_gbm/fermi/validation/blocks.json), including the response matrix, under `cache/2024/` using their base names. Then run `python tests/audit/check_fermi_raw.py cache/2024`.

**QICK.** The downloader obtains the training subset and held-out traces from Zenodo. The last step independently recomputes projected features and counts.

```bash
python experiments/07_qick/fetch.py train cache/qick
python experiments/07_qick/fetch.py test cache/qick
python tests/audit/check_qick_raw.py cache/qick --holdout
```

## Optional GPU work

The GPU simulations and clock measurements used CuPy 14.3.0 with the CUDA 12.9 runtime. The address replay also depends on the original cuRAND ordering. A different generator, kernel build or device can change the result. The B200 study calls the CUDA driver and NVML directly.

- [Repeat the growth search on a CPU or GPU](../experiments/02_growth_law/#repeat-the-search)
- [Reconstruct addresses or collect new timing data](../experiments/03_gpu_timing/#optional-reconstruction-and-acquisition)
- [Collect a new B200 series](../experiments/06_gpu_power/#new-acquisitions)

[Input provenance and credits](datasets.md) · [Project home](../README.md)

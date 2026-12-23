<h1 align="center">Inverse Experimental Design<br>for Tests That Share One Readout</h1>
<p align="center">
  Lei You · University of Southern Denmark
</p>
<p align="center">
  <a href="#try-the-detector">Quick start</a> ·
  <a href="docs/theory.md">Theory</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="docs/reproduction.md">Reproduction</a> ·
  <a href="docs/datasets.md">Data</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

**What must an instrument remember about each reading if the test is chosen later?**

A detector reports low, middle or high. A single high reading is enough to detect a signal. In a pair, two middle readings also suffice. Each test can use one bit per reading, but the two tests disagree about what the middle reading means.

<a href="experiments/01_shared_readout/">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/shared-bit-mobile.svg">
    <img width="100%" src="docs/assets/shared-bit.svg" alt="The middle reading changes sides. The best common bit costs 26.74 percentage points of power.">
  </picture>
</a>

At a 4% false alarm limit, the two tests reach **50%** and **81%** power. Even the best common bit loses **26.74 percentage points** on each test. Keeping three labels preserves both decisions. [Work through the example in a notebook](examples/inverse_design.ipynb).

## Try the detector

Python 3.11 or later is sufficient for the example. The core package uses the standard library.

```bash
git clone https://github.com/youlei202/inverse-experimental-design.git
cd inverse-experimental-design
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
make demo
```

To design a readout for your own tests, start with the [plan](examples/detector.json) and [frequency table](examples/detector.csv). The command writes the mappings, decision rules and bounds to a new directory.

```bash
ied design examples/detector.json examples/detector.csv --out build/detector
```

[Read the output](examples/README.md) · [Check a frozen design on held-out data](docs/reproduction.md#validate-a-frozen-readout)

## Why longer runs can need more labels

An event with background probability $1/n$ is rare in a single reading. Across $n$ independent readings, the probability of seeing it at least once approaches 63%. A long search for a weaker signal can depend on a part of the tail that a shorter search can safely merge.

Let $M^\star$ be the fewest labels per reading that preserve the required power for every plan. When each plan can meet its target with a dedicated bit and a fixed margin, the worst case over instruments and lists of $K$ plans of length at most $N$ grows as

$$
\sup M^\star = \Theta\!\left(1+\min\{K,\log N\}\right).
$$

This result fixes the rank of the signal changes, a positive power tolerance and a lower bound on false alarm limits. The raw alphabet can grow across instruments. On a fixed instrument the cost cannot exceed the number of distinct raw values. [Assumptions and proof ideas](docs/theory.md)

### A physical test on two RTX 5090 processors

Each row below groups three searches for intermittent memory contention. Longer runs target rarer perturbations. Each colored interval represents one stored label. The boundaries show which delays the recorder must distinguish to implement these tests.

[![Three sets of GPU searches require two, three and four timing labels. At fixed perturbation strength two labels cover all five lengths.](docs/assets/clock-labels.svg)](experiments/03_gpu_timing/)

The third clock threshold adds a label at **no extra fixed-width bit cost**. Both three and four labels fit in two bits. At a fixed perturbation rate of 90%, a single bit works at every measured length. The experiment tests the mechanism on five plans. The asymptotic statement follows from the mathematical bounds.

## Experiments

Select a figure to open the corresponding study. Each study links to its full-resolution figure, inputs and verification command.

| [Fig. 1 · One bit, two decisions](experiments/01_shared_readout/) | [Fig. 2 · Growth across run lengths](experiments/02_growth_law/) |
| :--- | :--- |
| [![Dedicated thresholds and joint power loss](docs/assets/conflict.png)](experiments/01_shared_readout/) | [![Bounded label costs for three synthetic instruments](docs/assets/growth.png)](experiments/02_growth_law/) |
| Randomizing the middle reading trades power between the two tests. | A rarer tail can force an extra label even along a single signal direction. |
| **[Fig. 3 · Memory timing](experiments/03_gpu_timing/)** | **[Fig. 4 · Fermi GBM energy channels](experiments/04_fermi_gbm/)** |
| [![Timing thresholds and detection on two RTX 5090 processors](docs/assets/timing.png)](experiments/03_gpu_timing/) | [![Tests on January Fermi GBM backgrounds and two injected spectra](docs/assets/gbm.png)](experiments/04_fermi_gbm/) |
| The minimum grows from two to four labels across three sets of searches. | Four labels cover all 56 January design backgrounds. The same rank test passed on 54 of 56 scheduled February days. |

| Supplement | What the comparison isolates |
| --- | --- |
| [Fig. S1 · Signal rank](experiments/05_signal_rank/) | At the same rank, overlap changes the minimum from four labels to seven. |
| [Fig. S2 · B200 board power](experiments/06_gpu_power/) | Rare light and heavy loads in the background change the value of a shared flag. |
| [Section S7 · QICK qubit readout](experiments/07_qick/) | Opposite shifts in preparation frequencies require different ends of the same score. |

## Reproduce the paper

The repository includes the numerical results and measurements needed for offline checks. Once the dependencies are installed, these commands run on a CPU without downloading external data.

```bash
python -m pip install -e '.[paper]'
make test
make verify
make figures
```

Run `make verify STUDY=gpu_timing` for the timing experiment alone. Figures are written to `build/figures/` as vector PDFs and PNGs. New hardware measurements and the original GPU simulations have [separate instructions](docs/reproduction.md).

[![Reproduction workflow](https://github.com/youlei202/inverse-experimental-design/actions/workflows/ci.yml/badge.svg)](https://github.com/youlei202/inverse-experimental-design/actions/workflows/ci.yml)

## Citation and data credits

Lei You. *Inverse Experimental Design for Tests That Share One Readout*. Research software and measurements, version 0.1.0. [Machine-readable citation](CITATION.cff).

The archive studies use [NASA Fermi GBM observations](https://fermi.gsfc.nasa.gov/ssc/data/access/gbm/gbm_data_products.html) and [Botao Du’s QICK measurements](https://doi.org/10.5281/zenodo.14427490). See the [data credits and terms](docs/datasets.md) when reusing derived data.

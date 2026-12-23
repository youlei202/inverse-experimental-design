# Data sources and terms

The [input index](../data/) links the measurements to their analyses. The repository includes enough data for a CPU replay of the reported numerical comparisons. Fresh simulations, new measurements and re-extraction from the original providers are separate operations.

## Timing and board power

Lei You collected the GPU measurements for this study. [Timing records](../data/gpu_timing/) include per-run frequency tables, discrepancy counts, selected measured cycles, packed labels, address samples and the first two labels of each ordinary fixed-strength run. The complete raw clock stream was not retained. The [timing study](../experiments/03_gpu_timing/) defines the data layout and the two control conditions.

[Board power records](../data/gpu_power/) include a calibration and two validation series. Each validation file contains 700 windows. The packed streams contain the online labels. Power, timestamps and device metadata allow an independent check of the stored bytes.

## Fermi Gamma-ray Burst Monitor

The event and response data come from the [NASA Fermi Science Support Center](https://fermi.gsfc.nasa.gov/ssc/data/access/gbm/gbm_data_products.html) and the [HEASARC archive](https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/). We tabulated detector n0 pulse-height channels and normalized the response profiles for the two specified energies. The study injects signals into the empirical model of the background. The pass counts measure test performance under that model.

The repository includes histogram counts, the source keys and checksums needed to identify the original files. The [study guide](../experiments/04_fermi_gbm/) separates calibration, design and transfer dates. Use the original provider when citing or obtaining the FITS files.

## QICK qubit measurements

Botao Du released the [QICK and hls4ml qubit readout data](https://doi.org/10.5281/zenodo.14427490) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [derived files](../data/qick/) contain projection weights, bins, counts and decision tables. We used 120,000 training traces and 100,000 held-out traces. Preparation labels identify instructions given to the device. Raw traces remain with the provider.

## Lund regression example

Nicholai Mauritzson, Emil Rofors, Kevin Fissum and Hanno Perrey released the [tagged-neutron scintillator measurements](https://doi.org/10.5281/zenodo.6611420) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [count table](../data/lund_counts.csv) and [example CSV](../examples/lund.csv) are aggregated into eight bands for regression tests. This fixture is independent of the four main figures.

## Provenance of this distribution

Data S1 supplies the examples, growth calculations, B200 records, QICK and Fermi replays. The timing study combines the primary series from Data S2a with the fixed-strength control from Data S2b. The code here separates inputs, outputs and programs, with English documentation and report generation.

[Release checksums](../data/checksums.sha256) cover the distributed inputs and reference outputs. Historical manifests retain original names and digests, including references to earlier scripts and planning notes. The public checks use the retained data entries. The QICK and GBM snapshot summaries preserve the original timestamps and file digests. Private working notes and earlier narrative snapshots are omitted. The timestamps document local ordering only.

Original source terms continue to apply to third-party material. This distribution does not assign a new software license.

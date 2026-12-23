# Reference results

Each directory holds the numerical targets for one study. The offline checks write new calculations to temporary directories. The figure scripts write to `build/figures/` at the repository root.

| Study | First file to inspect | Quantity |
| --- | --- | --- |
| Shared readout | [verification.txt](shared_readout/verification.txt) | Bounded minimax losses in percentage points |
| Growth | [grid.csv](growth_law/grid.csv) | Lower and upper label counts by instrument, plan count and length cap |
| GPU timing | [costs.csv](gpu_timing/costs.csv) | Exact label counts on the measured finite grid |
| Fermi GBM | [scores.csv](fermi_gbm/robust/results/scores.csv) | January losses and false alarms by rule, energy and date |
| Signal rank | [verification.txt](signal_rank/verification.txt) | Region counts and examples with matching individual power curves |
| GPU power | [results.json](gpu_power/results.json) | Pooled and blockwise comparisons on both cards |
| QICK | [decision.csv](qick/bridge/decision.csv) | Frozen rules applied to the held-out eight-bin laws |

In probability columns, 0.05 represents five percentage points. Use `log2_N` for numerical axes in the growth grid. Reading `N` as a floating-point column loses precision at large caps.

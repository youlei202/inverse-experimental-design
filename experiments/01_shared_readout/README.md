# Fig. 1 · One bit, two decisions

The background probabilities for low, middle and high are 80%, 16% and 4%. Under signal they are 10%, 40% and 50%. The false alarm limit is 4% per run.

![Power for one and two readings and the cost of a common bit](../../docs/assets/conflict.png)

For one reading, only high earns a flag. For two readings the flag covers middle and high, and the test requires both flags. The two tests reach 50% and 81% power. Panel B varies the probability of flagging a middle reading. The losses meet at 26.74 percentage points.

## Reproduce

From the repository root, run

```bash
make demo
make verify STUDY=shared_readout
python figures/render.py --figure 1
```

[verify.py](verify.py) enumerates full-data words and bounds the best common bit using rational intervals. It checks both the 4% example and a 5% variant. The additional Lund calculation is a regression case. Compare the [reference output](../../results/shared_readout/verification.txt).

[Detector model](../../examples/detector.json) · [Notebook](../../examples/inverse_design.ipynb) · [Figure source](../../figures/fig1_shared_readout.py) · [Full size](../../docs/assets/conflict.png)

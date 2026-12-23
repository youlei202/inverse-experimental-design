# Fig. S1 · Overlap at fixed signal rank

Each of three lights is on with probability 5% in background. Signal $j$ raises the probability for light $j$ to 95% while preserving the conditional law of the others given that light. A dedicated bit reports the requested light.

![Mutually exclusive and independent lights have different costs at the same rank](../../docs/assets/cost.png)

Both instruments have rank three and identical individual power curves. At 5% false alarms and 94% required power, mutually exclusive lights require **four** labels. Independent lights require **seven**. In the independent case, the recorder can merge two rare patterns and randomize the third decision to recover 94.775% power.

## Reproduce

```bash
make verify STUDY=signal_rank
python figures/render.py --figure S1
ied design examples/lamps.json examples/lamps.csv --out build/lamps
```

[verify.py](verify.py) checks the finite constructions, including 21 full-support models attaining the region count. The CLI example uses the independent lights. Its lower and upper bounds agree at seven for a fixed readout.

[Reference output](../../results/signal_rank/verification.txt) · [Theory](../../docs/theory.md) · [Figure source](../../figures/figS1_signal_rank.py) · [Full size](../../docs/assets/cost.png)

# Design a finite readout

In [detector.csv](detector.csv), each row gives the count of one reading under one class. The counts in this example encode the model probabilities exactly. In [detector.json](detector.json), the states are in increasing order and both tests use the same signal law. Each plan specifies the number of readings `n`, false alarm limit `alpha` and maximum absolute loss `epsilon`. Here 0.05 means five percentage points.

Run from the repository root after installing the package.

```bash
ied design examples/detector.json examples/detector.csv --out build/detector
```

The current device has two labels. Read the `minimum` field in `report.json`. The bounds agree at three for `fixed` and at two for `switch`. The latter requires knowing the plan before recording the first reading.

| File | How to use it |
| --- | --- |
| `summary.md` | Read the recommendation and the uncertainty assumptions. |
| `decision.csv` and `scores.csv` | Compare budgets and inspect false alarm rates, powers and losses by plan. |
| `mapping.csv` | Read the encoding probabilities for every raw state. |
| `frontier.csv` | Identify budgets with matching lower and upper bounds. |
| `frozen.json` | Apply exactly the chosen rules to new counts with `ied validate`. |

A feasible rule gives an upper bound. An impossibility certificate gives a lower bound. If a budget remains unresolved, a failed candidate alone cannot establish that the device needs more labels.

## Change the instrument

Use columns `class,x,count` for aggregate inputs or `class,x` for individual readings. List every possible reading in `states`. Supply a class name or a mixture of classes as the background and each alternative. For example, `{"g":"1/2","e":"1/2"}` assigns equal weights. The calibration background needs positive mass on every state.

- `sampling: empirical` conditions on the input frequencies. Use `iid` only when the independence and fixed-bin assumptions in the [theory notes](../docs/theory.md) hold.
- Set `readout` to `deterministic`, `contiguous` or `randomized`. A contiguous readout can merge neighboring states in the specified order.
- Use [lamps.json](lamps.json) with [lamps.csv](lamps.csv) for the three-light example. [lund.json](lund.json) and [lund.csv](lund.csv) supply an additional [historical count fixture](../docs/datasets.md).

The exact engine enumerates count outcomes. It accepts up to 128 states and 256 readings with at most 25,000 count cells. The long-run experiments use dedicated tail bounds.

## Notebook

```bash
python -m pip install -e '.[paper,notebook]'
jupyter lab examples/inverse_design.ipynb
```

Vary the probability of flagging a middle reading in the notebook and compare the two losses to the optimum over all randomized bits.

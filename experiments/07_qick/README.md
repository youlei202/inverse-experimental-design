# Section S7 · Qubit preparation shifts

A trace comes from one of two preparation instructions, `g` or `e`. The background mixes the two empirical laws equally. One test looks for a shift to `g`, the other for a shift to `e`. Both tests start from the same eight-bin score.

A one-bit rule has to favor opposite values for the two shifts. The empirical total variation is 0.5263. At a 20% false alarm limit the weaker power is bounded by $0.20(1+0.5263)$. This forces at least 5.2578 percentage points of loss on some test, above the allowed three points.

| Preparation | Full power | Three-label power | Three-label false alarms |
| --- | ---: | ---: | ---: |
| `g` | 35.7838% | 34.318% | 19.046% |
| `e` | 36.0934% | 35.860% | 19.846% |

The shared rule groups bins 0–1, 2–5 and 6–7. The pooled held-out table has 50,000 traces per instruction. In two of ten consecutive blocks the `e` test exceeded the size limit, reaching 20.12% and 20.02%.

## Reproduce

```bash
make verify STUDY=qick
```

[check.py](check.py) recomputes the powers from the eight-bin counts. The verification command also recreates the design, compares it with the stored mapping and evaluates the frozen rules on held-out data. The [archive instructions](../../docs/reproduction.md#original-instrument-files) explain how to reconstruct the scores from the original traces.

[Source and credit](../../docs/datasets.md#qick-qubit-measurements) · [Calibration](../../data/qick/frozen/) · [Held-out scores](../../results/qick/bridge/scores.csv) · [Block sensitivity](../../results/qick/observed/block_sensitivity.json)

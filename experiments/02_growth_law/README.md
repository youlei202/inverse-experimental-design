# Fig. 2 · Searching longer for a weaker signal

Each synthetic instrument fixes a background law $P_0$ and one signal shape $Q$. Every alternative has the form $(1-t)P_0+tQ$. As run length increases, the signal fraction falls and the useful tail gets rarer. Each plan has a dedicated bit with at most four percentage points of loss. The shared readout may lose five points at a 5% false alarm limit.

![A third label restores power on a long run, with finite bounds across three instruments](../../docs/assets/growth.png)

On the regular instrument a bit designed for 64 readings gives 87.90% power at 32,768 readings. A feasible full-data test gives 98.73%. Splitting the original flag to identify rarer events gives 96.32%. The exclusion calculation covers every randomized common bit for this pair of plans.

## Reproduce

```bash
make verify STUDY=growth_law
python figures/render.py --figure 2
```

[audit.py](audit.py) checks the finite bounds, CPU and GPU proposals, control cases and simulation counts from the [stored results](../../results/growth_law/). The local `results` link preserves the paths used by the original checksum manifests. Use a Git checkout with symbolic links enabled.

The [grid](../../results/growth_law/grid.csv) contains 13,896 entries for the hardest list of at most $K$ plans and 1,152 entries for specific lists. At $K=24$ and $N=2^{198}$ the hardest list requires 18 labels with regular spacing, 16 with irregular spacing and between 16 and 21 with fine spacing. A shaded interval represents the remaining gap between proofs.

## Repeat the search

In a POSIX shell, run from the repository root. Direct new results to a fresh directory so the archived proposals stay intact.

```bash
study=experiments/02_growth_law
out=$(mktemp -d)
python "$study/search.py" --cpu --out "$out"
python "$study/verify.py" --out "$out" --write
python "$study/refine.py" --out "$out" --write
python "$study/fine.py" --out "$out" --write
cmp results/growth_law/grid.csv "$out/grid.csv"
```

For the GPU search replace `--cpu` with `--devices 0`. With [CuPy and CUDA](../../docs/reproduction.md#optional-gpu-work) installed, continue in the same shell to generate new simulations.

```bash
python "$study/replay.py" --devices 0 --out "$out"
python "$study/followup.py" --device 0 --out "$out"
python "$study/transition.py" --devices 0 --out "$out"
```

[Protocol](protocol.md) · [Signal laws](model.py) · [Figure source](../../figures/fig2_growth_law.py) · [Full size](../../docs/assets/growth.png)

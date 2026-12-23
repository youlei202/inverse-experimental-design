"""Render one or all paper figures from the benchmark tables and recorded data."""

import argparse
from pathlib import Path
from importlib import import_module

FIGURES = {
    "1": "fig1_shared_readout",
    "2": "fig2_growth_law",
    "3": "fig3_gpu_timing",
    "4": "fig4_fermi_gbm",
    "S1": "figS1_signal_rank",
    "S2": "figS2_gpu_power",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=FIGURES, help="Defaults to all six figures")
    parser.add_argument("--out", type=Path, default=Path("build/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in [args.figure] if args.figure else FIGURES:
        import_module(FIGURES[name]).render(args.out)
        print(f"Rendered Fig. {name} in {args.out}")


if __name__ == "__main__":
    main()

# Fig. S2 · Light and heavy memory traffic

One observation is the median of three board power readings during a window of controlled memory traffic. The recorder sees one of eight bins. Cuts at 275 and 405 W define light, routine and heavy windows.

![Power observations and detection limits on two B200 cards](../../docs/assets/gpu.png)

A common bit can flag either extreme. In the mixed controls each extreme accounts for 4% of windows. A 5% false alarm allowance therefore permits rejection on at most five eighths of the combined flags. The best common bit gives **62.5% power** for the weaker test. Reporting the two extremes separately raises power to 100% at 4% false alarms. When controls contain only routine loads, one bit suffices.

## Reproduce without a GPU

```bash
make verify STUDY=gpu_power
python figures/render.py --figure S2
```

[analyze.py](analyze.py) refits the two cuts on the calibration windows and decodes each stored label in the two validation series. [check_power.py](check_power.py) checks the minimax calculation independently over 40 blocks and two pooled tables.

The [input files](../../data/gpu_power/) contain 210 calibration windows and 700 further windows on each B200. Within a window, the three `polls` entries pair host time in nanoseconds with power in milliwatts. Each binary stream packs labels from the most significant bit first with zero padding at the end. Thermal history may link nearby windows. The results condition on the empirical distributions.

## New acquisitions

[record.py](record.py) uses the CUDA driver and NVML on an idle NVIDIA B200. It requires the device index, a new destination and the digest from [seal.py](seal.py). The following sequence runs in an isolated copy with device indices 0 and 1. Review the [protocol](protocol.json) and assign the physical devices before collecting new data.

```bash
work=$(mktemp -d)
cp experiments/06_gpu_power/*.py experiments/06_gpu_power/protocol.json experiments/06_gpu_power/prediction.md "$work"
cd "$work"
initial=$(python seal.py initial)
python record.py calibration 0 calibration "$initial"
python analyze.py design
frozen=$(python seal.py frozen)
python record.py same 0 same "$frozen"
python record.py transfer 1 transfer "$frozen"
python analyze.py validate
python analyze.py check
```

[Reference results](../../results/gpu_power/results.json) · [Figure source](../../figures/figS2_gpu_power.py) · [Full size](../../docs/assets/gpu.png)

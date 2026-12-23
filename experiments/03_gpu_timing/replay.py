"""Reconstruct the ideal trial counts from the cuRAND streams on a spare GPU."""

import sys, os, time, json
from pathlib import Path
import numpy as np
from settings import CARDS, PLANS, R
from acquire import make_inputs, select

HERE = Path(__file__).resolve().parent


def run(path, which, count, plan, seed):
    import cupy as cp
    from cupy.cuda import curand as cr

    n, rate, pairs, m = plan
    k = cp.RawKernel((HERE / "replay.cu").read_text(), "reconstruct")
    alt, coin = make_inputs(n, pairs, seed)
    rates = cp.asarray(alt.astype("uint32") * np.uint32(rate))
    N = 2 * pairs * n
    blocks = min(2048, (n + 7) // 8)
    gen = cr.createGenerator(cr.CURAND_RNG_PSEUDO_PHILOX4_32_10)
    cr.setPseudoRandomGeneratorSeed(gen, 10**17 + seed * 10**9 + n)
    rng = cp.empty(10 * N, cp.uint32)
    panel = cp.empty((count, 2 * pairs, 38), cp.uint32)
    raw = cp.empty(min(N, 65536), cp.uint16)
    start = time.monotonic()
    for it in range(count):
        cr.generate(gen, rng.data.ptr, rng.size)
        panel[it].fill(0)
        k((2 * pairs * blocks,), (256,), (rng, rates[it], panel[it], raw, n, blocks, N))
        if it in (0, R - 1):
            np.save(path / f"{which}_{n}_{it}.npy", raw.get())
        if n > 10000 and (it + 1) % 1024 == 0:
            cp.cuda.Stream.null.synchronize()
            from acquire import gpu

            temp = int(gpu(int(sys.argv[1]))["temperature.gpu"])
            print(which, n, it + 1, temp, round(time.monotonic() - start, 2), flush=True)
            if temp >= 78:
                raise RuntimeError("thermal stop")
    cr.destroyGenerator(gen)
    panel = panel.get()
    assert (panel[:, :, :33].sum(axis=-1) == n).all()
    np.save(path / f"{which}_{n}.npy", panel)
    print("Finished", which, n, round(time.monotonic() - start, 2), flush=True)


def compare(path, plans, root):
    ans = []
    for name in CARDS:
        for n, r, k, m in plans:
            leaf = HERE.parents[1] / "data/gpu_timing" / root / name / str(n)
            v = np.load(leaf / "runs.npz")
            c = v["counts"][:, 0]
            ideal = np.load(path / f"{name}_{n}.npy")
            assert len(ideal) == R
            assert np.array_equal(c[:, :, :33], ideal[:, :, :33])
            assert np.array_equal(c[:, :, 38:40], ideal[:, :, 33:35])
            for i in [0, R - 1]:
                sample = np.load(leaf / f"record_{i}_0.npz")["ticks"]
                assert np.array_equal(np.load(path / f"{name}_{n}_{i}.npy"), sample)
            if root == "fixed":
                assert np.array_equal(np.load(leaf / "prefix.npz")["labels"], ideal[:, :, 36:])
            flagged = ideal[:, :, 35]
            assert not flagged[v["alt"] == 0].any()
            ans.append(
                dict(
                    card=name,
                    length=n,
                    runs=2 * k * R,
                    perturbed=int(flagged.sum()),
                    readings=int(2 * k * R * n),
                )
            )
    return ans


if __name__ == "__main__":
    from fixed import SEEDS, SPECS

    folder = Path(sys.argv[2])
    if len(sys.argv) > 3:
        assert sys.argv[3] == "fixed"
        root = "fixed"
        plans = SPECS
        seeds = SEEDS
    else:
        root = "observations"
        plans = PLANS
        seeds = {card: info[1] for card, info in CARDS.items()}
    if sys.argv[1] == "check":
        print(json.dumps(compare(folder, plans, root), indent=2))
    else:
        folder.mkdir(exist_ok=False, parents=True)
        select(int(sys.argv[1]))
        for plan in plans:
            for name in CARDS:
                run(folder, name, R, plan, seeds[name])

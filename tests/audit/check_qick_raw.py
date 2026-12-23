"""Verify QICK calibration and, when requested, held-out acquisition bytes."""

import hashlib
import sys
from pathlib import Path
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.check_qick import F, get_counts, load, close, beta, masses, lookup, fixed_rejection


def verify_controls(scores, full, classes, model, phase):
    """Recount passing ordered pairs by a two-pointer scan of integer scores."""
    report = load("frozen/forecasts.json" if phase == "train" else "observed/exact.json")
    tests = load("frozen/tests.json")

    def rejection(v, n, a):
        x = sorted(map(int, v))
        if n == 1:
            return F(sum(t >= a for t in x), len(x))
        j, m = len(x), 0
        for t in x:
            while j and x[j - 1] + t >= a:
                j -= 1
            m += len(x) - j
        return F(m, len(x) ** 2)

    bits = (scores >= float(model["midpoint"])).astype(int)
    for label, i, n in (("G", 0, 1), ("E", 1, 1), ("E2", 1, 2)):
        for tag, v in (("prefix_score", scores), ("all_columns", full), ("prefix_mid", bits)):
            ref = report[label]["rules"][tag]
            config = tests[label][tag]
            observed = []
            for pool in (v, v[classes == i]):
                if tag == "prefix_mid":
                    h = lookup(config, 2, n)
                    observed.append(fixed_rejection(masses(np.bincount(pool).tolist()), n, h.get))
                else:
                    observed.append(rejection((2 * i - 1) * pool, n, int(config["threshold"])))
            for expected, got in zip((ref["false_alarm"], ref["power"]), observed):
                close(expected, got)
            close(ref["finite_gap"], report[label]["oracle"] - observed[1])


def verify_groups(bins, classes):
    reports = load("observed/block_sensitivity.json")
    tests = load("frozen/tests.json")
    assert len(reports) == 10
    for i, rec in enumerate(reports):
        g, e = [
            masses(np.bincount(bins[classes == j][i * 5000 : (i + 1) * 5000], minlength=8).tolist())
            for j in (0, 1)
        ]
        p = tuple((a + b) / 2 for a, b in zip(g, e))
        for label, q, n in (("G", g, 1), ("E", e, 1), ("E2", e, 2)):
            h = lookup(tests[label]["shared3"], 8, n)
            power = fixed_rejection(q, n, h.get)
            close(rec[label]["false_alarm"], fixed_rejection(p, n, h.get))
            close(rec[label]["power"], power)
            close(rec[label]["gap"], beta(p, q, n, F(1, 5)) - power)


def md5_files(paths):
    value = hashlib.md5()
    for path in paths:
        with path.open("rb") as f:
            while buf := f.read(1024 * 1024):
                value.update(buf)
    return value.hexdigest()


def verify(cache, holdout):
    # Zenodo record 14427490. The training feature record is accessed only in
    # its preselected byte ranges, whose SHA256 values are frozen separately.
    hashes = load("train-hashes.json")
    for key, value in hashes.items():
        with (cache / key).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == value
    assert md5_files([cache / "trainY.npy"]) == "6e88a8afc3c75d45942f12a1350250eb"
    model = load("frozen/model.json")
    k = model["columns"]
    calculated = np.zeros(1540, dtype=np.int64)
    stored = np.array(model["weights"], dtype=np.int64)
    test_record = set()

    def consume(split):
        labels = np.load(cache / (split + "Y.npy"), allow_pickle=False)
        paths = [cache / f"{split}-{i:02d}.bin" for i in range(12 if split == "train" else 10)]
        if split == "test":
            assert md5_files(paths) == "1616ed987b5bbb279cbe25d23f0e4b09"
            assert md5_files([cache / "testY.npy"]) == "74f5f7ddd92fa414ef518ee7dba4f1b6"
        scores, full, classes = [], [], []
        for i, path in enumerate(paths):
            x = np.memmap(
                path,
                "<f8",
                "r",
                offset=128 if split == "test" and i == 0 else 0,
                shape=(10000, 1540),
            )
            y = labels[i * 10000 : (i + 1) * 10000].astype(int)
            for row in x:
                token = hashlib.sha256(row).digest()
                assert token not in test_record
                test_record.add(token)
            if split == "train" and i < 2:
                calculated[:] += (2 * y - 1) @ x.astype(np.int64)
            else:
                scores.extend(x[:, :k].astype(np.int64) @ stored[:k])
                full.extend(x.astype(np.int64) @ stored)
                classes.extend(y)
        assert len(classes) == 100000 and sum(classes) == 50000
        cuts = np.array(model["cuts"], dtype=float)
        if split == "train":
            np.testing.assert_array_equal(calculated, stored)
            reference = np.quantile(scores, [0.1, 0.192, 0.33, 0.5, 0.67, 0.808, 0.9])
            np.testing.assert_array_equal(cuts, reference)
        bins = np.digitize(scores, cuts, right=True)
        cells = np.zeros((2, 8), dtype=np.int64)
        np.add.at(cells, (classes, bins), 1)
        csvfile = "frozen/calibration.csv" if split == "train" else "observed/test.csv"
        np.testing.assert_array_equal(cells, get_counts(csvfile))
        verify_controls(np.array(scores), np.array(full), np.array(classes), model, split)
        if split == "test":
            verify_groups(bins, np.array(classes))
        return cells.tolist()

    print({"cal": consume("train")})
    assert len(test_record) == 120000
    assert hashlib.sha256(b"".join(sorted(test_record))).hexdigest() == model["training_sha256_set"]
    if holdout:
        print({"heldout": consume("test")})
        assert len(test_record) == 220000
    print({"distinct_raw_records": len(test_record)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    verify(args.cache, args.holdout)

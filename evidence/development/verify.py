"""Replay the two model-development comparisons from library-level errors."""
from pathlib import Path
import csv
import numpy as np


def load_table():
    path = Path(__file__).with_name("library_mae.csv")
    with path.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 64:
        raise ValueError("Expected 16 libraries in each of four cohort and schedule combinations.")
    for r in data:
        if int(r["targets"]) != 192:
            raise ValueError("Each library should contain 96 targets for each of the two starts.")
        cuts = [int(r["cut" + str(i)]) for i in range(1, 4) if r["cut" + str(i)]]
        if r["schedule"] == "standard":
            if cuts != [64]:
                raise ValueError("Incorrect single-switch index.")
        elif len(cuts) != 3 or not (30 <= cuts[0] <= 43 and 52 <= cuts[1] <= 68 and 80 <= cuts[2] <= 98):
            raise ValueError("Incorrect three-switch design.")
        cols = ["short_ms", "v1_ms", "short_augmented_ms", "v11_ms"]
        n = 2 if r["cohort"] == "A" else 4
        if any(r[c] for c in cols[n:]) or not all(0 < float(r[c]) < np.inf for c in cols[:n]):
            raise ValueError("Unexpected method columns.")
    return data


def check(table, cohort, schedule, baseline, candidate, expected):
    rows = [r for r in table if r["schedule"] == schedule and r["cohort"] == cohort]
    rows.sort(key=lambda r: int(r["library"]))
    if [int(r["library"]) for r in rows] != list(range(1, 17)):
        raise ValueError("Missing or repeated library.")
    x, y = np.asarray([[float(r[baseline]), float(r[candidate])] for r in rows]).T
    seed = 121401 if cohort == "A" else 121402
    draws = np.random.default_rng(seed).integers(16, size=(20000, 16))
    delta = x - y
    lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    wins = int((delta > 1e-8).sum())
    result = [x.mean(), y.mean(), delta.mean(), lo, hi, wins]
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-8)
    print(f"{cohort} {schedule:9s}   {baseline} {x.mean():.6f} vs "
          f"{candidate} {y.mean():.6f}   gain {delta.mean():+.6f} ms "
          f"[{lo:+.6f}, {hi:+.6f}]   {wins}/16")


if __name__ == "__main__":
    data = load_table()
    check(data, "A", "irregular", "short_ms", "v1_ms",
          [1.495216231, 1.527359627, -0.032143396, -0.057914098, -0.005003197, 3])
    check(data, "A", "standard", "short_ms", "v1_ms",
          [1.472943017, 1.393103959, 0.079839058, 0.055425004, 0.104857787, 15])
    check(data, "B", "irregular", "v1_ms", "v11_ms",
          [1.651457825, 1.550803522, 0.100654303, 0.075157395, 0.125864670, 16])
    check(data, "B", "standard", "v1_ms", "v11_ms",
          [1.462517127, 1.487995183, -0.025478057, -0.052306362, 0.001406851, 4])
    check(data, "B", "irregular", "short_augmented_ms", "v11_ms",
          [1.590013625, 1.550803522, 0.039210104, 0.014947162, 0.064081980, 13])
    check(data, "B", "standard", "short_augmented_ms", "v11_ms",
          [1.557057063, 1.487995183, 0.069061880, 0.041261582, 0.099151771, 14])
    print("PASS | Reproduced library comparisons for both development cohorts.")

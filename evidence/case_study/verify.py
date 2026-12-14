"""Replay five consecutive forecasts from the archived irregular-switch test."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
COLUMNS = ("round", "probe_ms", "forecast_ms", "user_ms", "absolute_error_ms",
           "gate_fraction", "attention_previous_fraction", "shared_after_scoring")


def replay(root):
    bench = root / "benchmark"
    freeze = json.loads((bench / "selection.json").read_bytes())
    manifest = json.loads((bench / "fresh/projection.json").read_bytes())["data"]["irregular"]
    seeds = freeze["seed_models"]
    assert seeds == [7, 29, 73] and manifest["columns"] == ["P", "A", "X"]
    files = ["model.py"] + [f"models/AC_{s}.pt" for s in seeds]
    for name in files:
        assert hashlib.sha256((bench / name).read_bytes()).hexdigest() == freeze["hashes"][name]
    test = bench / "fresh/irregular.npz"
    assert hashlib.sha256(test.read_bytes()).hexdigest() == manifest["sha256"]
    sys.path.insert(0, str(bench))
    from model import make

    with np.load(test, allow_pickle=False) as data:
        series, libraries, arms, cuts = [data[k] for k in ("series", "seed", "arm", "cuts")]
    assert series.shape == (32, 112, 3)
    # Only completed pairs and the current probe can enter a forecast.
    x = np.array([np.r_[run[t-16:t, 0], run[t-16:t, 1], run[t, 1]]
                  for run in series for t in range(16, 112)])
    x = torch.tensor(x, dtype=torch.float32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outputs = []
    with torch.inference_mode():
        for seed in seeds:
            net = make("AC")
            weights = torch.load(bench / f"models/AC_{seed}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(weights)
            outputs.append([z.numpy() for z in net.eval()(x)])
    pred, gate, attention = [np.mean(z, axis=0) for z in zip(*outputs)]
    with gzip.open(bench / "results/irregular_pred.csv.gz", "rt", encoding="utf8") as f:
        saved = [float(r["AC"]) for r in csv.DictReader(f)]
    np.testing.assert_allclose(pred, saved, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(attention.sum(1), 1.0, atol=1e-6)
    assert pred.size == 3072 and attention.shape == (3072, 16)

    # Locate the illustrated trajectory only after reproducing all forecasts.
    i, = np.flatnonzero((libraries == 9882201) & (arms == "disconnect"))
    changes = [int(n) for n in cuts[i].split(",")]
    assert changes == [39, 61, 83]
    for t in range(37, 42):
        j = 96 * i + t - 16
        user, probe = series[i, t, :2]
        shared = int(sum(k <= t for k in changes) % 2 == 0)
        yield (t, probe, pred[j], user, abs(pred[j] - user), gate[j], attention[j, -1], shared)


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE.parents[1], help="ActiveContext repository root")
    ap.add_argument("--export", type=Path, help="Optional additional CSV. Must be a new file.")
    args = ap.parse_args()
    rows = list(replay(args.root.resolve()))
    if args.export:
        with args.export.open("x", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
    with (HERE / "trace.csv").open(newline="", encoding="utf8") as f:
        reader = csv.reader(f)
        assert tuple(next(reader)) == COLUMNS
        saved = np.asarray(list(reader), dtype=float)
    np.testing.assert_allclose(rows, saved, atol=1e-5, rtol=0)
    print("PASS | Checked all 3,072 forecasts and the five illustrated rounds.")
    print("Round 39 gate {:.2%}. Round 40 gate {:.2%}, attention to state 39 {:.2%}."
          .format(rows[2][5], rows[3][5], rows[3][6]))


if __name__ == "__main__":
    main()

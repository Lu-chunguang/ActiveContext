"""Replay or fit the latency benchmark in a new directory. No archive is modified."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "benchmark"


def fit(directory, train_everything):
    """Reuse the exact model definitions, optimizer and early stopping code."""
    sys.path.insert(0, str(directory))
    import train
    import model
    import variants
    import bench
    from views import augmented
    from data import train_dev

    train.start = time.time()
    weights = directory / "models"
    (x, y), (v, u), _ = augmented()
    augmented_data = [train.torch.as_tensor(a, dtype=train.torch.float32)
                      for a in (x, y, v, u)]

    def family(names, factory, loss, batch):
        train.make, train.objective = factory, loss
        for name in names:
            for seed in model.SEEDS:
                train.fit(name, seed, *batch, weights)

    if train_everything:
        (tx, ty), (vx, vy) = train_dev()
        original_data = [train.torch.as_tensor(a, dtype=train.torch.float32)
                         for a in (tx, ty, vx, vy)]
        family(["AC", "PassiveGRU"], model.make, model.objective, original_data)
        # Original is the same architecture before the switching augmentation.
        for path in weights.glob("AC_*"):
            path.rename(weights / path.name.replace("AC_", "Original_"))

    core = ["AC", "JointGRU", "LastState", "Shallow"] if train_everything else ["AC"]
    family(core, model.make, model.objective, augmented_data)
    if train_everything:
        family(["ResidualMAE", "Global", "DynamicMAE"], variants.Variant,
               variants.loss, augmented_data)
        family(bench.NEURAL, bench.Encoder, model.objective, augmented_data)
        for name in bench.TREES:
            bench.trees(name, x, y, v, u)


def run(directory, script):
    subprocess.run([sys.executable, "-B", script], cwd=directory, check=True)


def compare(directory, replay):
    import numpy as np
    import pandas as pd

    for schedule in ["irregular", "standard"]:
        name = schedule + "_pred.csv.gz"
        old = pd.read_csv(ARCHIVE / "results" / name)
        new = pd.read_csv(directory / "results" / name)
        if list(new.columns) != list(old.columns) or new.shape != (3072, 21):
            raise ValueError("Unexpected prediction table")
        print(schedule, "max absolute difference from archive (ms)",
              "AC", (new.AC - old.AC).abs().max(), "any", (new - old).abs().to_numpy().max())
        if replay:
            np.testing.assert_allclose(new, old, rtol=2e-6, atol=2e-6)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "train-ac", "train-all"])
    parser.add_argument("--out", type=Path, help="A new directory, outside benchmark/")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a Python interpreter without -O. The archive relies on assertions.")
    out = (args.out or ROOT / "runs" / args.mode).resolve()
    if out.exists() or out.is_relative_to(ARCHIVE):
        parser.error("Choose a new path outside benchmark/ with --out.")
    locked = json.loads((ARCHIVE / "selection.json").read_bytes())
    for name, expected in locked["hashes"].items():
        if hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Archived file differs from the selection record: " + name)

    # No saved results are copied. A refit generates its own model-selection file.
    skip = ["results", "__pycache__"]
    if args.mode != "replay":
        skip.append("selection.json")
    if args.mode == "train-all":
        skip.append("models")
    if args.mode == "train-ac":
        skip.extend(["AC_*.pt", "AC_*.json"])
    shutil.copytree(ARCHIVE, out, ignore=shutil.ignore_patterns(*skip))
    print("Working in", out, flush=True)
    if args.mode != "replay":
        (out / "models").mkdir(exist_ok=True)
        fit(out, args.mode == "train-all")
        run(out, "freeze.py")
    run(out, "fresh/extract.py")
    run(out, "score.py")
    if args.mode == "replay":
        run(out, "verify.py")
    compare(out, args.mode == "replay")
    print("Completed", args.mode, "in", out)


if __name__ == "__main__":
    main()

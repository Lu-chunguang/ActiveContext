"""Post hoc assessment of probe information with matched GRU capacity and training rows."""
from pathlib import Path
import argparse
import json
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "verify"], default="verify", nargs="?")
    parser.add_argument("--benchmark", type=Path, default=HERE.parent / "benchmark")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    return parser.parse_args()


def passive(x):
    """Pure function of the first 16 (prior user) columns. No labels used."""
    if x.shape[1] != 33:
        raise ValueError("Expected previous 16 user times, 16 probe times and one current probe.")
    p = x[:, :16]
    return np.concatenate([p, p, p[:, -1:]], axis=1)


def fit(out):
    # Use the benchmark's augmented rows and fit routine unchanged, including early stopping.
    (x, y), (v, u), _ = bench.augmented()
    assert (len(x), len(v)) == (33024, 1536)
    batch = [torch.as_tensor(z, dtype=torch.float32) for z in [passive(x), y, passive(v), u]]
    bench.train.make = bench.Encoder
    bench.train.start = time.time()
    out.mkdir(parents=True, exist_ok=False)
    for seed in bench.SEEDS:
        bench.train.fit("GRU", seed, *batch, out)


def forecast(x, weights):
    """Return three per-seed forecasts. This step does not use experimental metadata."""
    hashes = selection["hashes"]
    forecasts = []
    data = torch.as_tensor(x, dtype=torch.float32)
    with torch.inference_mode():
        for seed in bench.SEEDS:
            path = weights / f"GRU_{seed}.pt"
            if weights == root / "models":
                assert sha(path) == hashes["models/" + path.name]
            net = bench.Encoder("GRU")
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            assert sum(p.numel() for p in net.parameters()) == 6696
            forecasts.append(net.eval()(data)[0].numpy())
    return np.stack(forecasts)


def run(out):
    import pandas as pd
    import score
    weights = out / "weights"
    _, (v, u), _ = bench.augmented()
    dev = forecast(passive(v), weights)
    for seed, pred in zip(bench.SEEDS, dev):
        meta = json.loads((weights / f"GRU_{seed}.json").read_text(encoding="utf-8"))
        assert meta["seed"] == seed and (meta["train"], meta["dev"]) == (33024, 1536)
        assert abs(np.abs(pred - u).mean() - meta["dev_mae"]) < 1e-4
    print("Passive ensemble validation MAE", round(np.abs(dev.mean(0) - u).mean(), 6))
    projections = json.loads((root / "fresh/projection.json").read_bytes())["data"]
    rows, libraries, records = [], [], []
    for name in ["irregular", "standard"]:
        path = root / "fresh" / f"{name}.npz"
        assert sha(path) == projections[name]["sha256"]
        with np.load(path) as data:
            d = dict(data)
        x, y, _ = windows(d)
        assert x.shape == (3072, 33)
        # Cross-check that only completed user observations are available in the control.
        past = np.stack([s[t - 16:t, 0] for s in d["series"] for t in range(16, 112)])
        np.testing.assert_array_equal(passive(x), np.c_[past, past, past[:, -1]])
        a = forecast(x, root / "models")
        p = forecast(passive(x), weights)
        with np.load(root / "results" / f"{name}_seed_predictions.npz") as saved:
            for seed, pred in zip(bench.SEEDS, a):
                np.testing.assert_allclose(saved[f"GRU_{seed}"], pred, atol=1e-5, rtol=1e-6)
        for values in (a, p):
            assert np.isfinite(values).all()
        # Metadata and outcomes are introduced only after prediction.
        f = score.meta(d)
        f["schedule"] = name
        f["target"] = y
        for kind, values in [("passive", p), ("with_probe", a)]:
            for seed, pred in zip(bench.SEEDS, values):
                f[f"{kind}_{seed}"] = pred.astype(np.float64)
            f[kind] = values.mean(0).astype(np.float64)
        records.append(f)
        for segment, mask in [
            ("all", f.t >= 16),
            ("shared", f.shared == 1),
            ("independent", f.shared == 0),
            ("lost_first4", (f.direction == "disconnect") & f.pos.between(1, 4)),
            ("rejoined_first4", (f.direction == "reconnect") & f.pos.between(1, 4)),
        ]:
            errors = f.loc[mask, ["passive", "with_probe"]].sub(f.loc[mask, "target"], axis=0).abs()
            b = errors.groupby(f.loc[mask, "library"]).mean()
            assert len(b) == 16
            b["delta"] = b.passive - b.with_probe
            libraries.append(b.reset_index().assign(schedule=name, segment=segment))
            ix = np.random.default_rng(121403).integers(16, size=(20000, 16))
            ci = np.quantile(b.delta.to_numpy()[ix].mean(1), [0.025, 0.975])
            rows.append(dict(schedule=name, segment=segment, n=int(mask.sum()),
                             passive=b.passive.mean(), with_probe=b.with_probe.mean(),
                             delta=b.delta.mean(), ci_lo=ci[0], ci_hi=ci[1],
                             wins_probe=int((b.delta > 1e-8).sum())))
    frames = {"comparison.csv": pd.DataFrame(rows),
              "libraries.csv": pd.concat(libraries, ignore_index=True),
              "predictions.csv.gz": pd.concat(records, ignore_index=True)}
    print(frames["comparison.csv"].round(6).to_string(index=False))
    for file, df in frames.items():
        if args.mode == "verify":
            pd.testing.assert_frame_equal(pd.read_csv(out / file), df,
                check_dtype=False, check_exact=False, atol=1e-5, rtol=1e-6)
        else:
            if (out / file).exists():
                raise FileExistsError(f"Refusing to replace {file}")
            df.to_csv(out / file, index=False,
                      compression={"method": "gzip", "mtime": 0} if file.endswith(".gz") else None)
    print("Verified." if args.mode == "verify" else "Saved matched control results.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so all checks execute.")
    args = arguments()
    root = args.benchmark.resolve(strict=True)
    sys.path.insert(0, str(root))
    import bench
    from bench import np, torch
    from data import sha, windows

    assert Path(bench.__file__).resolve() == root / "bench.py"
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    for name in ("bench.py", "train.py", "model.py", "views.py", "data.py",
                 "data/train.npz", "data/switch.npz"):
        assert sha(root / name) == selection["hashes"][name], name
    if args.mode == "train":
        fit(args.output / "weights")
    run(args.output)

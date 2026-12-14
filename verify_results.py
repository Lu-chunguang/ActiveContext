"""Read-only latency audit. Requires only NumPy. Never unpickles a checkpoint."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "benchmark"
RESULTS = BASE / "results"
FRESH = BASE / "fresh"
GENERAL = "MLP GRU LSTM TCN Transformer PatchEncoder XGB HistGB JointGRU".split()
SCHEDULES = ["irregular", "standard"]
SEGMENTS = ["all", "shared", "independent", "lost_first4", "rejoined_first4"]
SEEDS = [7, 29, 73]
LIBRARIES = np.arange(9882201, 9882217)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"SHA-256 mismatch: {path}")


def rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table(path, keys, expected):
    items = rows(path)
    result = {tuple(r[k] for k in keys): r for r in items}
    require(len(result) == len(items) == expected, f"Invalid row count or keys: {path}")
    return result


def audit_ledgers(name, directory, path, expected):
    """Rebuild every P/A/X duration and verify the two probes finish first."""
    with np.load(path, allow_pickle=False) as packed:
        series = {key: packed[key] for key in packed.files}
    require(series["series"].shape == (expected, 112, 3), name)
    ledger_paths = sorted(directory.glob("*/*/ledger.csv.gz"))
    require(len(ledger_paths) == expected, name)
    for index, ledger in enumerate(ledger_paths):
        arm = ledger.parent
        require(arm.name == series["arm"][index] and
                int(arm.parent.name) == series["seed"][index], f"Series order: {ledger}")
        seal = json.loads((arm / "seal.json").read_bytes())
        check_hash(ledger, seal["ledger"])
        if name in SCHEDULES:
            check_hash(arm / "truth.csv", seal["truth"])
            cuts = json.loads((arm.parent / "cut.json").read_bytes())["cuts"]
            require(",".join(map(str, cuts)) == series["cuts"][index], "Cut mismatch")
        events = {}
        for entry in rows(ledger):
            if int(entry["step"]) != 0:
                continue
            key = (int(entry["t"]), entry["role"])
            require(key not in events, f"Duplicate request: {ledger}")
            events[key] = int(entry["tx"]), int(entry["rx"])
        require(len(events) == 336, f"Incomplete series: {ledger}")
        measured = []
        last = -1
        for t in range(112):
            p, a, x = [events[t, k] for k in "PAX"]
            require(last < min(a[0], x[0]) and max(a[1], x[1]) < p[0],
                    f"Ordering failure: {ledger}, round {t}")
            require(all(end > start for start, end in (p, a, x)), "Invalid duration")
            last = p[1]
            measured.append([(end - start) / 1e6 for start, end in (p, a, x)])
        np.testing.assert_array_equal(measured, series["series"][index])
    print(f"{name:10} {expected:3} ledgers match durations and timing order")
    return series


def checked_inputs(source, windows):
    features, target, negative = windows(source)
    expected = []
    for series in source["series"]:
        for t in range(16, 112):
            past = series[t - 16:t]
            expected.append([*past[:, 0], *past[:, 1], series[t, 1]])
    np.testing.assert_array_equal(expected, features)
    np.testing.assert_array_equal(target, source["series"][:, 16:, 0].ravel())
    np.testing.assert_array_equal(negative, source["series"][:, 16:, 2].ravel())
    # Changing a target and all future rows must leave its observable inputs unchanged.
    altered = source["series"][:1].copy()
    altered[0, 64:, 0] = 9000
    altered[0, 65:, 1] = 10000
    altered[0, :, 2] = 11000
    mutated = windows({"series": altered})[0]
    np.testing.assert_array_equal(mutated[:49], features[:49])
    return features, target


def labels(source, observed):
    """Use the scheduled switch information only to audit the evaluation groups."""
    for i, (seed, arm, cut_string) in enumerate(zip(
            source["seed"], source["arm"], source["cuts"])):
        cuts = list(map(int, cut_string.split(",")))
        for t in range(16, 112):
            changes = sum(t >= c for c in cuts)
            shared = (arm == "disconnect") ^ bool(changes % 2)
            pos = t - cuts[max(0, changes - 1)] + 1
            direction = ("reconnect" if shared else "disconnect") if changes else "none"
            values = seed, arm, t, changes, pos, direction, int(shared)
            row = observed[96 * i + t - 16]
            columns = "library initial t changes pos direction shared".split()
            require([row[k] for k in columns] == list(map(str, values)),
                    f"Metadata mismatch, library {seed}, round {t}")
    ids = np.array([int(r["library"]) for r in observed])
    shared = np.array([bool(int(r["shared"])) for r in observed])
    recent = np.array([1 <= int(r["pos"]) <= 4 for r in observed])
    np.testing.assert_array_equal(np.sort(ids), np.repeat(LIBRARIES, 192))
    return ids, [np.ones_like(shared), shared, ~shared, recent & ~shared, recent & shared]


def scores(name, info, source, windows, comparisons, library_stats, seed_stats):
    features, target = checked_inputs(source, windows)
    outcomes = rows(RESULTS / f"{name}_outcomes.csv.gz")
    data = rows(RESULTS / f"{name}_pred.csv.gz")
    require(len(data) == len(outcomes) == 3072, name)
    ids, masks = labels(source, outcomes)
    np.testing.assert_allclose(target, [float(r["target"]) for r in outcomes], atol=1e-12)
    predictions = {k: np.array([float(r[k]) for r in data]) for k in data[0]}
    require(set(predictions) == set(info["dev_mae"]) | {"Last", "Probe", "Roll", "Wrong"},
            "Missing method")
    np.testing.assert_allclose(predictions["Last"], features[:, 15], atol=1e-12)
    np.testing.assert_allclose(predictions["Probe"], features[:, 32], atol=1e-12)
    with np.load(RESULTS / f"{name}_seed_predictions.npz") as members:
        require(len(members.files) == 49, "Expected 49 individual model predictions")
        for method in info["dev_mae"]:
            keys = [f"{method}_{s}" for s in ([7] if method == "HistGB" else SEEDS)]
            values = np.stack([members[key] for key in keys])
            for key, pred in zip(keys, values):
                np.testing.assert_allclose(abs(pred - target).mean(),
                                           float(seed_stats[name, key]["mae"]), atol=1e-10)
            ensemble = values.mean(0)
            np.testing.assert_allclose(predictions[method], ensemble, atol=2e-6)
            predictions[method] = ensemble.astype(float)

    # Paired library resampling preserves all observations from both initial arms.
    draws = np.random.default_rng(121403).integers(16, size=(20000, 16))
    for segment, mask in zip(SEGMENTS, masks):
        errors = {k: abs(p[mask] - target[mask]) for k, p in predictions.items()}
        groups = [ids[mask] == library for library in LIBRARIES]
        by_library = {k: np.array([e[group].mean() for group in groups])
                      for k, e in errors.items()}
        for method, means in by_library.items():
            row = comparisons[name, segment, method]
            detail = [float(library_stats[name, segment, str(i)][method]) for i in LIBRARIES]
            np.testing.assert_allclose(means, detail, atol=2e-6)
            gap = means - by_library["AC"]
            quantiles = [.025, .975, .025 / 9, 1 - .025 / 9]
            lo, hi, adj_lo, adj_hi = np.quantile(gap[draws].mean(axis=1), quantiles)
            e = errors[method]
            stats = dict(mae=means.mean(), p95=np.quantile(e, .95), rmse=np.sqrt((e**2).mean()),
                         delta=gap.mean(), improvement_pct=100 * gap.mean() / means.mean(),
                         ci_lo=lo, ci_hi=hi)
            if method in GENERAL:
                stats.update(adjusted_lo=adj_lo, adjusted_hi=adj_hi)
            np.testing.assert_allclose(list(stats.values()), [float(row[k]) for k in stats],
                                       atol=1e-5, err_msg=f"{name}/{segment}/{method}")
            require(int(row["wins"]) == (gap > 1e-8).sum() and
                    int(row["losses"]) == (gap < -1e-8).sum() and int(row["n"]) == mask.sum(),
                    f"Count mismatch: {name}/{segment}/{method}")
        print(f"{name:10} {segment:16} {mask.sum():4} " +
              " ".join(f"{by_library[m].mean():10.6f}" for m in
                       ["AC", "Transformer", "PassiveGRU", "LastState", "Wrong"]))
    primary = comparisons[name, "all", "Transformer"]
    print("AC gain vs Transformer (ms): {:.6f}, paired 95% CI [{:.6f}, {:.6f}]".format(
        *(float(primary[k]) for k in ("delta", "ci_lo", "ci_hi"))))


def main():
    info = json.loads((BASE / "selection.json").read_bytes())
    for key, sha in info["hashes"].items():
        check_hash(BASE / key, sha)
    require(info["seed_models"] == SEEDS and
            min(GENERAL, key=info["dev_mae"].get) == info["selected"] == "Transformer",
            "Development selection changed")
    sys.path.insert(0, str(BASE))
    from data import train_dev, windows
    for name, count in [("train", 120), ("switch", 96)]:
        audit_ledgers(name, ROOT / "training_ledgers" / name,
                      BASE / "data" / f"{name}.npz", count)
    (x, _), (v, _) = train_dev()
    require(x.shape == (17664, 33) and v.shape == (1536, 33), "Training split")
    projection = json.loads((FRESH / "projection.json").read_bytes())
    check_hash(FRESH / "runs" / "manifest.json", projection["raw_manifest"])
    comparisons = table(RESULTS / "comparison.csv", ["schedule", "segment", "method"], 210)
    require([k for k in comparisons if comparisons[k]["primary"] == "True"] ==
            [("irregular", "all", "Transformer")], "Primary endpoint")
    libraries = table(RESULTS / "libraries.csv", ["schedule", "segment", "library"], 160)
    seeds = table(RESULTS / "seeds.csv", ["schedule", "run"], 98)
    print("Schedule   Segment             n         AC Transformer PassiveGRU  LastState      Wrong")
    for name in SCHEDULES:
        path = FRESH / f"{name}.npz"
        check_hash(path, projection["data"][name]["sha256"])
        source = audit_ledgers(name, FRESH / "runs" / name, path, 32)
        scores(name, info, source, windows, comparisons, libraries, seeds)
    print("PASS | 280 ledgers, 6,144 forecasts per method, 210 comparison rows")


if __name__ == "__main__":
    main()

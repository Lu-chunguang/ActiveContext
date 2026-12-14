"""Recompute the pilot bounds and the fixed-head pair analysis. No network or training."""
from pathlib import Path
from itertools import combinations, permutations
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
ORDERS = np.array([p + (3,) for p in permutations(range(3))])
LEFT, RIGHT = np.array(list(combinations(range(6), 2))).T


def pilot():
    with (HERE / "pilot.csv").open(encoding="ascii", newline="") as f:
        rows = np.array(list(csv.reader(f))[1:], dtype=float).reshape(3, 3, 6)
    assert rows[:, :, 0].sum() == 270 and (rows[:, :, 1] == 300).all()
    for run in rows:
        assert len(set(run[:, 2:5].sum(1))) == 1
        first = run[:, 2]
        assert len(set(first)) == 3
        # Every occurrence of a class has the same first size in both sets.
        ties = first[:, None] == first
        frac = (run[:, 1] / (ties @ run[:, 1]))
        assert np.all(frac == 1) and np.all(run[:, 1] >= 5)
        # A positive minimum margin means every positive outranks every negative.
        assert np.all(run[:, 5] > 0)
    print("Pilot | 270 queries, P@5 = 1.000 for both methods (class summaries)")


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def timing_profile(x, examples):
    # Log-millisecond distances to each operation's templates.
    k = np.exp(-np.minimum(80., np.abs(x[..., None, None] - examples) / .18))
    mean = k.mean(axis=-1)
    return (mean / mean.mean(-1, keepdims=True) + .06) / 1.06


def scores(user_ns, probe_ns, operations, profiles):
    x = np.log(np.maximum(user_ns, 1) / 1e6)
    z = np.log(probe_ns / 1e6)
    # The 15 pairs have chronological order. Exclude padding at the left end.
    prior = normalize(np.exp(.75 * (LEFT - 4)) * (user_ns[:, LEFT] > 0))
    current = timing_profile(x, profiles)[..., ORDERS]
    values = normalize(current[..., 0][:, LEFT] * current[..., 1][:, RIGHT]
                       * current[:, -1:, :, 2])

    def weight(ops, query):
        bank = np.stack([z[ops == j] for j in range(4)])
        m = timing_profile(x, bank)[..., ORDERS]
        past = m[..., 0][:, LEFT] * m[..., 1][:, RIGHT]
        read = m[:, -1, :, 2] if query else np.ones((len(x), 6))
        return normalize(prior * np.einsum("tpc,tc->tp", past, read))

    # Rank the three operational timings within each reference. Do not use names.
    speed = np.argsort(np.argsort(z[:, :3], kind="stable"), kind="stable")
    speed = np.column_stack((speed, np.full(6, 3)))
    weights = np.stack([weight(operations, False), weight(operations, True), weight(speed, True)])
    return weights, np.einsum("mtp,tpc->mtc", weights, values)


def evaluate():
    with np.load(HERE / "timings.npz", allow_pickle=False) as src:
        user, probe, prof = (src[key] for key in ("user_ns", "probe_ns", "profiles"))
        steps = src["probe_steps"]
    assert user.shape == (96, 18, 7) and probe.shape == (96, 6, 4)
    assert prof.shape == (4, 80) and np.all(user[:, :, -3:] > 0)
    assert user.min() > 0 and probe.min() > 0 and steps.shape == (96, 6, 4)
    outputs = [scores(u, p, ops, prof) for u, p, ops in zip(user, probe, steps)]
    weights, pred = [np.stack(arr) for arr in zip(*outputs)]
    # Only scoring uses the two boolean masks.
    with np.load(HERE / "evaluation.npz", allow_pickle=False) as target:
        pair, workflow = target["pair"], target["workflow"]
    assert pair.shape == (96, 18, 15) and workflow.shape == (96, 18, 6)
    assert np.all(pair.sum(-1) == 1) and np.all(workflow.sum(1) == 3)
    # Preserve the original full-precision ranking for numerical near-ties.
    # A unique maximum separated by more than 1e-12 must match independently.
    with np.load(HERE / "archived_ties.npz", allow_pickle=False) as ranking:
        maxima = ranking["maxima"]
    within = weights.max(-1, keepdims=True) - weights <= 1e-12
    assert maxima.shape == weights.shape and maxima.any(-1).all()
    assert np.all(~maxima | within)
    top_pair = normalize(maxima)
    independent = (normalize(weights == weights.max(-1, keepdims=True)) *
                   pair[:, None]).sum(-1).mean((0, 2))
    pair_rate = (top_pair * pair[:, None]).sum(-1).mean((0, 2))
    print("Recomputed exact-tie rates", np.round(100 * independent, 4))
    assert np.max(abs(independent - pair_rate)) <= 1 / 1728
    pair_mass = (weights * pair[:, None]).sum(-1)
    top_class = normalize(pred == pred.max(-1, keepdims=True))
    cm = np.einsum("btc,bmtk->bmck", workflow, top_class)
    f1 = (2 * np.diagonal(cm, axis1=2, axis2=3) / (cm.sum(2) + cm.sum(3))).mean(2)
    group_f1 = f1.reshape(32, 3, 3).mean(1)
    delta = group_f1[:, 1] - group_f1[:, 0]
    ix = np.random.default_rng(330096).integers(0, 32, size=(20000, 32))
    ci = np.quantile(delta[ix].mean(1), [.025/6, 1-.025/6])
    for j, label in enumerate(["Without current", "With current", "Anonymous speed"]):
        print(f"{label:16} | correct top pair {pair_rate[j]:.6%} | Macro-F1 {f1[:,j].mean():.6f}")
    print(f"Macro-F1 gain {delta.mean():.6f} | adjusted interval {ci[0]:.6f} to {ci[1]:.6f}")
    hits = (top_class * workflow[:, None]).sum(-1)
    diff = hits[:, 1] - hits[:, 0]
    corrected = np.argwhere(diff == 1)
    b, row = corrected[0]
    mass = pair_mass[b, :2, row]
    print(f"First correction | true pair weight {mass[0]:.4%} to {mass[1]:.4%}")
    print(f"Classification | {len(corrected)} fixed, {(diff == -1).sum()} harmed")
    np.testing.assert_allclose(pair_rate, [.51446759, .6640625, .6640625], atol=1e-7)
    np.testing.assert_allclose(f1.mean(0), [.84219163, .86425678, .86425678], atol=1e-7)
    np.testing.assert_allclose(ci, [.01061618, .03264862], atol=1e-7)
    np.testing.assert_allclose(mass, [.11628855, .59114520], atol=1e-7)
    assert len(corrected) == 48 and (diff == -1).sum() == 11
    assert (LEFT[pair[b, row]][0], RIGHT[pair[b, row]][0]) == (3, 4)
    assert np.array_equal(user[b, row, -4:], [136700, 34400, 512800, 450700])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    pilot()
    evaluate()
    print("PASS | Pilot summary and fixed-head history weighting.")

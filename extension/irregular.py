"""Read-only audit of paired irregular predictions, fixed-mix scenarios and the AC gate."""
from pathlib import Path
import argparse
import hashlib
import json
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SEEDS = (7, 29, 73)
TOL = 1e-8
BOOT = np.random.default_rng(121403).integers(16, size=(20000, 16))


def near(a, b, atol=1e-8):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def forward(p, a, current, weights):
    """Independent NumPy forward pass. Only user history and prior/current probes enter."""
    def compact(z):
        return np.sign(z) * np.log1p(np.abs(z))

    def mag(z):
        return np.log1p(np.abs(z))

    def linear(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    def mlp(x, name):
        u = linear(x, name + ".0")
        return linear(u * sigmoid(u), name + ".2")

    dp = np.diff(p, prepend=p[:, :1], axis=1)
    da = np.diff(a, prepend=a[:, :1], axis=1)
    e = a - p
    gap = current - p[:, -1]
    f = np.stack((compact(e), mag(e), compact(da - dp), compact(da),
                  compact(dp), mag(da), mag(dp), compact(abs(dp) - abs(e)),
                  p / 6, a / 6), axis=-1)
    x = np.stack((current / 6, p[:, -1] / 6, compact(gap), mag(gap),
                  compact(current - a[:, -1]), compact(dp[:, -1]),
                  compact(e[:, -1])), axis=-1)

    h = np.zeros((len(p), 24))
    states = []
    for i in range(16):
        u = f[:, i] @ weights["rnn.weight_ih_l0"].T + weights["rnn.bias_ih_l0"]
        v = h @ weights["rnn.weight_hh_l0"].T + weights["rnn.bias_hh_l0"]
        reset, update = np.split(sigmoid(u[:, :48] + v[:, :48]), 2, axis=1)
        proposal = np.tanh(u[:, 48:] + reset * v[:, 48:])
        h = proposal + update * (h - proposal)
        states.append(h)
    states = np.stack(states, axis=1)
    q = mlp(np.c_[h, x], "query")
    k = linear(states, "key")
    logits = np.sum(q[:, None, :] * k, axis=2) / 4 + np.arange(-15, 1) * 0.12
    attention = np.exp(logits - logits.max(1, keepdims=True))
    attention /= attention.sum(1, keepdims=True)
    pooled = np.sum(attention[..., None] * states, axis=1)
    z = mlp(np.c_[pooled, h, x], "head")
    base = p[:, -1] + 2 * np.tanh(z[:, 0])
    read = current + 2 * np.tanh(z[:, 1])
    g = sigmoid(z[:, 2])
    return np.maximum(0.001, (1 - g) * base + g * read), g


def inputs(root):
    b = root / "benchmark"
    mt = root / "passive_match" / "results"
    main = b / "results"
    f = pd.read_csv(main / "irregular_outcomes.csv.gz")
    pred = pd.read_csv(main / "irregular_pred.csv.gz")
    aux = pd.read_csv(mt / "predictions.csv.gz").query("schedule == 'irregular'").reset_index(drop=True)
    assert len(f) == len(pred) == len(aux) == 3072
    pd.testing.assert_frame_equal(f, aux[f.columns])
    assert not f.duplicated(["library", "initial", "t"]).any()
    with np.load(b / "fresh" / "irregular.npz") as archive:
        series = archive["series"]
        cuts = [list(map(int, s.split(","))) for s in archive["cuts"]]
        arms, seeds = archive["arm"], archive["seed"]
    assert series.shape == (32, 112, 3)
    assert all(len(j) == 3 for j in cuts)
    assert np.array_equal(f.library, np.repeat(seeds, 96))
    assert np.array_equal(f.initial, np.repeat(arms, 96))
    assert np.array_equal(f.t, np.tile(np.arange(16, 112), 32))
    near(f.target, series[:, 16:, 0].ravel())
    near(pred.Probe, series[:, 16:, 1].ravel())
    near(pred.Last, series[:, 15:-1, 0].ravel())
    events = {"loss": [], "return": []}
    for i, (arm, indexes) in enumerate(zip(arms, cuts)):
        # Events are assigned from the schedule, never inferred from gate values.
        share = arm == "disconnect"
        flags = np.full(112, share, dtype=int)
        for idx in indexes:
            events["loss" if share else "return"].append(96 * i + idx - 16)
            share = not share
            flags[idx:] = share
        near(flags[16:], f.shared.iloc[96*i:96*(i+1)])

    p = np.stack([s[t-16:t, 0] for s in series for t in range(16, 112)])
    a = np.stack([s[t-16:t, 1] for s in series for t in range(16, 112)])
    current = series[:, 16:, 1].ravel()
    gates = []
    manifest = json.loads((b / "selection.json").read_bytes())
    with np.load(main / "irregular_seed_predictions.npz") as original:
        for method in ("AC", "Transformer", "GRU", "PassiveGRU"):
            forecast = np.mean([original[f"{method}_{s}"] for s in SEEDS], axis=0)
            near(forecast, pred[method], 2e-6)
            pred[method] = forecast.astype(float)
        for s in SEEDS:
            location = f"models/AC_{s}.pt"
            path = b / location
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["hashes"][location]
            trained = torch.load(path, map_location="cpu", weights_only=True)
            w = {k: v.numpy().astype(float) for k, v in trained.items()}
            yh, gate = forward(p, a, current, w)
            near(yh, original[f"AC_{s}"], 0.00004)
            gates.append(gate)
    near(aux.with_probe, pred.GRU, 2e-6)
    near(np.mean([aux[f"passive_{s}"].to_numpy(np.float32) for s in SEEDS], axis=0), aux.passive)
    # Use the main release's full-precision seed averages and the matched control's
    # original forecast pairs. Decimal serialization differs by under 2e-6 ms.
    errors = pred[["AC", "Transformer", "GRU", "PassiveGRU", "Last", "Probe"]].copy()
    errors["matched_passive"], errors["matched_probe"] = aux.passive, aux.with_probe
    errors = errors.sub(f.target, axis=0).abs()
    assert np.isfinite(errors.to_numpy()).all()
    return f, errors, np.mean(gates, axis=0), events


def paired(f, errors):
    by = errors.groupby(f.library).mean()
    assert len(by) == 16 and f.groupby("library").size().eq(192).all()
    by = by[["AC", "Transformer", "GRU"]].copy()
    summary = []
    for model in ("Transformer", "GRU"):
        diff = by[model] - by.AC
        by[model + "_minus_AC"] = diff
        omit = (diff.sum() - diff) / (len(diff) - 1)
        by[model + "_minus_AC_excluding_this_library"] = omit
        summary.append({"comparator": model, "mean_diff": diff.mean(),
                        "median_diff": diff.median(), "smallest_diff": diff.min(),
                        "largest_diff": diff.max(), "wins": int((diff > TOL).sum()),
                        "min_leave_one_out": omit.min(), "max_leave_one_out": omit.max()})
    return by.reset_index(), pd.DataFrame(summary)


def segments(f):
    return {"all": f.t >= 16, "shared": f.shared == 1, "independent": f.shared == 0,
            "lost_first4": (f.direction == "disconnect") & f.pos.between(1, 4),
            "rejoined_first4": (f.direction == "reconnect") & f.pos.between(1, 4)}


def gains(f, errors, root):
    source = pd.read_csv(root / "benchmark/results/comparison.csv").query("schedule=='irregular'")
    source = source.set_index(["segment", "method"])
    table = pd.read_csv(root / "passive_match/results/comparison.csv").query("schedule=='irregular'")
    out = []
    for name, mask in segments(f).items():
        for control, candidate in [("Transformer", "AC"), ("GRU", "AC"),
                                   ("matched_passive", "matched_probe")]:
            d = errors.loc[mask, control] - errors.loc[mask, candidate]
            by = d.groupby(f.library[mask]).mean()
            assert len(by) == 16
            ref = source.loc[(name, control)] if candidate == "AC" else table.set_index("segment").loc[name]
            near(by.mean(), ref.delta)
            boot = by.to_numpy()[BOOT].mean(1)
            ci = np.quantile(boot, [0.025, 0.975])
            near(ci, [ref.ci_lo, ref.ci_hi])
            q = d.quantile([.05, .5, .95]).to_numpy()
            win, loss = d[d > TOL], -d[d < -TOL]
            out.append(dict(control=control, candidate=candidate, segment=name, n=len(d),
                            improved=len(win), worse=len(loss), ties=len(d)-len(win)-len(loss),
                            win_pct=100*len(win)/len(d), mean_win_ms=win.mean(), mean_harm_ms=loss.mean(),
                            pooled_q05_ms=q[0], pooled_median_ms=q[1], pooled_q95_ms=q[2],
                            pooled_mean_ms=d.mean(), library_mean_ms=by.mean(),
                            library_ci_lo=ci[0], library_ci_hi=ci[1]))
    return pd.DataFrame(out)


def mix(f, errors):
    """Counterfactual arithmetic with fixed within-state error distributions."""
    fields = ["matched_passive", "matched_probe"]
    losses = errors[fields].groupby([f.library, f.shared]).mean().unstack()
    assert losses.shape == (16, 4)
    assert f.groupby(["library", "shared"]).size().eq(96).all()
    shared = losses.xs(1, axis=1, level=1).to_numpy()
    independent = losses.xs(0, axis=1, level=1).to_numpy()
    def gain(x):
        return x[:, 0] - x[:, 1]
    ds, di = gain(shared), gain(independent)
    bs, bi = ds[BOOT].mean(1), di[BOOT].mean(1)
    pstar = -di.mean() / (ds.mean() - di.mean())
    assert np.all((bi < 0) & (bs > 0))
    threshold = -bi / (bs - bi)
    lo, hi = np.quantile(threshold, [0.025, 0.975])
    rows = []
    for p in sorted([0, .1, .2, .25, .5, .75, .9, 1, pstar]):
        scores = p * shared + (1 - p) * independent
        ci = np.quantile(p * bs + (1-p) * bi, [.025, .975])
        rows.append(dict(shared_fraction=p, passive_mae_ms=scores[:, 0].mean(),
                         probe_mae_ms=scores[:, 1].mean(), gain_ms=gain(scores).mean(),
                         gain_ci_lo=ci[0], gain_ci_hi=ci[1]))
    near(np.mean((ds + di)/2), errors.matched_passive.mean() - errors.matched_probe.mean())
    return pd.DataFrame(rows), pd.DataFrame([dict(crossing=pstar, ci_lo=lo, ci_hi=hi,
                                                  paired_draws=len(threshold), in_range=len(threshold))])


def transitions(f, errors, gate, events, root):
    old = pd.read_csv(root / "diagnostics/event_means.csv").set_index(["event", "offset"])
    rows = []
    for event, ids in events.items():
        assert len(ids) == 48
        ix = np.array(ids)
        for offset in range(-4, 9):
            ind = ix + offset
            assert (ind // 96 == ix // 96).all()
            e = errors.iloc[ind]
            n = f.library.iloc[ind].value_counts()
            assert len(n) == 16 and n.eq(3).all()
            g = gate[ind]
            near([g.mean(), e.AC.mean(), e.PassiveGRU.mean()],
                 old.loc[(event, offset), ["gate", "mae_ac", "mae_passive"]], 2e-6)
            rows.append(dict(event=event, offset=offset, n=len(g), gate_mean=g.mean(),
                             gate_median=np.median(g), above_half=int((g > .5).sum()),
                             raw_probe_closer=int((e.Probe < e.Last).sum()),
                             gate_above_half_probe_farther=int(((g > .5) & (e.Probe > e.Last)).sum()),
                             ac_mae_ms=e.AC.mean(), passive_gru_mae_ms=e.PassiveGRU.mean(),
                             ac_beats_passive_gru=int((e.AC < e.PassiveGRU).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE.parent, help="The extracted ActiveContext repository.")
    ap.add_argument("--write", type=Path, help="Write results into a new folder. Default verifies archived CSVs.")
    cfg = ap.parse_args()
    root = cfg.root.resolve(strict=True)
    f, errors, gate, events = inputs(root)
    by, summary = paired(f, errors)
    scenarios, crossing = mix(f, errors)
    out = {"library_pairs": by, "library_summary": summary, "request_gains": gains(f, errors, root),
           "mixture": scenarios, "crossing": crossing, "gate_events": transitions(f, errors, gate, events, root)}
    if cfg.write:
        cfg.write.mkdir(parents=True, exist_ok=False)
    for name, df in out.items():
        if cfg.write:
            df.to_csv(cfg.write / (name + ".csv"), index=False, float_format="%.12f")
        else:
            saved = pd.read_csv(HERE / "results" / (name + ".csv"))
            pd.testing.assert_frame_equal(df, saved, check_dtype=False, check_exact=False, atol=1e-7, rtol=0)
    print(summary.to_string(index=False))
    print(crossing.to_string(index=False))
    print("Verified all irregular inputs and AC gate forecasts.")
    print("Wrote tables." if cfg.write else "Verified all six extension tables.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are retained.")
    main()

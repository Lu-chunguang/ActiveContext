"""Replay the latency contrast and the archived pre-request change scores offline."""
from hashlib import sha256
from pathlib import Path
import numpy as np


BASE = Path(__file__).resolve().parent


def read(name, digest):
    path = BASE / name
    assert sha256(path.read_bytes()).hexdigest() == digest, name
    return np.loadtxt(path, delimiter=",", skiprows=1)


def calibrate():
    rows = read("latencies.csv.gz", "4901762ab3b2a20b6f95f952413cb956bc4695c2f263fdea8b8994ff77de3d76")
    assert rows.shape == (1200, 5)
    run, network, service, first, gap = rows.T
    test = run > 0
    assert (test.sum(), (~test).sum()) == (800, 400)
    assert np.all((network == 0) ^ (service == 0))
    print("Configured network RTT, server wait -> median first byte, SYN gap (ms)")
    for pair, goal in [((10, 0), (10.8525405, 10.4119435)),
                       ((0, 10), (10.9215975, 0.281036)),
                       ((30, 0), (31.011207, 30.4757055)),
                       ((0, 30), (31.063868, 0.2893665))]:
        use = (network == pair[0]) & (service == pair[1])
        assert np.array_equal(np.bincount(run[use].astype(int)), [100, 100, 100])
        med = np.median(rows[use & test, 3:], axis=0)
        np.testing.assert_allclose(med, goal, rtol=0, atol=1e-8)
        print(pair, "->", *[f"{v:.6f}" for v in med])
    label = (service > 0)
    for name, x, expected in [("First byte", first, [191, 193]),
                              ("SYN gap", gap, [400, 400])]:
        distances = abs(x[test, None] - x[~test][None, :])
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :11]
        guess = label[~test][neighbors].sum(axis=1) >= 6
        correct = (guess == label[test]).reshape(2, 400).sum(axis=1)
        assert correct.tolist() == expected
        print(name, "correct by held-out run", correct, "total", correct.sum(), "/ 800")


def changes():
    rows = read("change_scores.csv.gz", "4a391cfb228060ee881f4ebeea1ed28d3a3c6e60079af18cceadac5a2e6072a5")
    assert rows.shape == (15360, 7)
    scene, last, pre, now = rows[:, :4].T
    assert np.array_equal(scene, np.tile(np.repeat(np.arange(5), 96), 32))
    assert np.array_equal(last.reshape(-1, 96)[:, 1:], now.reshape(-1, 96)[:, :-1])
    y = now != last
    assert y.sum() == 2418
    scores = rows[:, 4:]
    assert np.all((scores >= 0) & (scores <= 1))
    # Each column has its own threshold from eight earlier calibration libraries.
    warn = scores > [0.5830751508179248, 0.5665318519863959, 0.6131290518955389]
    print("Methods in order: history, history + independent read, history + candidate read")
    for mask, goal, title in [(y, [74, 69, 516], "True positives"),
                              (~y, [192, 199, 165], "False positives")]:
        counts = warn[mask].sum(axis=0)
        assert counts.tolist() == goal
        print(title, counts, "/", mask.sum(), "rates (%)", np.round(100 * counts / mask.sum(), 3))
    for k, expected in enumerate([[28, 19, 494], [27, 27, 13], [19, 23, 9], [0]*3, [0]*3]):
        mask = y & (scene == k)
        assert mask.sum() == (806 if k < 3 else 0)
        assert warn[mask].sum(axis=0).tolist() == expected
        print("Condition", k, "hits", expected, "/", mask.sum())
    prior = (last != pre) & (pre == now)
    later = (last == pre) & (pre != now)
    for timing, expected, name in [(prior, [20, 14, 470], "before"),
                                   (later, [7, 4, 9], "after"),
                                   (~(prior | later), [1, 1, 15], "both")]:
        mask = y & (scene == 0) & timing
        counts = warn[mask].sum(axis=0)
        assert counts.tolist() == expected
        print("Shared changes", name, "hits", counts, "/", mask.sum())
    high_error = np.where(y[:, None], 1.0 - scores, scores) >= 0.90
    assert high_error.sum(axis=0).tolist() == [105, 148, 234]
    assert high_error[(scene == 0) & later].sum(axis=0).tolist() == [5, 7, 123]
    print("High-confidence errors", high_error.sum(axis=0))
    print("Brier scores", np.round(np.mean((y[:, None] - scores)**2, axis=0), 4))
    # Resample intact libraries, including all five scenarios, for both methods.
    indices = np.random.default_rng(712).integers(0, 32, size=(5000, 32))
    delta = warn[:, 2].astype(int) - warn[:, 0].astype(int)
    for mask, name, target in [(y, "Recall", [16.8489, 19.7224]),
                               (~y, "False-positive rate", [-0.4971, 0.1003])]:
        num = (mask * delta).reshape(32, -1).sum(axis=1)
        den = mask.reshape(32, -1).sum(axis=1)
        change = 100 * num[indices].sum(axis=1) / den[indices].sum(axis=1)
        ci = np.quantile(change, [0.025, 0.975])
        np.testing.assert_allclose(ci, target, rtol=0, atol=0.0001)
        print(name, "change (percentage points)", round(100*num.sum()/den.sum(), 3),
              "paired 95% interval", np.round(ci, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization. Verification uses assertions.")
    calibrate()
    changes()
    print("PASS | Calibration and change scores")

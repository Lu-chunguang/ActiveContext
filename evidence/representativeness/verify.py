"""Recompute two exploratory representativeness tests using the Python standard library."""
import csv
import gzip
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parent


def read(name, factors, start, count):
    groups = defaultdict(list)
    with (ROOT / name).open(encoding="utf8", newline="") as handle:
        for row in csv.reader(handle):
            if row[0] in ("collection", "schedule"):
                continue
            group = tuple(map(int, row[:factors]))
            assert int(row[factors]) == start + len(groups[group])
            a, y = map(float, row[factors + 1:])
            assert all(isfinite(z) and z > 0 for z in (a, y))
            groups[group].append((a, y))
    assert all(len(rows) == count for rows in groups.values())
    return groups


def near(value, expected):
    assert isclose(value, expected, abs_tol=1e-10, rel_tol=0), (value, expected)


def placement():
    series = read("placement.csv", 3, 0, 30)
    reference = {
        (0, 0): (11.90694094, 16.14551953),
        (0, 1): (11.732394875, 12.97833828),
        (1, 0): (11.75033311, 4.45726840),
        (1, 1): (11.67502463, 0.46120736)
    }
    assert set(series) == {(s, p, b) for s in range(1, 6) for p, b in reference}
    print("Mininet | shared path, shared backend | n | history MAE, probe MAE (ms)")
    for (path, backend), expected in reference.items():
        h_err, a_err = [], []
        for s in range(1, 6):
            rows = series[s, path, backend]
            for t in range(10, 30):
                baseline = median(y for _, y in rows[t-6:t])
                probe, target = rows[t]
                h_err.append(abs(baseline - target))
                a_err.append(abs(probe - target))
        h, a = map(fmean, (h_err, a_err))
        assert len(h_err) == len(a_err) == 100
        near(h, expected[0])
        near(a, expected[1])
        print(f"Mininet | {path}, {backend} | 100 | {h:.6f}, {a:.6f}")


def passive(model, recent):
    """Frozen histogram gradient boosting. Features run from newest to oldest."""
    assert len(recent) == 16
    y = model["base"]
    for tree in model["trees"]:
        node = 0
        for _ in tree:
            feature, threshold, left, right, value = tree[node]
            if not left:
                y += value
                break
            node = int(left if recent[int(feature)] <= threshold else right)
        else:
            raise ValueError("Cycle in decision tree")
    return max(0.0, y)


def local(history, probe, baseline):
    """Use only completed outcomes. Ties in distance favor the newest round."""
    delta = abs(probe - baseline)
    neighbors = sorted(
        reversed(history[-16:]),
        key=lambda row: abs(abs(row[0] - row[1]) - delta),
    )[:8]
    saving = fmean(abs(y - h) - abs(y - a) for a, h, y in neighbors)
    return saving > 0


def loss():
    tests = read("loss.csv", 1, -32, 36)
    assert set(tests) == {(i,) for i in range(1, 41)}
    with gzip.open(ROOT / "passive.json.gz", "rt", encoding="utf8") as f:
        model = json.load(f)
    assert len(model["trees"]) == 80
    h_err, rule_err, adopted = [], [], []
    for rows in tests.values():
        history = []
        for t in range(16, len(rows)):
            h = passive(model, [y for _, y in reversed(rows[t-16:t])])
            a = rows[t][0]
            if len(history) >= 16:
                use = local(history, a, h)
                forecast = a if use else h
                adopted.append(use)
                h_err.append(abs(h - rows[t][1]))
                rule_err.append(abs(forecast - rows[t][1]))
            history.append((a, h, rows[t][1]))
    assert len(adopted) == 160 and sum(adopted) == 133
    p, r = map(fmean, (h_err, rule_err))
    near(p, 2.1188685726771204)
    near(r, 3.4864443514013885)
    print(f"Loss of sharing | probe used {sum(adopted)}/160 | history {p:.6f}, rule {r:.6f} ms")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that assertions remain enabled.")
    placement()
    loss()
    print("PASS | Resource sharing and historical selection.")

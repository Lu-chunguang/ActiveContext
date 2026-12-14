# Post hoc input control with a matched GRU

This experiment estimates how much the reference measurements help one forecasting model. It keeps the benchmark GRU and training rows fixed while changing the information available to the model. This analysis was added after the main benchmark had been scored. It is outside the original nine-model comparison.

## Reproduce

Use the benchmark environment and run from the repository root. Verification loads both sets of checkpoints on CPU, checks the archived active predictions by seed, and recomputes the supplied tables.

```sh
python -B passive_match/matched.py verify
```

To retrain the passive control, choose a new output directory. The program refuses to replace previous weights. Training also scores both schedules.

```sh
python -B passive_match/matched.py train --output runs/passive_match
python -B passive_match/matched.py verify --output runs/passive_match
```

## Comparison

The active arm is the frozen **GRU** in `benchmark/bench.py`. The passive arm uses that same encoder, head and 6,696 parameters. For every training, validation and test window, it copies the 16 completed user durations into the 16 past probe slots and copies the last completed user duration into the current probe slot. The transformation occurs before computing features. Every control feature therefore depends only on past user observations, and the same transformation is present during fitting. The original benchmark's separate `PassiveGRU` has a different architecture and training set.

Both arms use the same 33,024 training rows, 1,536 validation rows, initializations (7, 29 and 73), shuffling protocol, MAE loss, optimizer and validation stopping rule. Early stopping can select different epochs. Replacing the probes makes the augmented training views of each original user sequence identical. Retaining those rows matches the user-target frequencies and nominal training budget. This intervention removes the combined information from past and current probes. It cannot separate their individual contributions or measure the cost of physically disabling probes.

## Results

Each number is a mean absolute error in milliseconds. We average the three predictions per target before scoring, average absolute errors within library, then give each of the 16 libraries equal weight. Positive differences favor probe access. Confidence intervals use 20,000 paired library bootstrap draws with seed 121403. They are exploratory and unadjusted for multiple comparisons.

| Schedule and segment | Targets | Passive | With probes | Passive minus with probes, 95% CI |
|---|---:|---:|---:|---:|
| Irregular overall | 3,072 | 1.8734 | 1.6069 | 0.2665 [0.2194, 0.3139] |
| Shared state | 1,536 | 1.8762 | 1.1642 | 0.7120 [0.6267, 0.8023] |
| Independent states | 1,536 | 1.8706 | 2.0495 | −0.1789 [−0.2233, −0.1235] |
| First four after losing alignment | 192 | 1.8828 | 2.5133 | −0.6306 [−0.8458, −0.3734] |
| Single switch overall | 3,072 | 1.8980 | 1.5672 | 0.3308 [0.2832, 0.3794] |

Probe access lowered irregular-schedule MAE by 14.23% overall and helped in all 16 libraries. Under independent delay states, 15 of the 16 libraries favored passive observations alone. The first four observations after losing alignment are a subset of the independent group. Both schedules use the same libraries. State labels enter scoring only.

The `results` folder contains `weights` with three passive checkpoints and training curves, per-seed and ensemble forecasts in `predictions.csv.gz`, the paired library means in `libraries.csv`, and the contrasts in `comparison.csv`. All original benchmark inputs and active checkpoints remain in `benchmark`.

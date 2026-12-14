# Post hoc checks for the extended paper

These analyses reuse the 3,072 forecasts from the irregular test schedule. They require the archive's Python 3.11 environment and its pinned NumPy, pandas and CPU PyTorch packages. No Internet access, new measurements or training are needed.

With this directory named `extension` inside the extracted ActiveContext repository, run the following command from the repository root. It reads trusted model weights and compares all six recalculated tables with the included CSV files.

```sh
python -B extension/irregular.py
```

For a separately extracted copy of this directory, run `python -B irregular.py --root /path/to/ActiveContext` from this directory. To export the tables instead of checking them, append `--write new_folder` with a path that does not already exist.

## Reading the tables

All errors and differences use milliseconds. A positive gain means the candidate reduced the absolute prediction error relative to the control. None of these differences measures a change in actual response time.

- **library_pairs.csv** lists mean absolute errors and paired gains by library. The final columns for each comparator report the average over the other 15 libraries. These are deletion checks on fixed predictions. There is no new model fitting.
- **library_summary.csv** summarizes those 16 differences. Excluding any single library leaves a positive average gain of 0.0291–0.0367 ms for ActiveContext (AC) over the Transformer.
- **request_gains.csv** counts individual improvements, losses and ties within 0.00000001 ms. Mean win and harm are positive sizes conditional on the direction. The quantiles pool individual signed gains. The intervals use library averages. The probe-enabled and history-only arms labeled `matched` use the same GRU architecture trained with different information. They are distinct from the original PassiveGRU. Early four-round windows are subsets of the respective regimes.
- **mixture.csv** holds each library's measured shared and independent errors fixed. Both models are assigned the same hypothetical shared fraction p in every library. The resulting gain is p × 0.712011 + (1 − p) × (−0.178922) for the matched GRU pair. Only p = 0.5 reproduces the observed mix of 96 shared and 96 independent forecasts per library. Other fractions are calculated scenarios.
- **crossing.csv** reports the fraction where the two weighted average errors coincide. For each paired resample of libraries we recompute both regime gains and solve for the crossing. All 20,000 resamples yield a crossing between zero and one. The estimate of 20.08% assumes unchanged conditional errors. Changes in switching frequency, history or service behavior could alter both errors. This fraction is unsuitable as a decision threshold or deployment recommendation.
- **gate_events.csv** reports 13 offsets around loss and return of shared delays. Offset zero is the first affected request. Each row contains 48 events from 16 libraries. The gate is averaged over three fits per request, then summarized over events. The diagnostic compares that weight with which *raw* anchor was closer after the fact. Both predicted anchors include corrections informed by both inputs. A weight over one half need not imply a worse final prediction when the raw probe is farther away. The first loss and return rows contain repeated observations, so the event count does not give the number of independent samples.

## Verification and uncertainty

The script reconstructs inputs from the timing arrays, checks the alignment of the matched and benchmark records, and checks the three archived ActiveContext model digests against the selection record before loading. An independent NumPy implementation of the recurrent model reconstructs all three sets of frozen predictions within 0.00004 ms. The gate trajectory is checked against the original event summaries to 0.000002 absolute tolerance. Per-request comparisons use the archived seed averages to avoid decimal serialization effects.

Paired intervals resample 16 whole libraries with replacement 20,000 times using NumPy seed 121403. Each draw keeps both models and both regimes together. The intervals use the 2.5th and 97.5th percentiles and are unadjusted for multiple exploratory analyses. Counts of overlapping windows are descriptive. All tests condition on the previously trained models and the existing controlled workload.

# Forecasts around the first loss of sharing

The example in the paper follows document collection 9882201 in the irregular schedule. The series begins with a shared delay process and changes at zero-based rounds 39, 61 and 83. The first 16 rounds supply history. The five consecutive forecasts in `trace.csv` come from the primary evaluation set. This is a retrospective illustration of one event among 48 losses of sharing in the same test.

From the ActiveContext directory, with the benchmark dependencies installed, run the following command.

```sh
python -B evidence/case_study/verify.py
```

The script checks the archived model and data hashes, reconstructs each input directly from `benchmark/fresh/irregular.npz`, applies the three frozen ActiveContext models, compares all 3,072 ensemble forecasts with `benchmark/results/irregular_pred.csv.gz` and verifies the five rows against `trace.csv`. The `--root` option points to the repository if the verifier is run separately. Use `--export NEW_FILE.csv` to save an additional copy.

The input consists of 16 completed user durations, their 16 paired probe durations and the current probe duration. The three predictions, three gate values and three attention vectors are averaged separately across initializations 7, 29 and 73. Each model first combines its own two corrected estimates. The current user duration and sharing state enter the analysis only after prediction.

| Field | Interpretation |
|---|---|
| round | Zero-based index in the measured series |
| probe_ms | Measured duration of the fixed read before the user request |
| forecast_ms | Mean forecast of the first ordinary exchange |
| user_ms | Measured duration of that exchange |
| absolute_error_ms | Absolute difference between the forecast and the observation |
| gate_fraction | Mean weight on the corrected probe estimate |
| attention_previous_fraction | Mean attention to the GRU state ending one round earlier |
| shared_after_scoring | Evaluator's indicator that the two streams use the same delay process |

At round 39 the probe took 1.0248 ms while the user exchange took 7.0474 ms. The forecast missed by 5.6739 ms. At round 40 the attention on the state ending at 39 reached 99.67% and the probe gate fell to 20.15%. The forecast still exceeded the measured duration by 2.8747 ms. This example separates the two weights and illustrates a late correction. A state summarizes a sequence, and its attention weight does not establish a causal explanation or a probability of change. The all-event comparison is available in `extension/results/gate_events.csv`.

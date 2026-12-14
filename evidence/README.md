# Measurement, development and error analysis

These checks accompany the 40-page edition of *Forecasting User Response Times with ActiveContext*. All studies use controlled, benign workloads. The primary forecast compares models before the next ordinary request. The semantic tests use different decision times.

Run `python -B evidence/verify_all.py` from the extracted ActiveContext directory after installing the pinned requirements. Keep the whole repository together. The case study reads the original forecasting checkpoints. Verification never initiates traffic.

| Paper | Folder | Scope of the check |
|---|---|---|
| pp. 8–9, Tables 4–5 | [calibration](calibration/README.md) | Timing rows and archived classifier scores. Recomputes the separation test, change counts and paired intervals. |
| pp. 10 and 15, Tables 6–7 and 12 | [semantic_history](semantic_history/README.md) | Checks the pilot from score margins and byte counts. Reconstructs weighting from selected third-operation windows. |
| p. 16, Table 13 | [representativeness](representativeness/README.md) | Replays four path and backend configurations and the subsequent local rule. |
| p. 23, Table 16 | [development](development/README.md) | Recalculates within-cohort means and paired uncertainty from per-library errors. |
| p. 31, Figure 7 and Table 21 | [case_study](case_study/README.md) | Replays frozen models, checks all 3,072 primary forecasts and reconstructs the five example rounds. |
| pp. 26 and 33, Tables 18, 22–23 | [benchmark](../benchmark/results/comparison.csv) and [matched controls](../passive_match/results/comparison.csv) | Original and controlled GRU comparisons in the core package. Use `python -B verify_extended.py`. |

The three-class pilot, six-class gallery, confirmation study and pair-weight study are separate tests. The Mininet calibration, resource-placement study and local timing experiments also use distinct clocks. The 38 ms example on p. 3 illustrates a decision and is excluded from every score. No pilot model refit, raw packet capture, new validation sample or attack-detection benchmark is implied by these checks.

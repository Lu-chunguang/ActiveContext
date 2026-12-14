# ActiveContext v1.1

**Xuanhao Lin, Chunguang Lu and Yuxuan Wang**  
Computer and Information Systems, Wenzhou-Kean University

**Can a fixed test read help predict how long the next user request will take?** This repository contains the measured workload, code, weights and predictions for a controlled document-service experiment. The forecast is made after the test read finishes and before the user request starts. All times are milliseconds.

On the primary three-switch schedule, ActiveContext reduced mean absolute error (MAE) from **1.6104 to 1.5772 ms** relative to the Transformer selected on development data. That is a **2.06% reduction in prediction error**. The service itself ran at the same speed for every model because each model replayed the same observations. All workloads were benign. This study provides no intrusion-detection or deployment performance estimate.

## Companion to the integrated research paper

For the 40-page edition, use the two verification commands below from the extracted ActiveContext folder. See the [guide to added evidence](evidence/README.md) for the exact tables each check covers and whether its inputs are measurements, stored predictions or summaries. Installation and execution are separate from fresh data collection.

## Verify the extended paper

Use Python 3.11 in a fresh environment. Open the extracted `ActiveContext` folder. Install the pinned packages once, then run the verifier. It loads local checkpoints, so use a trusted copy. Keep assertions enabled.

```sh
python -m pip install -r requirements.txt
python -B verify_extended.py
python -B evidence/verify_all.py
```

The first verifier runs `verify_paper.py --models` and each of the four checks below in separate processes. It stops on the first failure. Its final line on success is `PASS | Short paper and all four extended analyses verified.` These checks use archived data and trained weights. They require no new traffic, training or external services. For a full replay of all original prediction columns, see **Replay and retrain** below.

| Extended analysis | Source and interpretation | Standalone check |
| --- | --- | --- |
| [Semantic transfer](semantic_analysis/README.md) | Variation across later Mininet example banks and 24 local TLS collection blocks | `python -B semantic_analysis/robustness.py` |
| [Timing and workload](timing_audit/README.md) | Recorded workflow counts and equality of configured levels before jitter | `python -B timing_audit/audit_states.py` |
| [Past and present probes](probe_factorial/README.md) | Four matched GRU conditions, six additional trained checkpoints and paired interaction estimates | `python -B probe_factorial/factorial.py verify` |
| [Error and gate checks](extension/README.md) | Library deletion, individual gains and harms, fixed-mix scenarios and a second implementation of the gate | `python -B extension/irregular.py` |

### What prior probes change

All four GRU conditions retain the same ordinary history. Under irregular switching, adding the fresh probe reduced MAE by **0.0260 ms** without past probes and by **0.2673 ms** with past probes. The difference was **0.2413 ms** (95% paired interval 0.1975 to 0.2860 ms). This difference was positive under shared delays (+0.6039 ms) and negative under independent delays (−0.1213 ms). See [all contrasts](probe_factorial/results/contrasts.csv) and [cell means](probe_factorial/results/mae.csv).

Each condition uses a separately fitted GRU. The interaction concerns access to measurements under a fixed training procedure. It cannot establish that the model knows when a state has changed. The added analyses reuse the original test observations and are exploratory. No new independent test sample was collected. Each interval concerns its own comparison. The mixture calculation holds within-state errors fixed, so the crossing is unsuitable as an online threshold.

## Verify the original short paper

Use Python 3.11 from the root of an extracted copy or clone. The first check takes the stored predictions as input and requires only NumPy. The second also reloads the trained models used in the supplementary analyses. Install the dependencies before going offline.

```sh
python -m pip install -r requirements.txt
python -B verify_paper.py
python -B verify_paper.py --models
```

Only run model-loading commands on a trusted copy. For a fresh evaluation of the main forecasting models, run `python -B reproduce.py replay`. It uses a new directory under `runs/`. Full retraining instructions follow below.

The section, table and figure numbers in this legacy guide refer to the original nine-page paper. The extended paper uses its own numbering. Match the longer paper by topic using both tables in this README.

| Short paper result | Starting point | Reproduction instructions |
| --- | --- | --- |
| Section 3 and Table 2. Six-class retrieval and classification | Reduced measurements with labels in separate evaluation files | [Supplementary semantic experiments](supplementary/README.md) |
| Sections 4–6 and Tables 3–4. Data, model and nine comparisons | 280 timing logs, arrays, training code and frozen models | [Selection](benchmark/selection.json), [implementation](benchmark/model.py), [comparison](benchmark/results/comparison.csv) |
| Section 7 and Figure 1. Identical GRU with probe inputs present or hidden | Post hoc 6,696-parameter GRU refit | [Matched input control](passive_match/README.md) |
| Tables 5–6. Original passive GRU and ablations | Frozen benchmark and perturbed replay | [Main evaluation](benchmark/score.py) |
| Section 8 and Figure 2. Learned weights near a switch | Irregular test series and three AC checkpoints | [Diagnostics and figure generation](diagnostics/README.md) |
| Sections 8–9. Substitution and recurring job templates | Aligned row-level predictions and generated template IDs | [Sensitivity analysis](sensitivity/README.md) |

The additional matched GRU, gate trajectory and overlap analyses are exploratory. The study evaluates performance under specified changes in the service. It does not establish an advantage on an independent intrusion dataset. Keep the original directory structure and the included `.gitattributes` so file hashes remain valid.

## Verify the main results

Use Python 3.11 from the repository root. The fast audit needs only NumPy. With NumPy already installed, run the second line alone.

```sh
python -m pip install numpy==1.26.4
python -B verify_results.py
```

Expected final line:

```text
PASS | 280 ledgers, 6,144 forecasts per method, 210 comparison rows
```

This read-only check reconstructs timings from the original request ledgers, checks SHA-256 records, verifies the decision-time inputs, and changes a target and future records to test that the inputs stay unchanged. It checks the comparator choice against the recorded development scores, then verifies seed averages, row alignment, library-level errors, subgroup results and paired intervals. It uses saved predictions and never loads a serialized model.

## Replay and retrain

For model execution use a fresh Python 3.11 environment. The original CPU package versions are pinned in [benchmark/requirements.txt](benchmark/requirements.txt). Keep Python assertions enabled. Docker, remote hosts, network traffic and GPUs are unnecessary. Only load model files from a trusted copy. The histogram tree checkpoint uses joblib, which can execute code during loading.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py replay
python -B reproduce.py train-ac
python -B reproduce.py train-all
```

Each command after installation is independent. Run just the level needed.

| Command | What it does |
| --- | --- |
| `replay` | Verifies the fresh ledgers, loads all 49 individual models, regenerates all 21 prediction columns, and checks them against the archive. |
| `train-ac` | Refits ActiveContext for seeds 7, 29 and 73 from the training data. Keeps the comparison weights fixed. Recomputes development selection, scores both schedules and reports the deviation from the archive. |
| `train-all` | Refits all 17 learned methods including the old, unaugmented controls. Adds four deterministic or perturbed comparisons at scoring time. This is the slowest option. |

The runner creates a new folder under `runs/` for each mode. To repeat a run, supply a new path such as `--out runs/second-replay`. It refuses to overwrite a previous run or write inside the archive. Inside that copy, see `results/comparison.csv` for the new scores. Running individual historical scripts directly in `benchmark/` can overwrite saved files.

**Release checks.** The fast audit and all-model checkpoint replay passed on Python 3.11.8 with CPU PyTorch 2.5.1. Replay matched every archived prediction. A full three-seed refit of ActiveContext also reproduced both schedules exactly, with best epochs 15, 9 and 13 in seed order. A separate run of all 17 learned methods refitted 49 individual models. All 21 prediction columns on both schedules exactly matched the archive. A further three history-only GRU seeds for the post hoc comparison are documented separately. The [refit check](refit_check.json) records the numerical comparisons. All refits start from stored measurements. A fresh collection will vary with system load. Floating-point results can vary across platforms.

## What was measured

The generator creates document libraries, user tasks and controlled waiting processes. A client and a local server execute the generated tasks over TLS 1.3 through anonymous pipes. The waiting regimes are set by the experiment. Elapsed times are measured at the client using a monotonic clock. There is no physical route, TCP path or public traffic trace in this benchmark. Library templates can recur across experiments.

Each round starts with two test reads in randomized order. The first ordinary user request starts after both reads finish. For the first request in each session, the ledger stores send and receive times in nanoseconds. We use `(rx - tx) / 1,000,000` as the application response duration.

| Channel | Meaning | At the forecast deadline |
| --- | --- | --- |
| P | Measured time of an ordinary user request | The previous 16 values are available. The current value is the target. |
| A | Fixed read on the candidate reference process | The previous 16 values and the current value are available. |
| X | Independent control read | Used for training augmentation and the wrong-probe control only. |

A shared probe samples an earlier state of the user's waiting process. The state can change again before the user request. In independent periods the probe follows a separate process. Both conditions produce genuine timings. Their labels, switch times, IDs and timestamps are excluded from model inputs.

### Data partition

| Partition | Independent document libraries | Examples | Source |
| --- | ---: | ---: | --- |
| Fit | 40 | 17,664 original windows | All 24 libraries in `train` and the first 16 in `switch` |
| Development | 8 | 1,536 | Remaining eight `switch` libraries, two switching arms |
| Test | 16 | 3,072 per schedule | New executions, two initial directions per library and schedule |

Each test series contains 112 rounds. The first 16 supply history. Rounds 16 through 111 give 96 forecasts per series. The standard schedule switches once at round 64. The primary irregular schedule switches three times, with one switch selected in each range 30–43, 52–68 and 80–98. The two schedules use the **same 16 libraries**. They are reported separately. The 64 test series contain 33,628 requests across 21,504 TLS sessions.

Training augmentation substitutes the measured independent control for the active read in alternating stretches of training sequences. Four switching probabilities produce 160 additional series and 15,360 overlapping windows, for 33,024 total training windows. These windows provide no extra independent libraries. No test observations enter fitting, early stopping or comparator selection.

## How the forecast is made

The original [model code](benchmark/model.py) builds ten features per historical pair and seven current features. A 24-unit GRU encodes the history. A query derived from the latest state and current features assigns weights to past states, with a fixed recency bias. A head reads that weighted history, the last GRU state and the current features. It outputs two bounded adjustments and a mixing weight.

```text
history estimate = P[t-1] + 2 tanh(z0)
probe estimate   = A[t]   + 2 tanh(z1)
w                = sigmoid(z2)
prediction       = max(0.001, (1-w) × history estimate + w × probe estimate)
```

Both estimates use the same joint features. The first estimate is anchored at the prior user time and can still depend on probe information. The model has 6,523 trainable parameters. The loss adds 0.20 times a binary cross-entropy term to MAE. The soft training target for the gate is the sigmoid of the difference between the two raw absolute errors, divided by 0.4 ms. A higher target means the current probe was closer. The gate is a learned blending weight. It does not directly estimate the probability of sharing a waiting process.

Neural models use AdamW, learning rate 0.004, weight decay 0.0005, batch size 512, gradient norm limit 1.5, up to 32 epochs and six-epoch development patience. Predictions are averaged over three seeds. XGBoost also uses three seeds. HistGB is a single histogram gradient boosting model.

## Main results and failure cases

Lower MAE is better. The last two rows focus on the first four requests after a change in the irregular schedule.

| Schedule or subset | Targets | ActiveContext | Transformer | PassiveGRU |
| --- | ---: | ---: | ---: | ---: |
| Irregular, overall | 3,072 | 1.5772 | 1.6104 | 1.8886 |
| Standard, overall | 3,072 | 1.5523 | 1.5756 | 1.9103 |
| Irregular, shared | 1,536 | 1.1292 | 1.1724 | 1.8905 |
| Irregular, independent | 1,536 | 2.0253 | 2.0484 | 1.8866 |
| Irregular, just disconnected | 192 | 2.4107 | 2.4126 | 1.8934 |
| Irregular, just reconnected | 192 | 1.5456 | 1.4730 | 1.7931 |

The selected Transformer had the lowest development MAE among nine general comparators. The GRU had the lowest irregular-test MAE in that group (1.6069 ms). The primary paired difference, Transformer minus ActiveContext, was **0.03316 ms** with a 95% interval of **[0.01707, 0.04900]**. ActiveContext won in 12 of 16 libraries. The standard-schedule difference was 0.02330 ms, interval [0.00725, 0.04094]. These findings are specific to these implementations, settings and workloads.

The probe helped most during shared periods. It hurt relative to PassiveGRU immediately after disconnection. PassiveGRU used the earlier, unaugmented training set, so that comparison changes more than the input channel. The attention-free LastState control reached 1.5797 ms on irregular data and 1.5415 ms on standard data. The experiment does not establish a separate advantage for attention. ActiveContext also had a higher irregular 95th-percentile absolute error than the Transformer (7.0621 vs 6.9845 ms).

### Reading the comparisons

- **Nine general models** include MLP, GRU, LSTM, TCN, Transformer, PatchEncoder, XGB, HistGB and JointGRU. The first eight use the same relation features as ActiveContext. JointGRU uses a simpler encoding of the same observations. PatchEncoder groups four rounds per patch.
- **Eight model variants** include AC, Original (before augmentation), PassiveGRU (user history only), LastState (attention readout removed), Shallow (one historical step plus differences), ResidualMAE (one residual output), Global (one shared mixing weight) and DynamicMAE (no auxiliary gate loss).
- **Four further controls** use the last user time (Last), current active time (Probe), frozen AC with its active history rotated by eight positions (Roll), and frozen AC with X in place of the current probe (Wrong).

The unit of analysis is a document library. For each method, average absolute errors within a library and then average across the 16 libraries. A positive `delta` means that the comparator's MAE exceeds AC's. The paired percentile intervals resample complete libraries 20,000 times with seed 121403. The adjusted intervals apply Bonferroni quantiles to nine general-model comparisons within each segment. They do not adjust across all exploratory subgroups. The original comparison plan and selection hashes were recorded locally before scoring. There was no external preregistration or independent blind evaluation. Host load was not isolated.

## Where to find the evidence

| Path | Contents |
| --- | --- |
| [benchmark/PLAN_ZH.md](benchmark/PLAN_ZH.md) and [selection.json](benchmark/selection.json) | Original Chinese comparison plan, validation selection, and locked file hashes. The English protocol is summarized above. |
| [training_ledgers](training_ledgers/) and [benchmark/data](benchmark/data/) | 216 training/development ledgers, their original seals, and the two measured arrays. The seals also reference auxiliary historical files outside this release. Only the ledger digests are required here. |
| [benchmark/fresh](benchmark/fresh/) | Generator, task templates, 64 test ledgers, audit truth, collection records and aligned arrays. The historical overlap summary also includes older experiments outside this package. |
| [benchmark/models](benchmark/models/) | Checkpoints and training curves. |
| [benchmark/results/comparison.csv](benchmark/results/comparison.csv) | Every comparison by schedule and subgroup. The same folder includes per-library and per-seed tables, compressed predictions and outcomes in matching row order. |
| [benchmark/score.py](benchmark/score.py) and [benchmark/views.py](benchmark/views.py) | Decision-time alignment, perturbation controls, evaluation and training augmentation. |

To repeat the timing collection separately, create a **new** working directory containing copies of `benchmark/fresh/original/`, `collect.py`, `audit.py` and `extract.py` from `benchmark/fresh/`. In that directory run `python -B collect.py`, then `python -B audit.py`, then `python -B extract.py`. This creates new timings that depend on machine load. Use the preserved ledgers for numerical reproduction. The older `benchmark/data.py` extraction entry point expects the original development workspace. The standalone verification script above reconstructs and checks those arrays directly from the included ledgers.

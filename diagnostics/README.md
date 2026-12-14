# When sharing ends or resumes

From the repository root, run `python -B diagnostics/gate.py` in the benchmark environment. It checks all 3,072 archived irregular forecasts and 26 averaged triples in `event_means.csv`. Using `--write` explicitly recreates the summary.

The calculation uses only the three trained ActiveContext checkpoints and the preserved measurements. The first operation is to run each checkpoint without revealing any event labels. We average each model's corrected forecast, and separately average their gate values. The gate is a mixing weight. It is neither an estimated probability of a network change nor a measure of detection accuracy.

After predictions are frozen we align the records to the known change indices. Round 0 is the first prediction under the new regime. The 16 document libraries, two starting directions and three changes provide 48 events of each type. Each offset from −4 through +8 receives one value per event. The events are observations within repeated series, not 48 independent study sites. The trajectory is descriptive and exploratory.

The source data for the paper figures are `passive_match/results/comparison.csv` (Figure 1) and `diagnostics/event_means.csv` (Figure 2). To draw vector PDFs in a new output directory, install the optional dependency with `python -m pip install reportlab==4.4.9` and run `python -B diagnostics/figures.py` from the repository root. The default output is `runs/figures`. Fonts can differ from the printed paper.

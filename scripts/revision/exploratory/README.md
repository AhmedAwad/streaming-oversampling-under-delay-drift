# Exploratory scripts (not behind any number in the paper)

Kept for the record. They use the windowed G-mean of the earlier scripts or were intermediate checks.

| Script | What it was for |
|---|---|
| `analyze_delay_revision.py` | Windowed delay metrics per run (V1 protocol with seeds). |
| `aggregate.py` | Seed, cell and group aggregation with Friedman / Nemenyi tests on those metrics (needs `statsmodels`). |
| `regime_analysis.py` | First look at gains per stream regime on the original six real datasets; matched-base check on synthetic streams. |
| `synthetic_recompute.py` | V1's synthetic tables recomputed on the revision data, to see which V1 statements still hold. |

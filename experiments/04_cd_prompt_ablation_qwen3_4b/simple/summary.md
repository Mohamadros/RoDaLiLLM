# Experiment summary: simple

- Data: `data/processed/cddb_pairs.csv`  (sample seed 42; 40 pairs, 20 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `cd`  - prompt: `simple`
- Started (UTC): 2026-12-08T08:53:37+00:00

## Baseline (original pairs)

```
n=40  P=1.000  R=0.750  F1=0.857  Acc=0.875  TP=15 FP=0 TN=20 FN=5  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| typo             |       1 |        19 |                   14 |       9 |       0.643 |        0.737 |                 0 |            0 |
| word_shuffle     |       1 |         8 |                    6 |       2 |       0.333 |        0.500 |                 0 |            0 |
| drop_description |       1 |        20 |                   15 |       2 |       0.133 |        0.150 |                 0 |            0 |
| case_noise       |       1 |        19 |                   14 |       0 |       0.000 |        0.263 |                 0 |            0 |
| neg_shared_noise |       0 |        20 |                   20 |       0 |       0.000 |        0.000 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (20 cases) - fill in and report.

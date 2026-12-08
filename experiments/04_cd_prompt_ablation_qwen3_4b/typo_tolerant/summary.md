# Experiment summary: typo_tolerant

- Data: `data/processed/cddb_pairs.csv`  (sample seed 42; 40 pairs, 20 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `cd`  - prompt: `typo_tolerant`
- Started (UTC): 2026-12-08T08:55:44+00:00

## Baseline (original pairs)

```
n=40  P=1.000  R=0.950  F1=0.974  Acc=0.975  TP=19 FP=0 TN=20 FN=1  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| typo             |       1 |        19 |                   18 |       1 |       0.056 |        0.053 |                 0 |            0 |
| case_noise       |       1 |        19 |                   18 |       0 |       0.000 |        0.053 |                 0 |            0 |
| drop_description |       1 |        20 |                   19 |       0 |       0.000 |        0.000 |                 0 |            0 |
| word_shuffle     |       1 |         8 |                    8 |       0 |       0.000 |        0.000 |                 0 |            0 |
| neg_shared_noise |       0 |        20 |                   20 |       0 |       0.000 |        0.000 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (20 cases) - fill in and report.

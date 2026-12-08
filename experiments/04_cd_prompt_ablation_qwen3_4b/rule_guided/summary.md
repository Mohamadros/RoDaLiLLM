# Experiment summary: rule_guided

- Data: `data/processed/cddb_pairs.csv`  (sample seed 42; 40 pairs, 20 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `cd`  - prompt: `rule_guided`
- Started (UTC): 2026-12-08T08:54:59+00:00

## Baseline (original pairs)

```
n=40  P=1.000  R=0.650  F1=0.788  Acc=0.825  TP=13 FP=0 TN=20 FN=7  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| typo             |       1 |        19 |                   12 |       5 |       0.417 |        0.632 |                 0 |            0 |
| drop_description |       1 |        20 |                   13 |       4 |       0.308 |        0.300 |                 0 |            0 |
| word_shuffle     |       1 |         8 |                    5 |       1 |       0.200 |        0.500 |                 0 |            0 |
| case_noise       |       1 |        19 |                   12 |       0 |       0.000 |        0.211 |                 0 |            0 |
| neg_shared_noise |       0 |        20 |                   20 |       0 |       0.000 |        0.000 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (20 cases) - fill in and report.

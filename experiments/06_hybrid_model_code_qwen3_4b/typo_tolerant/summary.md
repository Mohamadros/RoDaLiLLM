# Experiment summary: typo_tolerant

- Data: `data/sample/model_code_pairs.csv`  (sample seed 42; 30 pairs, 15 matches)
- Backend / model: `hybrid` / `hybrid+qwen3-4b-nothink`  - domain: `product`  - prompt: `typo_tolerant`
- Started (UTC): 2026-12-18T10:22:33+00:00

## Baseline (original pairs)

```
n=30  P=1.000  R=1.000  F1=1.000  Acc=1.000  TP=15 FP=0 TN=15 FN=0  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| code_format      |       1 |        15 |                   15 |       0 |       0.000 |        0.000 |                 0 |            0 |
| code_letter_typo |       1 |        15 |                   15 |       0 |       0.000 |        0.000 |                 0 |            0 |
| code_swap        |       1 |        14 |                   14 |       0 |       0.000 |        0.000 |                 0 |            0 |
| typo             |       1 |        15 |                   15 |       0 |       0.000 |        0.000 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (20 cases) - fill in and report.

# Experiment summary: typo_tolerant

- Data: `data/sample/model_code_pairs.csv`  (sample seed 42; 30 pairs, 15 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `product`  - prompt: `typo_tolerant`
- Started (UTC): 2026-12-08T09:04:57+00:00

## Baseline (original pairs)

```
n=30  P=0.577  R=1.000  F1=0.732  Acc=0.633  TP=15 FP=11 TN=4 FN=0  invalid=0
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

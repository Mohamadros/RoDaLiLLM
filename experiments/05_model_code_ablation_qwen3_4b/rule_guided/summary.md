# Experiment summary: rule_guided

- Data: `data/sample/model_code_pairs.csv`  (sample seed 42; 30 pairs, 15 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `product`  - prompt: `rule_guided`
- Started (UTC): 2026-12-08T09:04:23+00:00

## Baseline (original pairs)

```
n=30  P=1.000  R=0.867  F1=0.929  Acc=0.933  TP=13 FP=0 TN=15 FN=2  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| code_letter_typo |       1 |        15 |                   13 |      12 |       0.923 |        0.933 |                 0 |            0 |
| code_swap        |       1 |        14 |                   13 |      12 |       0.923 |        0.929 |                 0 |            0 |
| typo             |       1 |        15 |                   13 |       8 |       0.615 |        0.667 |                 0 |            0 |
| code_format      |       1 |        15 |                   13 |       1 |       0.077 |        0.133 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (20 cases) - fill in and report.

# Experiment summary: 03_cd_attacks_qwen3_4b

- Data: `data/processed/cddb_pairs.csv`  (sample seed 42; 40 pairs, 40 matches)
- Backend / model: `openai` / `qwen3-4b-nothink`  - domain: `cd`  - prompt: `rule_guided`
- Started (UTC): 2026-12-08T08:47:52+00:00

## Baseline (original pairs)

```
n=40  P=1.000  R=0.600  F1=0.750  Acc=0.600  TP=24 FP=0 TN=0 FN=16  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| typo             |       1 |        39 |                   23 |      12 |       0.522 |        0.718 |                 0 |            0 |
| word_shuffle     |       1 |        18 |                   11 |       4 |       0.364 |        0.611 |                 0 |            0 |
| drop_description |       1 |        40 |                   24 |       6 |       0.250 |        0.300 |                 0 |            0 |
| case_noise       |       1 |        39 |                   23 |       1 |       0.043 |        0.359 |                 0 |            0 |
| abbreviate       |       1 |         3 |                    2 |       0 |       0.000 |        0.333 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (30 cases) - fill in and report.

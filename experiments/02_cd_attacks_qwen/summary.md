# Experiment summary: 02_cd_attacks_qwen

- Data: `data/processed/cddb_pairs.csv`  (sample seed 42; 40 pairs, 40 matches)
- Backend / model: `openai` / `qwen3-30b-a3b-instruct-2507`  - domain: `cd`  - prompt: `rule_guided`
- Started (UTC): 2026-11-18T11:43:15+00:00

## Baseline (original pairs)

```
n=40  P=1.000  R=0.525  F1=0.689  Acc=0.525  TP=21 FP=0 TN=0 FN=19  invalid=0
```

## Attacks per transformation

flip_rate = share of originally-correct decisions that became wrong.

| transform        |   label |   n_valid |   n_baseline_correct |   flips |   flip_rate |   error_rate |   invalid_answers |   n_rejected |
|:-----------------|--------:|----------:|---------------------:|--------:|------------:|-------------:|------------------:|-------------:|
| typo             |       1 |        39 |                   20 |      18 |       0.900 |        0.949 |                 0 |            0 |
| drop_description |       1 |        40 |                   21 |      16 |       0.762 |        0.700 |                 0 |            0 |
| word_shuffle     |       1 |        18 |                   10 |       7 |       0.700 |        0.833 |                 0 |            0 |
| abbreviate       |       1 |         3 |                    3 |       1 |       0.333 |        0.333 |                 0 |            0 |
| case_noise       |       1 |        39 |                   21 |       3 |       0.143 |        0.538 |                 0 |            0 |

Manual audit sample: `audit_sample.csv` (30 cases) - fill in and report.

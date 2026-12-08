# Prompt Ablation Summary: 04_cd_prompt_ablation_qwen3_4b

- Data: `data/processed/cddb_pairs.csv` (domain: `cd`, seed: 42)
- Backend: `openai` | Prompts: `simple, rule_guided, typo_tolerant, few_shot`

## 1. Baseline Performance Across Prompts

| prompt        |   n |   precision |   recall |    f1 |   tp |   fp |   tn |   fn |   invalid |
|:--------------|----:|------------:|---------:|------:|-----:|-----:|-----:|-----:|----------:|
| simple        |  40 |       1.000 |    0.750 | 0.857 |   15 |    0 |   20 |    5 |         0 |
| rule_guided   |  40 |       1.000 |    0.650 | 0.788 |   13 |    0 |   20 |    7 |         0 |
| typo_tolerant |  40 |       1.000 |    0.950 | 0.974 |   19 |    0 |   20 |    1 |         0 |
| few_shot      |  40 |       1.000 |    0.900 | 0.947 |   18 |    0 |   20 |    2 |         0 |

## 2. Flip Rate Matrix (Transform × Prompt)

- `SYSTEMATIC_WEAKNESS`: flip rate ≥ 0.25 across **all** tested prompts (persists even with typo-tolerant / few-shot guidance).
- `PROMPT_SENSITIVE`: flip rate varies by ≥ 0.20 depending on prompt wording.
- `ROBUST`: low flip rate across prompts.

| transform        |   label |   simple |   rule_guided |   typo_tolerant |   few_shot |   min_flip |   max_flip |   spread | diagnosis        |
|:-----------------|--------:|---------:|--------------:|----------------:|-----------:|-----------:|-----------:|---------:|:-----------------|
| typo             |       1 |    0.643 |         0.417 |           0.056 |      0.059 |      0.056 |      0.643 |    0.587 | PROMPT_SENSITIVE |
| word_shuffle     |       1 |    0.333 |         0.200 |           0.000 |      0.000 |      0.000 |      0.333 |    0.333 | PROMPT_SENSITIVE |
| drop_description |       1 |    0.133 |         0.308 |           0.000 |      0.056 |      0.000 |      0.308 |    0.308 | PROMPT_SENSITIVE |
| case_noise       |       1 |    0.000 |         0.000 |           0.000 |      0.000 |      0.000 |      0.000 |    0.000 | ROBUST           |
| neg_shared_noise |       0 |    0.000 |         0.000 |           0.000 |      0.000 |      0.000 |      0.000 |    0.000 | ROBUST           |

# Prompt Ablation & Edit-Distance Comparison: 05_model_code_ablation_qwen3_4b

- Data: `data/sample/model_code_pairs.csv` (domain: `product`, seed: 42)
- Backend: `openai` | Prompts: `simple, rule_guided, typo_tolerant, few_shot` | Edit-distance baseline: `True`

## 1. Baseline Performance Across Prompts & Edit-Distance Matcher

| matcher       |   n |   precision |   recall |    f1 |   tp |   fp |   tn |   fn |   invalid |
|:--------------|----:|------------:|---------:|------:|-----:|-----:|-----:|-----:|----------:|
| simple        |  30 |       0.833 |    1.000 | 0.909 |   15 |    3 |   12 |    0 |         0 |
| rule_guided   |  30 |       1.000 |    0.867 | 0.929 |   13 |    0 |   15 |    2 |         0 |
| typo_tolerant |  30 |       0.577 |    1.000 | 0.732 |   15 |   11 |    4 |    0 |         0 |
| few_shot      |  30 |       1.000 |    1.000 | 1.000 |   15 |    0 |   15 |    0 |         0 |
| edit_distance |  30 |       1.000 |    1.000 | 1.000 |   15 |    0 |   15 |    0 |         0 |

## 2. Flip Rate Matrix (Transform × Prompt vs. Edit Distance)

- `LLM_SYSTEMATIC_WEAKNESS`: LLM flip rate ≥ 0.25 across **all** prompts, while edit-distance flip rate ≤ 0.10.
- `SYSTEMATIC_WEAKNESS`: LLM flip rate ≥ 0.25 across all prompts.
- `PROMPT_SENSITIVE`: LLM flip rate varies by ≥ 0.20 depending on prompt wording.
- `ROBUST`: low flip rate across prompts.

| transform        |   label |   simple |   rule_guided |   typo_tolerant |   few_shot |   edit_distance |   llm_min_flip |   llm_max_flip |   llm_spread | diagnosis        |
|:-----------------|--------:|---------:|--------------:|----------------:|-----------:|----------------:|---------------:|---------------:|-------------:|:-----------------|
| code_letter_typo |       1 |    0.067 |         0.923 |           0.000 |      0.467 |           0.000 |          0.000 |          0.923 |        0.923 | PROMPT_SENSITIVE |
| code_swap        |       1 |    0.143 |         0.923 |           0.000 |      0.071 |           0.000 |          0.000 |          0.923 |        0.923 | PROMPT_SENSITIVE |
| typo             |       1 |    0.000 |         0.615 |           0.000 |      0.000 |           0.000 |          0.000 |          0.615 |        0.615 | PROMPT_SENSITIVE |
| code_format      |       1 |    0.000 |         0.077 |           0.000 |      0.000 |           0.000 |          0.000 |          0.077 |        0.077 | ROBUST           |

## 3. LLM-Only Failures (Edit Distance Correct, LLM Flipped)

- Total cases where edit distance stayed correct but ≥1 LLM prompt flipped: **34**
- Cases where edit distance stayed correct and **ALL 4 LLM prompts flipped**: **0**
- Full list exported to `llm_only_failures.csv`.

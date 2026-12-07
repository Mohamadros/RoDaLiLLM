# Milestone 1 (18.11.2026): Attacker C – LLM Matching

*Fill in only with numbers from your own runs (`experiments/*/summary.md`).*

## 1. Question
How robust is an LLM-based product matcher against realistic, label-preserving
textual transformations?

## 2. Setup
- Dataset / split: …  (file, corner-case ratio, seen/unseen, language)
- Sample: … matches, … non-matches, seed …
- Model: … (snapshot, date of runs), API defaults / temperature …
- Prompts: `simple`, `rule_guided` (text in `config.json`)
- Fields given to the LLM: brand, name, description (truncated to … chars), price

## 3. Baseline
| Prompt | P | R | F1 | FP | FN | invalid answers |
|---|---|---|---|---|---|---|
| simple | | | | | | |
| rule_guided | | | | | | |

Observed error types (examples from `baseline.csv`): …

## 4. Attacks
| Transformation | applies to | n valid | flip rate | notes |
|---|---|---|---|---|
| | | | | |

Manual audit: … of … sampled attacks kept the correct label; … judged realistic.

## 5. Findings
- …

## 6. Problems and limitations
- Sample size / run-to-run variance …
- Validators are heuristic …
- Possible training-data contamination (offers were public online) …

## 7. Proposal for the next iteration
- …

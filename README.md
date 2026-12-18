# RoDaLi – Attacker C: Robustness of LLM-based Entity Matching

Prototype for the RoDaLi seminar (Philipps-Universität Marburg, WiSe 2026/27).
It evaluates an LLM as a product matcher on labelled record pairs, generates realistic
**label-preserving** transformations of those pairs, and measures how often the
transformations flip a correct decision into a wrong one.

**Research question:** How do realistic textual transformations affect the robustness of
LLMs in product entity matching?

## Pipeline

```
labelled pairs ──► LLM matcher (baseline) ──► metrics on originals
      │
      └──► transformations ──► validation ──► LLM matcher ──► flip rate per transformation
                               (label still correct?)          + manual audit sample
```

| Module | Purpose |
|---|---|
| `src/prepare_data.py` | Automated dataset preparation (`hpi_tsv`, `two_table`, `pair_table`) + `dataset_card.json` + shareable `attacked_pairs.csv` & `CATALOG.md` |
| `src/load_data.py` | Loads pair files (CSV/JSON/JSONL/PKL, gzipped too), auto-detects `title_left`/`title_right` etc., stratified sampling |
| `src/llm_matcher.py` | Prompts (`simple`, `rule_guided`, `typo_tolerant`, `few_shot`, `cot`), OpenAI-compatible API client, YES/NO parsing, response cache |
| `src/edit_distance_matcher.py` | Classic Levenshtein + numeric-conflict baseline (`--backend edit_distance`) for isolating LLM-specific failures |
| `src/hybrid_matcher.py` | Hybrid defense (`--backend hybrid`): augments LLM prompts with exact character-level model-code & numeric checks |
| `src/transformations.py` | Positive edits (including model-code typos: `code_letter_typo`, `code_swap`, `code_format`) and negative edits; validators |
| `src/attack_generator.py` | Applies single transformations and k-wise combinations with fixed seeds |
| `src/evaluate.py` | Precision/recall/F1 for the match class, flip rate, error rate |
| `src/run_experiment.py` | CLI that runs baseline + attacks for one prompt/backend |
| `src/prompt_ablation.py` | Runs multiple prompts side-by-side + edit-distance baseline, builds `flip_rate_matrix.csv` and `llm_only_failures.csv` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # defaults to local Ollama + Hugging Face Qwen3-4B (never commit .env)
python -m pytest -q         # offline tests
```

### Local small open model (recommended: Ollama + Hugging Face)

Install [Ollama](https://ollama.com/) (`brew install ollama` on macOS), start it (`brew services start ollama` or `ollama serve`), pull the small Hugging Face model, and create the fast non-thinking wrapper (0 extra disk space):

```bash
ollama pull hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
ollama create qwen3-4b-nothink -f Modelfile.qwen3-4b-nothink
```

Any other OpenAI-compatible endpoint also works (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env`, or pass `--env-file <path>`).

## 1. Get the data

### Option A: HPI freeDB CD dataset (music CDs)

From <https://hpi.de/naumann/projects/repeatability/datasets/cd-datasets.html>, under
"freeDB sample (9,763 CDs)", download these three files into `data/raw/cddb/`:
`cddb.tsv` (records, not the normalized `mdedup` version), `cddb_DPL.tsv` (300 duplicate
pairs) and `cddb_NDPL.tsv` (3,000 non-duplicate pairs). Then convert and inspect:

```bash
python -m src.prepare_cddb --raw data/raw/cddb --out data/processed/cddb_pairs.csv
python -m src.load_data data/processed/cddb_pairs.csv
```

Add `--domain cd` to every `run_experiment` command so the prompt talks about CDs
(Artist/Title/Details) instead of products. Example:

```bash
python -m src.run_experiment --data data/processed/cddb_pairs.csv --domain cd \
       --n-pos 100 --n-neg 100 --dry-run
```

(The "Company Names" dataset on the same HPI page is for splitting company names into
parts. It has no duplicate labels, so it cannot be used here.)

### Option B: Billiger.de Products (product offers)

Download the Billiger.de Products benchmark from
<https://github.com/wbsg-uni-mannheim/billiger-de-products> (or the dataset the seminar
agrees on) into `data/raw/`. Then **inspect the file first**:

```bash
python -m src.load_data data/raw/<test-file>
```

This prints the columns and the detected mapping. If detection fails or picks the wrong
columns, pass a `column_map` to `load_pairs` (see docstring). Start with the German
**80 % corner-case, Seen** test set. It is the hardest one where the LLM still performs reasonably.

## 2. Check the cost, then run the baseline

```bash
python -m src.run_experiment --data data/raw/<test-file> --n-pos 100 --n-neg 100 --dry-run
python -m src.run_experiment --data data/raw/<test-file> --backend openai \
       --n-pos 100 --n-neg 100 --prompt rule_guided --skip-attacks \
       --out experiments/01_baseline_rule
```

Run `--prompt simple` as well to compare both prompts.

## 3. Run the attacks

```bash
python -m src.run_experiment --data data/raw/<test-file> --backend openai \
       --n-pos 100 --n-neg 100 --prompt rule_guided \
       --out experiments/02_attacks_rule
# later: --combos 2 (pairwise combinations), --variants 3 (more random variants)
```

Baseline answers come from the cache, so you pay for each unique request only once.

## Outputs (per run directory)

| File | Content |
|---|---|
| `config.json` | All settings, model, exact prompt text, timestamps |
| `baseline.csv` | Every original pair with label, prediction and raw answer |
| `attacks.csv` | Every attack: original + attacked records, transform, validity, baseline vs. attacked prediction, `flipped` |
| `attack_summary.csv` | Flip rate and error rate per transformation |
| `audit_sample.csv` | Random valid attacks for **manual checking** that the label still holds |
| `summary.md` | Human-readable summary for the report |

## Methodology notes (read before reporting numbers)

* **Metric:** P/R/F1 on the match class. The real test sets have about 1 match per 10–13
  non-matches, so accuracy is misleading. With `--n-pos/--n-neg` the sample is balanced,
  so precision is **not** comparable to the paper. Report which sampling you used.
* **Flip rate** is computed only over pairs the LLM got right originally, so it measures
  the effect of the transformation, not the baseline error.
* **Label preservation:** positive edits never add or change numbers and never alter
  digit tokens or short codes (sizes like `XL`). Negative edits must keep the
  distinguishing evidence. These checks are heuristics, so fill in `audit_sample.csv`
  by hand and report the share of valid cases.
* **Noise:** LLM answers vary between runs (the paper reports about 1–2 F1). Repeat key runs
  with a different `--cache` file before claiming small effects.
* **Dev/test:** design and tune transformations on one sample (e.g. `--seed 1`). Report
  final numbers on a different sample (`--seed 2`) or a different split.
* **Reverse-engineering caveat (from the kick-off):** a defender can simply undo
  rule-based obfuscation. Prefer transformations that occur in real listings.
* `--backend mock` is a string heuristic for offline testing only. **Never report its numbers.**

## Suggested iterations

1. **Milestone 18.11.:** baseline (both prompts) + single transformations on ~200 pairs.
2. Combinations (`--combos 2`), more variants, category-level analysis (clothing/furniture).
3. Adaptive attacker: a bandit choosing transformations by observed flip rate on a dev
   sample, compared with random choice at equal query budget on a held-out sample.
4. LLM-generated rewrites (a second LLM rewrites offers, then they are validated) and cross-model transfer.

## AI assistance

Parts of this code were drafted with an AI assistant (Claude). All code must be read,
understood and verified by the team, as required by the seminar.

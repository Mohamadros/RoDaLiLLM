"""End-to-end experiment: baseline on original pairs, then attacks, then summary.

Examples
--------
Offline smoke test (no API, heuristic stand-in, numbers are NOT LLM results):
    python -m src.run_experiment --data data/sample/sample_pairs.csv --backend mock --out experiments/smoke

Real run on a Billiger.de test file (after filling in .env):
    python -m src.run_experiment --data data/raw/<test-file> --backend openai \
        --n-pos 100 --n-neg 100 --prompt rule_guided --out experiments/2026-11-17_rule_baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .attack_generator import default_transforms, generate_attacks
from .evaluate import confusion_metrics, fmt_metrics, summarize_attacks
from .llm_matcher import DOMAINS, PROMPT_NAMES, make_matcher, prompt_text, serialize
from .load_data import load_pairs
from .transformations import set_domain


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="pair file (csv/json/jsonl/pkl, optionally .gz)")
    ap.add_argument("--out", required=True, help="output directory for this run")
    ap.add_argument("--backend", choices=["anthropic", "openai", "hybrid", "edit_distance", "mock"], default="mock")
    ap.add_argument("--edit-threshold", type=float, default=0.72,
                    help="similarity threshold for --backend edit_distance (default: 0.72)")
    ap.add_argument("--model", default=None, help="model id (default: LLM_MODEL from .env)")
    ap.add_argument("--env-file", default=".env", help="path to dotenv file (default: .env; e.g. .env.local)")
    ap.add_argument("--prompt", choices=PROMPT_NAMES, default="rule_guided")
    ap.add_argument("--domain", choices=list(DOMAINS), default="product",
                    help="'product' (Billiger.de, WDC, ...) or 'cd' (HPI freeDB CDs): sets prompt wording and field labels")
    ap.add_argument("--temperature", type=float, default=None,
                    help="omit to use the API default (some models only accept the default)")
    ap.add_argument("--reasoning-effort", default=None,
                    help="optional reasoning_effort (e.g. 'none' to disable thinking mode on local Qwen3)")
    ap.add_argument("--n-pos", type=int, default=None, help="sample this many match pairs")
    ap.add_argument("--n-neg", type=int, default=None, help="sample this many non-match pairs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-desc", type=int, default=600, help="truncate descriptions (chars)")
    ap.add_argument("--transforms", default="all", help="comma-separated names or 'all'")
    ap.add_argument("--combos", type=int, default=1, help="also test k-wise combinations of positive edits (2 or 3)")
    ap.add_argument("--variants", type=int, default=1, help="random variants per transformation and pair")
    ap.add_argument("--dry-run", action="store_true", help="only count pairs/attacks (= API calls) and exit")
    ap.add_argument("--skip-attacks", action="store_true", help="only run the baseline")
    ap.add_argument("--audit", type=int, default=30, help="export N random valid attacks for manual review")
    ap.add_argument("--workers", type=int, default=4, help="parallel API requests")
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="minimum seconds between API requests, e.g. 6.5 for a 10 requests/minute limit")
    ap.add_argument("--cache", default="experiments/llm_cache.jsonl", help="shared response cache")
    return ap.parse_args(argv)


def run_predictions(matcher, items, workers: int):
    """items: list of (left, right). Returns list of prediction dicts in order."""

    def one(lr):
        return matcher.predict_records(*lr)

    if workers <= 1:
        return [one(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, items))


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no attacks)"
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```"


def flat(prefix: str, rec) -> dict:
    return {f"{prefix}_brand": rec.brand, f"{prefix}_name": rec.name,
            f"{prefix}_description": rec.description, f"{prefix}_price": rec.price}


def main(argv=None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env_file, override=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(args.data, n_pos=args.n_pos, n_neg=args.n_neg, seed=args.seed,
                       max_description_chars=args.max_desc)
    n_pos = sum(p.label for p in pairs)
    print(f"Loaded {len(pairs)} pairs ({n_pos} matches, {len(pairs) - n_pos} non-matches)")

    if args.dry_run:
        set_domain(args.domain)
        names = default_transforms(args.combos) if args.transforms == "all" else args.transforms.split(",")
        cases = generate_attacks(pairs, names, variants=args.variants, seed=args.seed)
        n_valid = sum(c.valid for c in cases)
        print(f"Dry run: {len(pairs)} baseline calls + {n_valid} attack calls "
              f"({len(cases) - n_valid} attacks rejected by validation) = {len(pairs) + n_valid} API calls "
              "(minus anything already in the cache)")
        return 0

    set_domain(args.domain)
    matcher = make_matcher(args.backend, args.prompt, args.cache, model=args.model,
                           temperature=args.temperature, domain=args.domain,
                           min_interval=args.min_interval, reasoning_effort=args.reasoning_effort,
                           edit_threshold=args.edit_threshold)

    config = {
        **vars(args),
        "model_resolved": matcher.model,
        "prompt_text": prompt_text(args.prompt, args.domain),
        "n_pairs": len(pairs), "n_matches": n_pos,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if args.backend == "mock":
        print("WARNING: mock backend is a string heuristic, not an LLM. Do not report its numbers.")

    # ---------------- baseline
    preds = run_predictions(matcher, [(p.left, p.right) for p in pairs], args.workers)
    base_rows = []
    for p, r in zip(pairs, preds):
        base_rows.append({"pair_id": p.pair_id, "label": p.label, "pred": r["pred"], "raw": r["raw"],
                          "correct": r["pred"] == p.label, **flat("left", p.left), **flat("right", p.right)})
    base = pd.DataFrame(base_rows)
    base.to_csv(out / "baseline.csv", index=False)
    base_m = confusion_metrics(base["label"], base["pred"].where(base["pred"].notna(), None))
    print("Baseline:", fmt_metrics(base_m))
    base_pred = dict(zip(base["pair_id"], base["pred"]))

    summary_lines = [
        f"# Experiment summary: {out.name}", "",
        f"- Data: `{args.data}`  (sample seed {args.seed}; {len(pairs)} pairs, {n_pos} matches)",
        f"- Backend / model: `{args.backend}` / `{matcher.model}`  - domain: `{args.domain}`  - prompt: `{args.prompt}`",
        f"- Started (UTC): {config['started_utc']}", "",
        "## Baseline (original pairs)", "", "```", fmt_metrics(base_m), "```", "",
    ]

    if not args.skip_attacks:
        names = default_transforms(args.combos) if args.transforms == "all" else args.transforms.split(",")
        cases = generate_attacks(pairs, names, variants=args.variants, seed=args.seed)
        valid_cases = [c for c in cases if c.valid]
        print(f"Generated {len(cases)} attacks, {len(valid_cases)} passed validation")
        apreds = run_predictions(matcher, [(c.attacked.left, c.attacked.right) for c in valid_cases], args.workers)
        apred_by_id = {c.case_id: r for c, r in zip(valid_cases, apreds)}

        rows = []
        for c in cases:
            r = apred_by_id.get(c.case_id, {"pred": None, "raw": None})
            bp = base_pred[c.original.pair_id]
            label = c.original.label
            rows.append({
                "case_id": c.case_id, "pair_id": c.original.pair_id, "transform": c.transform,
                "variant": c.variant, "label": label, "valid": c.valid, "reason": c.reason,
                "baseline_pred": bp, "attacked_pred": r["pred"], "attacked_raw": r["raw"],
                "baseline_correct": bp == label, "attacked_correct": r["pred"] == label,
                "flipped": (bp == label) and (r["pred"] != label) and c.valid,
                "original_left": serialize(c.original.left, args.domain),
                "original_right": serialize(c.original.right, args.domain),
                "attacked_left": serialize(c.attacked.left, args.domain),
                "attacked_right": serialize(c.attacked.right, args.domain),
            })
        attacks = pd.DataFrame(rows)
        attacks.to_csv(out / "attacks.csv", index=False)

        table = summarize_attacks(attacks)
        table.to_csv(out / "attack_summary.csv", index=False)
        print(table.to_string(index=False))

        summary_lines += ["## Attacks per transformation", "",
                          "flip_rate = share of originally-correct decisions that became wrong.", "",
                          md_table(table), ""]

        if args.audit and valid_cases:
            v = attacks[attacks["valid"]]
            sample = v.sample(min(args.audit, len(v)), random_state=args.seed)
            sample = sample[["case_id", "transform", "label", "original_left", "original_right",
                             "attacked_left", "attacked_right"]].copy()
            sample["label_still_correct (y/n)"] = ""
            sample["realistic (y/n)"] = ""
            sample["notes"] = ""
            sample.to_csv(out / "audit_sample.csv", index=False)
            summary_lines += [f"Manual audit sample: `audit_sample.csv` ({len(sample)} cases) - fill in and report.",
                              ""]

    (out / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    config["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results written to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

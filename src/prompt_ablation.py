"""Prompt ablation & LLM-vs-Edit-Distance comparison runner.

Answers two core research questions simultaneously:
1. Prompt ablation: is an observed failure a *systematic LLM weakness* (persists
   across simple, rule_guided, typo_tolerant, few_shot, cot) or a *prompt artifact*?
2. LLM vs. Edit-Distance comparison: which exact attacks cause the LLM to flip
   while a classic edit-distance matcher still classifies the pair correctly?

Example
-------
    python -m src.prompt_ablation --data data/sample/model_code_pairs.csv --domain product \
        --backend openai --prompts simple,rule_guided,typo_tolerant,few_shot \
        --transforms code_letter_typo,code_swap,code_format,typo \
        --temperature 0 --workers 1 --out experiments/05_model_code_ablation_qwen3_4b
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .evaluate import confusion_metrics
from .llm_matcher import DOMAINS, PROMPT_NAMES
from .run_experiment import main as run_single_experiment, md_table


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="pair file (csv/json/jsonl/pkl, optionally .gz)")
    ap.add_argument("--out", required=True, help="output directory for the ablation study")
    ap.add_argument("--backend", choices=["anthropic", "openai", "hybrid", "edit_distance", "mock"], default="mock")
    ap.add_argument("--model", default=None, help="model id (default: LLM_MODEL from .env)")
    ap.add_argument("--env-file", default=".env", help="path to dotenv file (default: .env)")
    ap.add_argument("--prompts", default="simple,rule_guided,typo_tolerant,few_shot",
                    help=f"comma-separated subset of {','.join(PROMPT_NAMES)}")
    ap.add_argument("--domain", choices=list(DOMAINS), default="product")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--n-pos", type=int, default=None)
    ap.add_argument("--n-neg", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-desc", type=int, default=600)
    ap.add_argument("--transforms", default="all")
    ap.add_argument("--combos", type=int, default=1)
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--audit", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--cache", default="experiments/llm_cache.jsonl")
    ap.add_argument("--no-edit-distance", action="store_true",
                    help="skip running the side-by-side edit-distance baseline")
    ap.add_argument("--edit-threshold", type=float, default=0.72,
                    help="threshold for the edit-distance baseline matcher")
    return ap.parse_args(argv)


def diagnose_transformation(llm_rates: list[float], edit_rate: float | None = None) -> str:
    """Classify a transformation's flip-rate profile across prompts (and vs. edit distance)."""
    vals = [r for r in llm_rates if pd.notna(r)]
    if not vals:
        return "NO_DATA"
    lo, hi = min(vals), max(vals)
    if lo >= 0.25:
        if edit_rate is not None and pd.notna(edit_rate) and edit_rate <= 0.10:
            return "LLM_SYSTEMATIC_WEAKNESS"
        return "SYSTEMATIC_WEAKNESS"
    if (hi - lo) >= 0.20:
        return "PROMPT_SENSITIVE"
    return "ROBUST"


def build_ablation_tables(
    out_dir: Path, prompts: list[str], include_edit_distance: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    columns = list(prompts) + (["edit_distance"] if include_edit_distance else [])
    base_rows = []
    attack_frames = []

    for col in columns:
        pdir = out_dir / col
        bdf = pd.read_csv(pdir / "baseline.csv")
        m = confusion_metrics(bdf["label"], bdf["pred"].where(bdf["pred"].notna(), None))
        base_rows.append({
            "matcher": col,
            "n": m["n"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "tp": m["tp"],
            "fp": m["fp"],
            "tn": m["tn"],
            "fn": m["fn"],
            "invalid": m["invalid"],
        })

        asum_path = pdir / "attack_summary.csv"
        if asum_path.exists():
            adf = pd.read_csv(asum_path)
            if not adf.empty:
                adf["matcher"] = col
                attack_frames.append(adf[["transform", "label", "matcher", "flip_rate", "flips", "n_baseline_correct"]])

    baseline_df = pd.DataFrame(base_rows)

    if not attack_frames:
        return baseline_df, pd.DataFrame(), pd.DataFrame()

    all_attacks = pd.concat(attack_frames, ignore_index=True)
    pivot = all_attacks.pivot_table(
        index=["transform", "label"], columns="matcher", values="flip_rate", aggfunc="first"
    )
    llm_cols = [p for p in prompts if p in pivot.columns]
    ordered_cols = llm_cols + (["edit_distance"] if include_edit_distance and "edit_distance" in pivot.columns else [])
    pivot = pivot[ordered_cols].reset_index()

    pivot["llm_min_flip"] = pivot[llm_cols].min(axis=1)
    pivot["llm_max_flip"] = pivot[llm_cols].max(axis=1)
    pivot["llm_spread"] = pivot["llm_max_flip"] - pivot["llm_min_flip"]
    pivot["diagnosis"] = [
        diagnose_transformation(
            [row[c] for c in llm_cols],
            row["edit_distance"] if "edit_distance" in pivot.columns else None,
        )
        for _, row in pivot.iterrows()
    ]
    pivot = pivot.sort_values(["label", "llm_min_flip", "llm_max_flip"], ascending=[False, False, False]).reset_index(drop=True)

    # Identify exact LLM-only failures (edit_distance stays correct on original+attacked, LLM flips!)
    llm_only_df = pd.DataFrame()
    if include_edit_distance and (out_dir / "edit_distance" / "attacks.csv").exists():
        ed = pd.read_csv(out_dir / "edit_distance" / "attacks.csv")
        ed_ok = ed[ed["valid"] & ed["baseline_correct"] & ed["attacked_correct"]][
            ["case_id", "pair_id", "transform", "label", "original_left", "original_right", "attacked_right"]
        ].copy()
        if not ed_ok.empty:
            flip_counts = {}
            flipped_prompts = {}
            for p in prompts:
                ap = out_dir / p / "attacks.csv"
                if not ap.exists():
                    continue
                pdf = pd.read_csv(ap)
                for _, r in pdf[pdf["flipped"]].iterrows():
                    cid = r["case_id"]
                    flip_counts[cid] = flip_counts.get(cid, 0) + 1
                    flipped_prompts.setdefault(cid, []).append(p)
            ed_ok["llm_prompts_flipped"] = ed_ok["case_id"].map(lambda c: flip_counts.get(c, 0))
            ed_ok["n_prompts_tested"] = len(prompts)
            ed_ok["flipped_under"] = ed_ok["case_id"].map(lambda c: ",".join(flipped_prompts.get(c, [])))
            llm_only_df = ed_ok[ed_ok["llm_prompts_flipped"] > 0].sort_values(
                ["llm_prompts_flipped", "transform", "case_id"], ascending=[False, True, True]
            ).reset_index(drop=True)

    return baseline_df, pivot, llm_only_df


def main(argv=None) -> int:
    args = parse_args(argv)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    for p in prompts:
        if p not in PROMPT_NAMES:
            raise ValueError(f"Unknown prompt '{p}'. Choose from: {PROMPT_NAMES}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    common_argv = [
        "--data", args.data,
        "--env-file", args.env_file,
        "--domain", args.domain,
        "--seed", str(args.seed),
        "--max-desc", str(args.max_desc),
        "--transforms", args.transforms,
        "--combos", str(args.combos),
        "--variants", str(args.variants),
        "--audit", str(args.audit),
        "--workers", str(args.workers),
        "--min-interval", str(args.min_interval),
        "--cache", args.cache,
    ]
    if args.n_pos is not None:
        common_argv += ["--n-pos", str(args.n_pos)]
    if args.n_neg is not None:
        common_argv += ["--n-neg", str(args.n_neg)]

    for p in prompts:
        print(f"\n=== Prompt ablation: {p} ===")
        sub_argv = list(common_argv) + [
            "--out", str(out_dir / p),
            "--backend", args.backend,
            "--prompt", p,
        ]
        if args.model is not None:
            sub_argv += ["--model", args.model]
        if args.temperature is not None:
            sub_argv += ["--temperature", str(args.temperature)]
        if args.reasoning_effort is not None:
            sub_argv += ["--reasoning-effort", args.reasoning_effort]

        rc = run_single_experiment(sub_argv)
        if rc != 0:
            return rc

    include_ed = (not args.no_edit_distance) and (args.backend != "edit_distance")
    if include_ed:
        print("\n=== Edit-distance baseline ===")
        ed_argv = list(common_argv) + [
            "--out", str(out_dir / "edit_distance"),
            "--backend", "edit_distance",
            "--edit-threshold", str(args.edit_threshold),
            "--prompt", "simple",
        ]
        rc = run_single_experiment(ed_argv)
        if rc != 0:
            return rc

    baseline_df, matrix_df, llm_only_df = build_ablation_tables(out_dir, prompts, include_edit_distance=include_ed)
    baseline_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    matrix_df.to_csv(out_dir / "flip_rate_matrix.csv", index=False)
    if include_ed:
        llm_only_df.to_csv(out_dir / "llm_only_failures.csv", index=False)

    lines = [
        f"# Prompt Ablation & Edit-Distance Comparison: {out_dir.name}",
        "",
        f"- Data: `{args.data}` (domain: `{args.domain}`, seed: {args.seed})",
        f"- Backend: `{args.backend}` | Prompts: `{', '.join(prompts)}` | Edit-distance baseline: `{include_ed}`",
        "",
        "## 1. Baseline Performance Across Prompts & Edit-Distance Matcher",
        "",
        md_table(baseline_df),
        "",
        "## 2. Flip Rate Matrix (Transform × Prompt vs. Edit Distance)",
        "",
        "- `LLM_SYSTEMATIC_WEAKNESS`: LLM flip rate ≥ 0.25 across **all** prompts, while edit-distance flip rate ≤ 0.10.",
        "- `SYSTEMATIC_WEAKNESS`: LLM flip rate ≥ 0.25 across all prompts.",
        "- `PROMPT_SENSITIVE`: LLM flip rate varies by ≥ 0.20 depending on prompt wording.",
        "- `ROBUST`: low flip rate across prompts.",
        "",
        md_table(matrix_df),
        "",
    ]
    if include_ed:
        n_all = int((llm_only_df["llm_prompts_flipped"] == len(prompts)).sum()) if not llm_only_df.empty else 0
        lines += [
            "## 3. LLM-Only Failures (Edit Distance Correct, LLM Flipped)",
            "",
            f"- Total cases where edit distance stayed correct but ≥1 LLM prompt flipped: **{len(llm_only_df)}**",
            f"- Cases where edit distance stayed correct and **ALL {len(prompts)} LLM prompts flipped**: **{n_all}**",
            "- Full list exported to `llm_only_failures.csv`.",
            "",
        ]

    (out_dir / "ablation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nAblation report written to {out_dir / 'ablation_summary.md'}")
    print("\n--- Baseline Comparison ---")
    print(baseline_df.to_string(index=False))
    if not matrix_df.empty:
        print("\n--- Flip Rate Matrix ---")
        print(matrix_df.to_string(index=False))
    if include_ed:
        print(f"\nLLM-only failures (edit_distance correct, LLM flipped): {len(llm_only_df)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())

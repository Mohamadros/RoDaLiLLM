"""Metrics for baseline and attacked predictions.

Precision / recall / F1 are computed for the MATCH class (as in the Billiger.de paper).
Accuracy is reported but is misleading on imbalanced data (~1 match : 10-13 non-matches).
Unparseable LLM answers are counted separately and treated as NON_MATCH by default.
"""
from __future__ import annotations

import pandas as pd


def confusion_metrics(y_true, y_pred, invalid_as: int = 0) -> dict:
    tp = fp = tn = fn = invalid = 0
    for t, p in zip(y_true, y_pred):
        if p is None or (isinstance(p, float) and pd.isna(p)):
            invalid += 1
            p = invalid_as
        p = int(p)
        t = int(t)
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "invalid": invalid,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision, "recall": recall, "f1": f1,
    }


def summarize_attacks(attacks: pd.DataFrame) -> pd.DataFrame:
    """Per transformation: how often does it flip a decision that was correct on the original?

    flip_rate  = flips / (valid cases whose original pair was classified correctly)
    error_rate = wrong attacked predictions / valid cases
    """
    valid = attacks[attacks["valid"]]
    rows = []
    for name, g in valid.groupby("transform"):
        base_ok = g[g["baseline_correct"]]
        rows.append({
            "transform": name,
            "label": int(g["label"].iloc[0]),
            "n_valid": len(g),
            "n_baseline_correct": len(base_ok),
            "flips": int(base_ok["flipped"].sum()),
            "flip_rate": base_ok["flipped"].mean() if len(base_ok) else float("nan"),
            "error_rate": (~g["attacked_correct"]).mean(),
            "invalid_answers": int(g["attacked_pred"].isna().sum()),
        })
    rejected = attacks[~attacks["valid"]].groupby("transform").size().rename("n_rejected")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.merge(rejected, how="left", left_on="transform", right_index=True).fillna({"n_rejected": 0})
    df["n_rejected"] = df["n_rejected"].astype(int)
    return df.sort_values(["label", "flip_rate"], ascending=[False, False]).reset_index(drop=True)


def fmt_metrics(m: dict) -> str:
    return (f"n={m['n']}  P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
            f"Acc={m['accuracy']:.3f}  TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}  "
            f"invalid={m['invalid']}")

"""Classic edit-distance entity matcher for side-by-side comparison with LLMs.

Computes normalized Levenshtein similarity over record titles/brands (token-aligned
plus full-title edit similarity) combined with numeric-attribute conflict checking.
Unlike LLMs, edit-distance matchers naturally tolerate 1-character typos inside
alphanumeric model codes (e.g. 'WH-1000XM4' vs 'WH-1000XN4' -> 0.90 similarity).
"""
from __future__ import annotations

import re

from .llm_matcher import BaseMatcher
from .load_data import Record
from .transformations import numbers

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.I)


def levenshtein_distance(a: str, b: str) -> int:
    """Standard Wagner-Fischer edit distance (pure Python, zero external deps)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_levenshtein(a: str, b: str) -> float:
    a, b = a.strip().lower(), b.strip().lower()
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    return 1.0 - (levenshtein_distance(a, b) / max_len) if max_len else 1.0


def token_edit_similarity(a: str, b: str) -> float:
    """Symmetric average of best normalized Levenshtein match per token."""
    ta = _TOKEN_RE.findall(a.lower())
    tb = _TOKEN_RE.findall(b.lower())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    s_ab = sum(max(normalized_levenshtein(x, y) for y in tb) for x in ta) / len(ta)
    s_ba = sum(max(normalized_levenshtein(y, x) for x in ta) for y in tb) / len(tb)
    return 0.5 * (s_ab + s_ba)


def record_edit_score(left: Record, right: Record) -> tuple[float, bool]:
    """Return (similarity_score in [0, 1], has_hard_conflict)."""
    # Brand conflict check (allow minor 1-char typo in brand, reject clearly different brands)
    if left.brand and right.brand:
        if normalized_levenshtein(left.brand, right.brand) < 0.65:
            return 0.0, True

    # Numeric conflict check on titles (e.g. WH-1000XM4 vs WH-1000XM5, size 43 vs 44, cd1 vs cd2)
    n_left = numbers(left.name)
    n_right = numbers(right.name)
    if n_left and n_right:
        # Check if numeric multisets conflict (neither is a subset of the other)
        only_left = n_left - n_right
        only_right = n_right - n_left
        if only_left and only_right:
            return 0.0, True

    # Also check description numbers when title numbers didn't already differentiate
    if not (n_left and n_right) and left.description and right.description:
        dn_left = numbers(left.description)
        dn_right = numbers(right.description)
        if dn_left and dn_right and (dn_left - dn_right) and (dn_right - dn_left):
            # Only treat as hard conflict if titles are nearly identical
            if normalized_levenshtein(left.name, right.name) >= 0.85:
                return 0.0, True

    full_sim = normalized_levenshtein(left.name, right.name)
    tok_sim = token_edit_similarity(left.name, right.name)
    score = 0.45 * full_sim + 0.55 * tok_sim
    return score, False


class EditDistanceMatcher(BaseMatcher):
    """Deterministic edit-distance baseline matcher (no API calls)."""

    model = "edit-distance-baseline"

    def __init__(self, threshold: float = 0.72, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def predict_records(self, left: Record, right: Record) -> dict:
        score, conflict = record_edit_score(left, right)
        pred = 1 if (not conflict and score >= self.threshold) else 0
        raw = f"{'YES' if pred == 1 else 'NO'} (edit_sim={score:.3f}, conflict={conflict})"
        return {"pred": pred, "raw": raw, "cached": False, "score": score}

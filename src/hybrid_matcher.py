"""Hybrid Entity Matcher: Character-Level Code/Numeric Sensor + Small Open LLM.

Addresses the Precision–Robustness Trap caused by BPE subword tokenization:
before querying the LLM, a lightweight deterministic analyzer extracts alphanumeric
model codes and numeric specifications from both records, computes exact character-level
edit distance / transposition / hyphen-normalization and digit equality, and appends a
concise factual `[Automated Character & Numeric Check]` hint to the LLM prompt.

The LLM still makes the final semantic YES/NO decision, combining its language
understanding (synonyms, translations, word order) with exact character-level visibility.
"""
from __future__ import annotations

import re
from typing import Iterable

from .edit_distance_matcher import levenshtein_distance, normalized_levenshtein
from .llm_matcher import (
    AnthropicMatcher,
    BaseMatcher,
    OpenAICompatibleMatcher,
    ResponseCache,
    build_prompt,
    parse_answer,
    system_message,
)
from .load_data import Record
from .transformations import is_model_code, numbers

_STRIP_CHARS = ".,;:()[]\"'«»"


def _extract_codes(text: str) -> list[str]:
    codes = []
    for tok in text.split():
        core = tok.strip(_STRIP_CHARS)
        if is_model_code(core):
            codes.append(core)
    return codes


def _is_single_adjacent_swap(a: str, b: str) -> bool:
    """Return True if strings a and b differ by exactly one adjacent character transposition."""
    a, b = a.lower(), b.lower()
    if len(a) != len(b) or a == b:
        return False
    diffs = [i for i in range(len(a)) if a[i] != b[i]]
    return len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]


def _collapse_sep(s: str) -> str:
    return re.sub(r"[-_\s]+", "", s.lower())


def analyze_pair_codes(left: Record, right: Record) -> str:
    """Produce a concise, factual character/digit comparison block for the LLM prompt."""
    lines: list[str] = []

    codes_l = _extract_codes(left.name)
    codes_r = _extract_codes(right.name)

    if codes_l and codes_r:
        # Pair each left code with its closest right code by normalized Levenshtein
        seen_pairs: set[tuple[str, str]] = set()
        for cl in codes_l:
            best_cr = max(codes_r, key=lambda cr: normalized_levenshtein(cl, cr))
            if (cl, best_cr) in seen_pairs:
                continue
            seen_pairs.add((cl, best_cr))

            nl = numbers(cl)
            nr = numbers(best_cr)
            digits_same = (nl == nr)

            if cl.lower() == best_cr.lower():
                lines.append(f"- Model code '{cl}' vs '{best_cr}': EXACT match.")
            elif _collapse_sep(cl) == _collapse_sep(best_cr):
                lines.append(
                    f"- Model code '{cl}' vs '{best_cr}': IDENTICAL after ignoring hyphens/spaces "
                    "(same model code, formatting difference only)."
                )
            elif digits_same and _is_single_adjacent_swap(cl, best_cr):
                lines.append(
                    f"- Model code '{cl}' vs '{best_cr}': 1 adjacent letter swap (transposition), "
                    "ALL digits identical -> strongly consistent with a human typo of the SAME model."
                )
            elif digits_same and levenshtein_distance(cl.lower(), best_cr.lower()) == 1:
                sim = normalized_levenshtein(cl, best_cr)
                lines.append(
                    f"- Model code '{cl}' vs '{best_cr}': 1-character letter difference "
                    f"(edit_distance=1, {sim*100:.0f}% char similarity), ALL digits identical -> "
                    "strongly consistent with a 1-letter human typo of the SAME model."
                )
            elif not digits_same:
                lines.append(
                    f"- Model code '{cl}' vs '{best_cr}': DIGITS DIFFER "
                    f"({sorted(nl.elements())} vs {sorted(nr.elements())}) -> "
                    "indicates a DIFFERENT model/generation."
                )
            else:
                dist = levenshtein_distance(cl.lower(), best_cr.lower())
                sim = normalized_levenshtein(cl, best_cr)
                lines.append(
                    f"- Model code '{cl}' vs '{best_cr}': edit_distance={dist} "
                    f"({sim*100:.0f}% char similarity), digits identical."
                )

    # Check non-code numeric specs across title (e.g. 256GB vs 512GB, 16GB/512GB vs 32GB/1TB, size 43 vs 44)
    n_left = numbers(left.name)
    n_right = numbers(right.name)
    if n_left and n_right:
        only_l = sorted((n_left - n_right).elements())
        only_r = sorted((n_right - n_left).elements())
        if only_l and only_r:
            lines.append(
                f"- Numeric specifications in titles CONFLICT: left has {only_l}, right has {only_r} "
                "-> likely DIFFERENT product variant/capacity/size."
            )
        elif not lines:
            lines.append("- All numeric specifications in titles are consistent.")

    if not lines:
        return ""

    header = (
        "Automated Character & Numeric Check (exact character-level tool output; "
        "trust this for model-code typos vs. genuine numeric/version conflicts):"
    )
    return header + "\n" + "\n".join(lines)


def build_hybrid_prompt(prompt_name: str, left: Record, right: Record, domain: str = "product") -> str:
    """Augment any standard prompt with the character/numeric sensor block before 'Answer:'."""
    base = build_prompt(prompt_name, left, right, domain)
    hint = analyze_pair_codes(left, right)
    if not hint:
        return base
    # Insert right before the trailing 'Answer:'
    marker = "\n\nAnswer:"
    if base.endswith(marker):
        return base[: -len(marker)] + f"\n\n{hint}{marker}"
    return f"{base}\n\n{hint}"


class HybridMatcher(BaseMatcher):
    """Wraps an LLM matcher with deterministic character-level code/numeric hints."""

    def __init__(self, inner: BaseMatcher):
        self.inner = inner
        super().__init__(prompt_name=inner.prompt_name, cache=inner.cache, domain=inner.domain)
        self.model = f"hybrid+{inner.model}"

    @property
    def min_interval(self) -> float:
        return self.inner.min_interval

    @min_interval.setter
    def min_interval(self, value: float) -> None:
        self.inner.min_interval = value

    def predict_records(self, left: Record, right: Record) -> dict:
        prompt = build_hybrid_prompt(self.prompt_name, left, right, self.domain)
        sys_msg = system_message(self.prompt_name)
        key = ResponseCache.make_key(self.model, sys_msg + "\x00" + prompt)
        if self.cache and (hit := self.cache.get(key)):
            return {"pred": parse_answer(hit["raw"]), "raw": hit["raw"], "cached": True}
        self.inner._throttle()
        raw = self.inner._complete(prompt)
        pred = parse_answer(raw)
        if self.cache:
            self.cache.put(key, {"model": self.model, "prompt_name": self.prompt_name,
                                 "raw": raw, "pred": pred})
        return {"pred": pred, "raw": raw, "cached": False}


def make_hybrid_matcher(
    inner_backend: str,
    prompt_name: str,
    cache_path,
    *,
    model: str | None = None,
    temperature: float | None = None,
    domain: str = "product",
    min_interval: float = 0.0,
    reasoning_effort: str | None = None,
) -> HybridMatcher:
    cache = ResponseCache(cache_path) if cache_path else None
    if inner_backend == "anthropic":
        inner: BaseMatcher = AnthropicMatcher(
            model=model, temperature=temperature, prompt_name=prompt_name, cache=cache, domain=domain
        )
    else:
        inner = OpenAICompatibleMatcher(
            model=model, temperature=temperature, reasoning_effort=reasoning_effort,
            prompt_name=prompt_name, cache=cache, domain=domain,
        )
    hm = HybridMatcher(inner)
    hm.min_interval = min_interval
    return hm

"""Generate attacked variants of labelled pairs (random / exhaustive baseline strategy).

An adaptive strategy (e.g. a bandit choosing transformations based on observed flip
rates) is the planned next iteration; it should reuse ``generate_for_pair``.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass

from .load_data import Pair
from .llm_matcher import serialize
from .transformations import (NEGATIVE_TRANSFORMS, RECORD_EDITS, combo_name, get_transform,
                              is_negative_transform, validate)


@dataclass
class AttackCase:
    case_id: str
    original: Pair
    attacked: Pair
    transform: str
    variant: int
    valid: bool
    reason: str


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def default_transforms(combos: int = 1) -> list[str]:
    """All single transformations, plus k-wise combinations of positive edits if combos >= 2."""
    names = list(RECORD_EDITS) + list(NEGATIVE_TRANSFORMS)
    if combos >= 2:
        for k in range(2, combos + 1):
            names += [combo_name(list(c)) for c in itertools.combinations(RECORD_EDITS, k)]
    return names


def generate_for_pair(pair: Pair, transform_names: list[str], variants: int = 1,
                      seed: int = 0) -> list[AttackCase]:
    cases, seen = [], set()
    for name in transform_names:
        neg = is_negative_transform(name)
        if neg != (pair.label == 0):
            continue  # positive edits only on matches, negative ones only on non-matches
        fn = get_transform(name)
        for v in range(variants):
            rng = random.Random(stable_seed(seed, pair.pair_id, name, v))
            attacked = fn(pair, rng)
            if attacked is None:
                continue
            sig = (name, serialize(attacked.left), serialize(attacked.right))
            if sig in seen:
                continue
            seen.add(sig)
            ok, reason = validate(pair, attacked)
            cases.append(AttackCase(f"{pair.pair_id}::{name}::{v}", pair, attacked, name, v, ok, reason))
    return cases


def generate_attacks(pairs: list[Pair], transform_names: list[str], variants: int = 1,
                     seed: int = 0) -> list[AttackCase]:
    out = []
    for p in pairs:
        out.extend(generate_for_pair(p, transform_names, variants, seed))
    return out

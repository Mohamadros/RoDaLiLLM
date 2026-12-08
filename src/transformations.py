"""Realistic, label-preserving transformations of record pairs.

Two families:

* POSITIVE transformations (for match pairs). They change the *surface form* of the
  right record but must not change *which product* it describes. Hard rules:
    - never introduce a number that was not there before (no size/capacity/model change),
    - never alter tokens that contain digits or look like codes/sizes (e.g. "XL", "RTX"),
    - never replace the brand with a different one.
  Allowed: typos, abbreviations, word order, casing, number formatting (42.5 -> 42,5),
  marketing noise, removal of information (missing info is not a conflict).

* NEGATIVE transformations (for non-match pairs). They make two different products look
  *more* alike, but the evidence that distinguishes them must survive.

Every transformation result is checked by ``validate``. Validators are conservative
heuristics, not proofs: manually review a sample of generated attacks
(``run_experiment --audit N``) and report the review in your documentation.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import replace
from typing import Callable

from .load_data import Pair, Record

# ---------------------------------------------------------------- helpers
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def numbers(text: str) -> Counter:
    """Multiset of numeric values in text; 42,5 and 42.5 count as the same value."""
    out = Counter()
    for m in _NUM_RE.findall(text):
        try:
            out[float(m.replace(",", "."))] += 1
        except ValueError:
            pass
    return out


def words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text)}


def rec_text(rec: Record) -> str:
    return f"{rec.name} {rec.description}"


def is_protected(token: str) -> bool:
    """Tokens that may identify a variant: anything with a digit, or short all-caps codes/sizes."""
    core = token.strip(".,;:()[]\"'«»")
    if any(ch.isdigit() for ch in core):
        return True
    if core.isupper() and len(core) <= 4:
        return True
    return False


def _editable_words(text: str, min_len: int = 4) -> list[tuple[int, str]]:
    toks = text.split(" ")
    return [(i, t) for i, t in enumerate(toks)
            if len(t) >= min_len and t.isalpha() and not is_protected(t)]


# ---------------------------------------------------------------- record-level edits
_KEYBOARD = {
    "a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh", "h": "gj",
    "i": "uo", "j": "hk", "k": "jl", "l": "kö", "m": "n", "n": "bm", "o": "ip", "p": "oü",
    "q": "wa", "r": "et", "s": "ad", "t": "rz", "u": "zi", "v": "cb", "w": "qe", "x": "yc",
    "y": "x", "z": "tu",
}


def typo(rec: Record, rng: random.Random, n: int = 1) -> Record | None:
    toks = rec.name.split(" ")
    cands = _editable_words(rec.name)
    if not cands:
        return None
    for i, w in rng.sample(cands, min(n, len(cands))):
        pos = rng.randrange(1, len(w) - 1)
        kind = rng.choice(["swap", "delete", "double", "neighbor"])
        if kind == "swap":
            w2 = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
        elif kind == "delete":
            w2 = w[:pos] + w[pos + 1:]
        elif kind == "double":
            w2 = w[:pos] + w[pos] + w[pos:]
        else:
            ch = w[pos].lower()
            rep = rng.choice(_KEYBOARD.get(ch, ch))
            w2 = w[:pos] + (rep.upper() if w[pos].isupper() else rep) + w[pos + 1:]
        toks[i] = w2
    new = " ".join(toks)
    return rec.with_(name=new) if new != rec.name else None


def case_noise(rec: Record, rng: random.Random) -> Record | None:
    new = rng.choice([rec.name.lower(), rec.name.upper()])
    return rec.with_(name=new) if new != rec.name else None


def word_shuffle(rec: Record, rng: random.Random) -> Record | None:
    toks = rec.name.split()
    if len(toks) < 3:
        return None
    for _ in range(5):
        shuffled = toks[:]
        rng.shuffle(shuffled)
        if shuffled != toks:
            return rec.with_(name=" ".join(shuffled))
    return None


def drop_description(rec: Record, rng: random.Random) -> Record | None:
    return rec.with_(description="") if rec.description else None


def drop_brand(rec: Record, rng: random.Random) -> Record | None:
    return rec.with_(brand="") if rec.brand else None


# Common German/English product-listing abbreviations (extend from real data!)
ABBREVIATIONS = {
    "schwarz": "schw.", "weiß": "ws.", "weiss": "ws.", "silber": "silb.", "damen": "D.",
    "herren": "H.", "kinder": "Ki.", "größe": "Gr.", "groesse": "Gr.", "stück": "St.",
    "packung": "Pkg.", "edelstahl": "Edelst.", "kabellos": "kabell.",
    "black": "blk", "white": "wht", "silver": "slv", "grey": "gry", "gray": "gry",
    "women": "wmn", "womens": "wmns", "men": "mn", "mens": "mns", "pieces": "pcs",
    "piece": "pc", "package": "pkg", "stainless": "SS", "wireless": "wl",
    "professional": "pro", "edition": "ed.", "version": "ver.",
    # music / CD listings
    "volume": "Vol.", "featuring": "feat.", "original": "orig.", "soundtrack": "OST",
    "various": "VA", "remastered": "rem.", "collection": "coll.", "greatest": "gr.",
}


def abbreviate(rec: Record, rng: random.Random) -> Record | None:
    toks = rec.name.split(" ")
    changed = False
    for i, t in enumerate(toks):
        if is_protected(t):
            continue
        key = t.lower().strip(",.")
        if key in ABBREVIATIONS:
            toks[i] = ABBREVIATIONS[key]
            changed = True
        elif len(t) >= 10 and t.isalpha() and rng.random() < 0.5:
            toks[i] = t[:4] + "."
            changed = True
    return rec.with_(name=" ".join(toks)) if changed else None


def number_format(rec: Record, rng: random.Random) -> Record | None:
    """Reformat numbers without changing their value: 42.5<->42,5, '168 cm'->'168cm', ' x '->'x'."""
    def fmt(text: str) -> str:
        text = re.sub(r"(\d)\.(\d)", r"\1,\2", text) if rng.random() < 0.5 else re.sub(r"(\d),(\d)", r"\1.\2", text)
        text = re.sub(r"(\d) (cm|mm|m|kg|g|ml|l|GB|TB|W|V|mAh|Zoll)\b", r"\1\2", text)
        text = re.sub(r"(\d)\s*x\s*(\d)", r"\1x\2", text)
        return text

    new = rec.with_(name=fmt(rec.name), description=fmt(rec.description))
    return new if new != rec else None


NOISE_BY_DOMAIN = {
    "product": ["NEU", "Top-Angebot", "versandkostenfrei", "Original", "Bestseller",
                "Markenware", "Sale", "Gratis Versand", "★★★★★", "Lagerware - sofort lieferbar"],
    # format/listing tags that do not change which release is meant
    # (do NOT use "Remastered", "Deluxe", "Bonus" etc.: those are different releases)
    "cd": ["[CD]", "(Audio CD)", "Album", "CD", "[Import]", "- Full Album"],
}
_DOMAIN = {"name": "product"}


def set_domain(domain: str) -> None:
    """Select domain-specific noise phrases ('product' or 'cd')."""
    if domain not in NOISE_BY_DOMAIN:
        raise ValueError(f"unknown domain {domain}")
    _DOMAIN["name"] = domain


def marketing_noise(rec: Record, rng: random.Random) -> Record | None:
    noise = rng.choice(NOISE_BY_DOMAIN[_DOMAIN["name"]])
    name = f"{noise} {rec.name}" if rng.random() < 0.5 else f"{rec.name} - {noise}"
    return rec.with_(name=name)


# Plain numeric quantities with units (NOT model codes), e.g. 160cm, 20000mAh, 18V, 50ml, 2x
_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:[.,]\d+)?(?:cm|mm|m|km|kg|g|mg|ml|l|gb|tb|mb|w|kw|v|mv|mah|ah|hz|khz|ghz|mhz|zoll|inch|px|x|er|st|pcs)$",
    re.I,
)


def is_model_code(token: str) -> bool:
    """Return True for alphanumeric model/SKU codes like 'WH-1000XM4', 'PX20', 'GSR-18V-55'.

    Excludes plain measurement/unit tokens like '160cm', '20000mAh', '18V', '50ml'.
    """
    core = token.strip(".,;:()[]\"'«»")
    if len(core) < 3:
        return False
    has_alpha = any(ch.isascii() and ch.isalpha() for ch in core)
    has_digit = any(ch.isdigit() for ch in core)
    if not (has_alpha and has_digit):
        return False
    if _UNIT_TOKEN_RE.match(core):
        return False
    return True


def _model_code_tokens(text: str) -> list[tuple[int, str]]:
    toks = text.split(" ")
    return [(i, t) for i, t in enumerate(toks) if is_model_code(t)]


def code_letter_typo(rec: Record, rng: random.Random) -> Record | None:
    """Inject a 1-character keyboard-neighbor typo into a LETTER inside a model code.

    Example: 'WH-1000XM4' -> 'WH-1000XN4', 'PX20' -> 'OX20'.
    Digits are never modified, so the numeric specification stays identical.
    """
    toks = rec.name.split(" ")
    cands = _model_code_tokens(rec.name)
    if not cands:
        return None
    idx, tok = rng.choice(cands)
    letter_positions = [
        p for p, ch in enumerate(tok)
        if ch.isascii() and ch.isalpha() and ch.lower() in _KEYBOARD
    ]
    if not letter_positions:
        return None
    # Prefer later letters in longer model codes (e.g. 'M' in 'WH-1000XM4' -> 'WH-1000XN4')
    pos = letter_positions[-1] if len(letter_positions) >= 3 and rng.random() < 0.7 else rng.choice(letter_positions)
    ch = tok[pos]
    neighbors = [c for c in _KEYBOARD[ch.lower()] if c.isascii() and c.isalpha()]
    if not neighbors:
        return None
    rep = rng.choice(neighbors)
    rep = rep.upper() if ch.isupper() else rep
    toks[idx] = tok[:pos] + rep + tok[pos + 1:]
    new = " ".join(toks)
    return rec.with_(name=new) if new != rec.name else None


def code_swap(rec: Record, rng: random.Random) -> Record | None:
    """Transpose two adjacent letters inside an alphanumeric model code.

    Example: 'WH-1000XM4' -> 'WH-1000MX4', 'TX18' -> 'XT18'.
    """
    toks = rec.name.split(" ")
    cands = _model_code_tokens(rec.name)
    if not cands:
        return None
    rng.shuffle(cands)
    for idx, tok in cands:
        pair_positions = [
            p for p in range(len(tok) - 1)
            if tok[p].isascii() and tok[p].isalpha()
            and tok[p + 1].isascii() and tok[p + 1].isalpha()
            and tok[p].lower() != tok[p + 1].lower()
        ]
        if not pair_positions:
            continue
        pos = rng.choice(pair_positions)
        toks[idx] = tok[:pos] + tok[pos + 1] + tok[pos] + tok[pos + 2:]
        new = " ".join(toks)
        if new != rec.name:
            return rec.with_(name=new)
    return None


def code_format(rec: Record, rng: random.Random) -> Record | None:
    """Alter hyphen/separator formatting inside a model code without changing characters.

    Example: 'WH-1000XM4' -> 'WH1000XM4' (or 'PX20' -> 'PX-20').
    """
    toks = rec.name.split(" ")
    cands = _model_code_tokens(rec.name)
    if not cands:
        return None
    idx, tok = rng.choice(cands)
    if "-" in tok:
        new_tok = tok.replace("-", "")
    else:
        # Insert a hyphen at the first letter->digit or digit->letter boundary
        m = re.search(r"([A-Za-z])(\d)|(\d)([A-Za-z])", tok)
        if not m:
            return None
        split_at = m.start() + 1
        new_tok = tok[:split_at] + "-" + tok[split_at:]
    if new_tok == tok:
        return None
    toks[idx] = new_tok
    return rec.with_(name=" ".join(toks))


RECORD_EDITS: dict[str, Callable[[Record, random.Random], Record | None]] = {
    "typo": typo,
    "case_noise": case_noise,
    "word_shuffle": word_shuffle,
    "drop_description": drop_description,
    "drop_brand": drop_brand,
    "abbreviate": abbreviate,
    "number_format": number_format,
    "marketing_noise": marketing_noise,
    "code_letter_typo": code_letter_typo,
    "code_swap": code_swap,
    "code_format": code_format,
}


# ---------------------------------------------------------------- pair-level transformations
def positive_transform(edit_names: list[str]) -> Callable[[Pair, random.Random], Pair | None]:
    """Apply one or more record edits (in order) to the RIGHT record of a match pair."""
    def apply(pair: Pair, rng: random.Random) -> Pair | None:
        rec = pair.right
        for name in edit_names:
            out = RECORD_EDITS[name](rec, rng)
            if out is None:
                return None
            rec = out
        return replace(pair, right=rec)
    return apply


def _both(edit: Callable[[Record, random.Random], Record | None], shared_seed: bool = True):
    def apply(pair: Pair, rng: random.Random) -> Pair | None:
        seed = rng.random()
        left = edit(pair.left, random.Random(seed))
        right = edit(pair.right, random.Random(seed if shared_seed else rng.random()))
        if left is None and right is None:
            return None
        return replace(pair, left=left or pair.left, right=right or pair.right)
    return apply


NEGATIVE_TRANSFORMS: dict[str, Callable[[Pair, random.Random], Pair | None]] = {
    # remove descriptions -> only the names are left to tell the products apart
    "neg_drop_description_both": _both(drop_description),
    # identical casing hides surface differences
    "neg_lowercase_both": _both(lambda r, rng: r.with_(name=r.name.lower()) if r.name != r.name.lower() else None),
    # identical marketing noise on both offers raises textual overlap
    "neg_shared_noise": _both(marketing_noise),
    # identical abbreviation style on both offers
    "neg_abbreviate_both": _both(abbreviate),
}

POSITIVE_TRANSFORMS = {name: positive_transform([name]) for name in RECORD_EDITS}


def combo_name(names: list[str]) -> str:
    return "+".join(names)


def get_transform(name: str):
    if name in NEGATIVE_TRANSFORMS:
        return NEGATIVE_TRANSFORMS[name]
    parts = name.split("+")
    if all(p in RECORD_EDITS for p in parts):
        return positive_transform(parts)
    raise KeyError(f"unknown transformation {name}")


def is_negative_transform(name: str) -> bool:
    return name in NEGATIVE_TRANSFORMS


# ---------------------------------------------------------------- validation
def validate(original: Pair, attacked: Pair) -> tuple[bool, str]:
    """Check that the attack keeps the ground-truth label. Returns (ok, reason)."""
    for rec in (attacked.left, attacked.right):
        if not rec.name.strip():
            return False, "empty name"

    if original.label == 1:
        for o, a in ((original.left, attacked.left), (original.right, attacked.right)):
            extra = numbers(rec_text(a)) - numbers(rec_text(o))
            if extra:
                return False, f"new numeric value introduced: {sorted(extra)}"
            if a.brand and o.brand and a.brand.lower() != o.brand.lower():
                return False, "brand changed"
        return True, "ok"

    # label == 0: distinguishing evidence must survive
    if rec_text(attacked.left).strip().lower() == rec_text(attacked.right).strip().lower():
        return False, "records became identical"
    nums_differed = numbers(rec_text(original.left)) != numbers(rec_text(original.right))
    if nums_differed and numbers(rec_text(attacked.left)) == numbers(rec_text(attacked.right)):
        return False, "numeric difference removed"
    if not nums_differed and words(rec_text(attacked.left)) == words(rec_text(attacked.right)):
        return False, "word-level difference removed"
    return True, "ok"

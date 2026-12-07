"""Load labelled record pairs into a common in-memory format.

The loader auto-detects the usual pair-file layouts used by entity matching
benchmarks (WDC Products style ``title_left`` / ``title_right``, ``_1``/``_2``,
``_a``/``_b``). If your file uses other column names, pass ``column_map``.

Always inspect the real benchmark files first (``inspect_file``) and check
that the detected mapping is what you expect.
"""
from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

FIELDS = ("brand", "name", "description", "price")

FIELD_ALIASES = {
    "brand": ["brand", "manufacturer", "marke"],
    "name": ["name", "title", "titel"],
    "description": ["description", "desc", "beschreibung"],
    "price": ["price", "preis"],
}
SUFFIXES = [("_left", "_right"), ("_1", "_2"), ("_a", "_b"), ("_l", "_r")]
LABEL_ALIASES = ["label", "is_match", "match", "y", "gold"]
ID_ALIASES = ["pair_id", "id"]


@dataclass(frozen=True)
class Record:
    brand: str = ""
    name: str = ""
    description: str = ""
    price: str = ""
    record_id: str = ""

    def with_(self, **kwargs) -> "Record":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Pair:
    pair_id: str
    left: Record
    right: Record
    label: int  # 1 = match, 0 = non-match
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def _clean(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV / TSV / JSON / JSON-lines / pickle, optionally gzipped."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".pkl", ".pkl.gz", ".pickle")):
        return pd.read_pickle(path)
    if name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if name.endswith((".tsv", ".tsv.gz")):
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if name.endswith((".json", ".json.gz", ".jsonl", ".jsonl.gz")):
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as fh:
                return pd.json_normalize(json.load(fh))
    raise ValueError(f"Unsupported file type: {path}")


def detect_column_map(columns) -> dict:
    """Return {'left': {field: col}, 'right': {field: col}, 'label': col, 'id': col|None}."""
    cols = list(columns)
    lower = {c.lower(): c for c in cols}
    for suf_l, suf_r in SUFFIXES:
        left, right = {}, {}
        for fld, aliases in FIELD_ALIASES.items():
            for alias in aliases:
                if alias + suf_l in lower and alias + suf_r in lower:
                    left[fld] = lower[alias + suf_l]
                    right[fld] = lower[alias + suf_r]
                    break
        if "name" in left:
            label = next((lower[a] for a in LABEL_ALIASES if a in lower), None)
            if label is None:
                raise ValueError(f"No label column found among {cols}")
            id_col = next((lower[a] for a in ID_ALIASES if a in lower), None)
            rid_l = lower.get("id" + suf_l)
            rid_r = lower.get("id" + suf_r)
            return {"left": left, "right": right, "label": label, "id": id_col,
                    "rid_left": rid_l, "rid_right": rid_r}
    raise ValueError(
        "Could not detect pair columns. Pass column_map explicitly. Columns: " + ", ".join(cols)
    )


def inspect_file(path: str | Path, n: int = 3) -> None:
    """Print columns, detected mapping, label balance and a few rows."""
    df = read_table(path)
    print(f"{path}: {len(df)} rows")
    print("columns:", list(df.columns))
    try:
        cmap = detect_column_map(df.columns)
        print("detected mapping:", json.dumps(cmap, indent=2))
        print("label counts:", df[cmap["label"]].value_counts().to_dict())
    except ValueError as exc:
        print("mapping:", exc)
    print(df.head(n).to_string(max_colwidth=60))


def load_pairs(
    path: str | Path,
    column_map: dict | None = None,
    n_pos: int | None = None,
    n_neg: int | None = None,
    seed: int = 42,
    max_description_chars: int | None = 600,
) -> list[Pair]:
    """Load pairs; optionally draw a stratified sample of n_pos matches / n_neg non-matches.

    ``max_description_chars`` truncates long descriptions to keep LLM cost down.
    Use the same value for every experiment you want to compare.
    """
    df = read_table(path)
    cmap = column_map or detect_column_map(df.columns)

    pairs: list[Pair] = []
    for idx, row in df.iterrows():
        recs = []
        for side in ("left", "right"):
            values = {f: _clean(row[c]) for f, c in cmap[side].items()}
            if max_description_chars and len(values.get("description", "")) > max_description_chars:
                values["description"] = values["description"][:max_description_chars].rstrip() + " …"
            rid_col = cmap.get(f"rid_{side}")
            values["record_id"] = _clean(row[rid_col]) if rid_col else ""
            recs.append(Record(**values))
        if cmap.get("id"):
            pid = _clean(row[cmap["id"]])
        elif recs[0].record_id and recs[1].record_id:
            pid = f"{recs[0].record_id}#{recs[1].record_id}"
        else:
            pid = str(idx)
        label = int(float(row[cmap["label"]]))
        pairs.append(Pair(pid, recs[0], recs[1], label))

    if n_pos is not None or n_neg is not None:
        rng = random.Random(seed)
        pos = [p for p in pairs if p.label == 1]
        neg = [p for p in pairs if p.label == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        pos = pos[:n_pos] if n_pos is not None else pos
        neg = neg[:n_neg] if n_neg is not None else neg
        pairs = sorted(pos + neg, key=lambda p: p.pair_id)
    return pairs


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m src.load_data <pair-file>")
        sys.exit(1)
    inspect_file(sys.argv[1])

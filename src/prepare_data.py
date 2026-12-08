"""Automated, shareable dataset preparation pipeline for RoDaLi benchmarks.

Normalizes heterogeneous entity-matching datasets into one canonical, self-describing
bundle that both our team and other RoDaLi groups (e.g., System teams) can ingest directly:

    <out_dir>/
      pairs.csv            # canonical schema (pair_id, label, *_left, *_right)
      dataset_card.json    # stats, schema, sha256, domain, source metadata
      attacked_pairs.csv   # (optional, with --export-attacks) validated adversarial pairs

Supported input formats
-----------------------
* ``hpi_tsv``    : folder with records TSV + *_DPL.tsv + *_NDPL.tsv (e.g. HPI freeDB CDDB, Cora)
* ``two_table``  : folder with tableA + tableB + pairs/mapping file (e.g. Abt-Buy, Amazon-Google, Magellan)
* ``pair_table`` : single pre-paired CSV/TSV/JSON/JSONL/PKL(.gz) (e.g. Billiger.de, WDC Products)

Examples
--------
Prepare a single dataset:
    python -m src.prepare_data --format hpi_tsv --input data/raw/cddb --name cddb \\
        --domain cd --out data/processed/cddb

Prepare all datasets listed in a registry and build a shareable CATALOG.md:
    python -m src.prepare_data --from-registry data/datasets.json --all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .attack_generator import default_transforms, generate_attacks
from .load_data import Pair, detect_column_map, load_pairs, read_table
from .prepare_cddb import clean_tracks, describe as describe_cddb, read_tsv
from .transformations import is_model_code, set_domain

CANONICAL_COLUMNS = [
    "pair_id", "label",
    "id_left", "brand_left", "title_left", "description_left", "price_left",
    "id_right", "brand_right", "title_right", "description_right", "price_right",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def _has_model_code(text: str) -> bool:
    return any(is_model_code(tok) for tok in str(text).split())


def _pick_col(cols_lower: dict[str, str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    return None


# ---------------------------------------------------------------- Adapters

def prepare_hpi_tsv(
    raw_dir: Path,
    *,
    domain: str = "cd",
    records_file: str | None = None,
    dpl_file: str | None = None,
    ndpl_file: str | None = None,
    include_category: bool = True,
) -> pd.DataFrame:
    """Convert HPI-style TSV folder (records + DPL + NDPL) to canonical pair DataFrame."""
    raw_dir = Path(raw_dir)
    tsvs = sorted(raw_dir.glob("*.tsv"))
    if not records_file:
        rec_cands = [p for p in tsvs if "dpl" not in p.name.lower()]
        if not rec_cands:
            raise FileNotFoundError(f"No records .tsv found in {raw_dir}")
        records_path = rec_cands[0]
    else:
        records_path = raw_dir / records_file

    dpl_path = raw_dir / dpl_file if dpl_file else next((p for p in tsvs if "_dpl" in p.name.lower()), None)
    ndpl_path = raw_dir / ndpl_file if ndpl_file else next((p for p in tsvs if "ndpl" in p.name.lower()), None)
    if dpl_path is None or ndpl_path is None:
        raise FileNotFoundError(f"Expected *_DPL.tsv and *_NDPL.tsv in {raw_dir}")

    records = read_tsv(records_path)
    cols_lower = {c.lower().strip(): c for c in records.columns}
    id_col = _pick_col(cols_lower, ["id", "did", "record_id"])
    if not id_col:
        raise ValueError(f"No id column in {records_path}; columns: {list(records.columns)}")
    records[id_col] = records[id_col].str.strip()
    by_id = records.set_index(id_col)

    is_cddb_schema = {"artist", "title", "tracks"}.issubset(set(cols_lower))
    brand_col = _pick_col(cols_lower, ["brand", "artist", "manufacturer", "authors", "marke"])
    title_col = _pick_col(cols_lower, ["title", "name", "dtitle", "titel"])
    price_col = _pick_col(cols_lower, ["price", "preis"])
    used_cols = {c for c in (id_col, brand_col, title_col, price_col) if c}
    extra_cols = [c for c in records.columns if c not in used_cols]

    frames = []
    for path, label in ((dpl_path, 1), (ndpl_path, 0)):
        df = read_tsv(path)
        df.columns = [c.strip().strip('"') for c in df.columns]
        c_low = {c.lower(): c for c in df.columns}
        c1 = _pick_col(c_low, ["id1", "ltable_id", "left_id", "id_left"]) or df.columns[0]
        c2 = _pick_col(c_low, ["id2", "rtable_id", "right_id", "id_right"]) or df.columns[1]
        sub = pd.DataFrame({"id1": df[c1].str.strip(), "id2": df[c2].str.strip(), "label": label})
        frames.append(sub)
    pairs = pd.concat(frames, ignore_index=True)

    missing = ~pairs["id1"].isin(by_id.index) | ~pairs["id2"].isin(by_id.index)
    if missing.any():
        print(f"WARNING: {int(missing.sum())} pairs reference unknown ids and are skipped")
        pairs = pairs[~missing]

    rows = []
    for _, p in pairs.iterrows():
        row: dict[str, object] = {"pair_id": f"{p.id1}#{p.id2}", "label": int(p.label)}
        for side, rid in (("left", p.id1), ("right", p.id2)):
            rec = by_id.loc[rid]
            if isinstance(rec, pd.DataFrame):
                rec = rec.iloc[0]
            if is_cddb_schema:
                desc = describe_cddb(rec, include_category=include_category)
            else:
                parts = [f"{c}: {_clean_str(rec.get(c, ''))}" for c in extra_cols if _clean_str(rec.get(c, ""))]
                desc = "; ".join(parts)
            row[f"id_{side}"] = rid
            row[f"brand_{side}"] = _clean_str(rec.get(brand_col, "")) if brand_col else ""
            row[f"title_{side}"] = _clean_str(rec.get(title_col, "")) if title_col else ""
            row[f"description_{side}"] = desc
            row[f"price_{side}"] = _clean_str(rec.get(price_col, "")) if price_col else ""
        rows.append(row)
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def prepare_two_table(
    raw_dir: Path,
    *,
    table_a: str = "tableA.csv",
    table_b: str = "tableB.csv",
    pairs_file: str = "test.csv",
    column_map: dict | None = None,
) -> pd.DataFrame:
    """Convert Magellan / DeepMatcher two-table layout (tableA + tableB + labelled pairs)."""
    raw_dir = Path(raw_dir)
    df_a = read_table(raw_dir / table_a)
    df_b = read_table(raw_dir / table_b)
    df_p = read_table(raw_dir / pairs_file)

    def _index_table(df: pd.DataFrame, side_map: dict | None):
        c_low = {c.lower(): c for c in df.columns}
        id_col = (side_map or {}).get("id") or _pick_col(c_low, ["id", "record_id", "subject_id"]) or df.columns[0]
        brand_col = (side_map or {}).get("brand") or _pick_col(c_low, ["brand", "manufacturer", "artist", "authors", "marke"])
        title_col = (side_map or {}).get("title") or _pick_col(c_low, ["title", "name", "product_name", "titel"])
        desc_col = (side_map or {}).get("description") or _pick_col(c_low, ["description", "desc", "beschreibung"])
        price_col = (side_map or {}).get("price") or _pick_col(c_low, ["price", "preis"])
        df = df.copy()
        df[id_col] = df[id_col].astype(str).str.strip()
        return df.set_index(id_col), {
            "brand": brand_col, "title": title_col, "description": desc_col, "price": price_col
        }

    idx_a, map_a = _index_table(df_a, (column_map or {}).get("left"))
    idx_b, map_b = _index_table(df_b, (column_map or {}).get("right"))

    p_low = {c.lower(): c for c in df_p.columns}
    col_l = _pick_col(p_low, ["ltable_id", "id1", "id_left", "left_id", "a_id"]) or df_p.columns[0]
    col_r = _pick_col(p_low, ["rtable_id", "id2", "id_right", "right_id", "b_id"]) or df_p.columns[1]
    col_y = _pick_col(p_low, ["label", "is_match", "match", "y", "gold"])

    rows = []
    for _, prow in df_p.iterrows():
        lid = _clean_str(prow[col_l])
        rid = _clean_str(prow[col_r])
        if lid not in idx_a.index or rid not in idx_b.index:
            continue
        label = int(float(prow[col_y])) if col_y else 1
        rec_a = idx_a.loc[lid]
        rec_b = idx_b.loc[rid]
        if isinstance(rec_a, pd.DataFrame):
            rec_a = rec_a.iloc[0]
        if isinstance(rec_b, pd.DataFrame):
            rec_b = rec_b.iloc[0]

        row: dict[str, object] = {"pair_id": f"{lid}#{rid}", "label": label}
        for side, rec, mp, oid in (("left", rec_a, map_a, lid), ("right", rec_b, map_b, rid)):
            row[f"id_{side}"] = oid
            for fld in ("brand", "title", "description", "price"):
                col = mp.get(fld)
                row[f"{fld}_{side}"] = _clean_str(rec[col]) if col and col in rec.index else ""
        rows.append(row)
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def prepare_pair_table(
    input_path: Path,
    *,
    column_map: dict | None = None,
    max_description_chars: int | None = None,
) -> pd.DataFrame:
    """Convert any pre-paired table (Billiger.de, WDC Products, CSV/JSON/PKL) to canonical format."""
    pairs = load_pairs(input_path, column_map=column_map, max_description_chars=max_description_chars)
    rows = []
    for p in pairs:
        rows.append({
            "pair_id": p.pair_id,
            "label": int(p.label),
            "id_left": p.left.record_id,
            "brand_left": p.left.brand,
            "title_left": p.left.name,
            "description_left": p.left.description,
            "price_left": p.left.price,
            "id_right": p.right.record_id,
            "brand_right": p.right.brand,
            "title_right": p.right.name,
            "description_right": p.right.description,
            "price_right": p.right.price,
        })
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


# ---------------------------------------------------------------- Bundle Writer & Attack Export

def write_dataset_bundle(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    name: str,
    domain: str,
    fmt: str,
    source: str = "",
    notes: str = "",
    export_attacks: bool = False,
    attack_transforms: str = "all",
    attack_seed: int = 42,
    attack_n_pos: int | None = None,
    attack_n_neg: int | None = None,
) -> dict:
    """Write canonical pairs.csv + dataset_card.json (+ optional attacked_pairs.csv)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df[CANONICAL_COLUMNS].copy()
    pairs_path = out_dir / "pairs.csv"
    df.to_csv(pairs_path, index=False)

    n_pairs = len(df)
    n_matches = int((df["label"] == 1).sum())
    n_non_matches = int((df["label"] == 0).sum())
    with_codes = sum(
        _has_model_code(r.title_left) or _has_model_code(r.title_right)
        for r in df.itertuples(index=False)
    )

    card: dict[str, object] = {
        "name": name,
        "domain": domain,
        "format": fmt,
        "source": source,
        "notes": notes,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {"pairs": "pairs.csv"},
        "schema": CANONICAL_COLUMNS,
        "stats": {
            "n_pairs": n_pairs,
            "n_matches": n_matches,
            "n_non_matches": n_non_matches,
            "match_ratio": round(n_matches / n_pairs, 4) if n_pairs else 0.0,
            "pairs_with_model_codes": with_codes,
            "pct_with_model_codes": round(with_codes / n_pairs, 4) if n_pairs else 0.0,
        },
        "sha256_pairs_csv": _sha256_file(pairs_path),
    }

    if export_attacks and n_pairs > 0:
        set_domain(domain)
        pairs: list[Pair] = load_pairs(pairs_path, n_pos=attack_n_pos, n_neg=attack_n_neg, seed=attack_seed,
                                       max_description_chars=None)
        names = default_transforms(1) if attack_transforms == "all" else [t.strip() for t in attack_transforms.split(",") if t.strip()]
        cases = [c for c in generate_attacks(pairs, names, variants=1, seed=attack_seed) if c.valid]
        arows = []
        for c in cases:
            arows.append({
                "case_id": c.case_id,
                "original_pair_id": c.original.pair_id,
                "transform": c.transform,
                "variant": c.variant,
                "label": int(c.original.label),
                "id_left": c.attacked.left.record_id,
                "brand_left": c.attacked.left.brand,
                "title_left": c.attacked.left.name,
                "description_left": c.attacked.left.description,
                "price_left": c.attacked.left.price,
                "id_right": c.attacked.right.record_id,
                "brand_right": c.attacked.right.brand,
                "title_right": c.attacked.right.name,
                "description_right": c.attacked.right.description,
                "price_right": c.attacked.right.price,
            })
        attacked_path = out_dir / "attacked_pairs.csv"
        pd.DataFrame(arows).to_csv(attacked_path, index=False)
        card["files"]["attacked_pairs"] = "attacked_pairs.csv"
        card["attack_export"] = {
            "seed": attack_seed,
            "transforms": names,
            "n_valid_attacked_pairs": len(arows),
            "sha256_attacked_pairs_csv": _sha256_file(attacked_path),
        }

    card_path = out_dir / "dataset_card.json"
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return card


def write_catalog_markdown(cards: list[dict], out_path: Path) -> None:
    """Write a shareable Markdown catalog summarizing all prepared datasets."""
    rows = []
    for c in cards:
        st = c["stats"]
        atk = c.get("attack_export", {})
        rows.append({
            "dataset": c["name"],
            "domain": c["domain"],
            "format": c["format"],
            "pairs": st["n_pairs"],
            "matches": st["n_matches"],
            "non_matches": st["n_non_matches"],
            "with_model_codes": f"{st['pairs_with_model_codes']} ({st['pct_with_model_codes']*100:.0f}%)",
            "attacked_export": atk.get("n_valid_attacked_pairs", 0),
        })
    df = pd.DataFrame(rows)
    try:
        tbl = df.to_markdown(index=False)
    except ImportError:
        tbl = "```\n" + df.to_string(index=False) + "\n```"

    lines = [
        "# RoDaLi Shared Dataset Catalog",
        "",
        "Every prepared dataset lives in its own folder under `data/processed/<name>/` and follows the",
        "**same canonical CSV schema** (`pairs.csv`) plus a machine-readable `dataset_card.json`",
        "(and optional validated `attacked_pairs.csv` for System teams to evaluate robustness).",
        "",
        "## Canonical Columns (`pairs.csv`)",
        "",
        "`" + ", ".join(CANONICAL_COLUMNS) + "`",
        "",
        "## Available Prepared Datasets",
        "",
        tbl,
        "",
        "## How to Add a New Dataset",
        "",
        "Add an entry to `data/datasets.json` (format: `hpi_tsv`, `two_table`, or `pair_table`) and run:",
        "",
        "```bash",
        "python -m src.prepare_data --from-registry data/datasets.json --all",
        "```",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- CLI

def _run_entry(entry: dict, root: Path, export_attacks_override: bool = False) -> dict | None:
    fmt = entry["format"]
    inp = root / entry["input"]
    if not inp.exists():
        print(f"SKIP '{entry['name']}': input path not found ({inp})")
        return None

    if fmt == "hpi_tsv":
        df = prepare_hpi_tsv(
            inp,
            domain=entry.get("domain", "cd"),
            records_file=entry.get("records_file"),
            dpl_file=entry.get("dpl_file"),
            ndpl_file=entry.get("ndpl_file"),
            include_category=entry.get("include_category", True),
        )
    elif fmt == "two_table":
        df = prepare_two_table(
            inp,
            table_a=entry.get("table_a", "tableA.csv"),
            table_b=entry.get("table_b", "tableB.csv"),
            pairs_file=entry.get("pairs_file", "test.csv"),
            column_map=entry.get("column_map"),
        )
    elif fmt == "pair_table":
        df = prepare_pair_table(inp, column_map=entry.get("column_map"))
    else:
        raise ValueError(f"Unknown dataset format: {fmt}")

    out_dir = root / entry.get("out", f"data/processed/{entry['name']}")
    do_export = export_attacks_override or bool(entry.get("export_attacks", False))
    card = write_dataset_bundle(
        df,
        out_dir,
        name=entry["name"],
        domain=entry.get("domain", "product"),
        fmt=fmt,
        source=entry.get("source", str(entry["input"])),
        notes=entry.get("notes", ""),
        export_attacks=do_export,
        attack_transforms=entry.get("attack_transforms", "all"),
        attack_seed=int(entry.get("attack_seed", 42)),
        attack_n_pos=entry.get("attack_n_pos"),
        attack_n_neg=entry.get("attack_n_neg"),
    )
    st = card["stats"]
    print(f"Prepared '{entry['name']}' -> {out_dir}/ ({st['n_pairs']} pairs: {st['n_matches']} pos / {st['n_non_matches']} neg)")
    return card


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-registry", default=None, help="JSON registry listing datasets (e.g. data/datasets.json)")
    ap.add_argument("--all", action="store_true", help="prepare all available datasets from the registry")
    ap.add_argument("--only", default=None, help="comma-separated dataset names from the registry to prepare")
    ap.add_argument("--format", choices=["hpi_tsv", "two_table", "pair_table"], default=None)
    ap.add_argument("--input", default=None, help="input file or folder")
    ap.add_argument("--name", default=None, help="dataset name")
    ap.add_argument("--domain", choices=["product", "cd"], default="product")
    ap.add_argument("--out", default=None, help="output folder (default: data/processed/<name>)")
    ap.add_argument("--source", default="", help="source URL or citation stored in dataset_card.json")
    ap.add_argument("--export-attacks", action="store_true", help="also generate shareable attacked_pairs.csv")
    ap.add_argument("--attack-transforms", default="all", help="transforms for --export-attacks")
    ap.add_argument("--table-a", default="tableA.csv")
    ap.add_argument("--table-b", default="tableB.csv")
    ap.add_argument("--pairs-file", default="test.csv")
    ap.add_argument("--catalog-out", default="data/processed/CATALOG.md", help="Markdown catalog path (registry mode)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.from_registry:
        reg_path = Path(args.from_registry)
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        entries = reg["datasets"] if isinstance(reg, dict) else reg
        root = Path(".")
        wanted = None
        if args.only:
            wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        elif not args.all:
            raise ValueError("Pass --all or --only <names> when using --from-registry")

        cards = []
        for entry in entries:
            if wanted is not None and entry["name"] not in wanted:
                continue
            card = _run_entry(entry, root, export_attacks_override=args.export_attacks)
            if card is not None:
                cards.append(card)
        if cards and args.catalog_out:
            write_catalog_markdown(cards, Path(args.catalog_out))
            print(f"Catalog written to {args.catalog_out}")
        return 0

    if not (args.format and args.input and args.name):
        raise ValueError("Specify either --from-registry OR --format, --input, and --name")

    entry = {
        "name": args.name,
        "format": args.format,
        "input": args.input,
        "domain": args.domain,
        "out": args.out or f"data/processed/{args.name}",
        "source": args.source or args.input,
        "table_a": args.table_a,
        "table_b": args.table_b,
        "pairs_file": args.pairs_file,
        "export_attacks": args.export_attacks,
        "attack_transforms": args.attack_transforms,
    }
    _run_entry(entry, Path("."))
    return 0


if __name__ == "__main__":
    sys.exit(main())

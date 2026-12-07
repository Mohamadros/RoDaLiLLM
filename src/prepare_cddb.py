"""Convert the HPI freeDB CD dataset into the pair format used by this project.

Download these three files from
https://hpi.de/naumann/projects/repeatability/datasets/cd-datasets.html
into data/raw/cddb/ :

    cddb.tsv        records  (artist, category, genre, title, tracks, year, id)
    cddb_DPL.tsv    gold standard duplicates      (id1, id2)  -> label 1
    cddb_NDPL.tsv   gold standard non-duplicates  (id1, id2)  -> label 0

Then run:
    python -m src.prepare_cddb --raw data/raw/cddb --out data/processed/cddb_pairs.csv

Mapping to the generic record fields: artist -> brand, title -> name,
genre / category / year / tracks -> description, price stays empty.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                       encoding="utf-8", encoding_errors="replace")


def clean_tracks(tracks: str) -> list[str]:
    return [t.strip() for t in tracks.split("|") if t.strip()]


def describe(row: pd.Series, include_category: bool = True) -> str:
    parts = []
    if row.get("genre"):
        parts.append(f"Genre: {row['genre']}")
    if include_category and row.get("category"):
        parts.append(f"freeDB category: {row['category']}")
    if row.get("year"):
        parts.append(f"Year: {row['year']}")
    tracks = clean_tracks(row.get("tracks", ""))
    if tracks:
        parts.append(f"Tracks ({len(tracks)}): " + " | ".join(tracks))
    return "; ".join(parts)


def build_pairs(raw_dir: Path, include_category: bool = True) -> pd.DataFrame:
    records = read_tsv(raw_dir / "cddb.tsv")
    records["id"] = records["id"].str.strip()
    by_id = records.set_index("id")

    frames = []
    for fname, label in (("cddb_DPL.tsv", 1), ("cddb_NDPL.tsv", 0)):
        df = read_tsv(raw_dir / fname)
        df.columns = [c.strip().strip('"') for c in df.columns]
        df["label"] = label
        frames.append(df[["id1", "id2", "label"]])
    pairs = pd.concat(frames, ignore_index=True)
    pairs["id1"] = pairs["id1"].str.strip()
    pairs["id2"] = pairs["id2"].str.strip()

    missing = ~pairs["id1"].isin(by_id.index) | ~pairs["id2"].isin(by_id.index)
    if missing.any():
        print(f"WARNING: {int(missing.sum())} pairs reference unknown ids and are skipped")
        pairs = pairs[~missing]

    rows = []
    for _, p in pairs.iterrows():
        row = {"pair_id": f"{p.id1}#{p.id2}", "label": p.label}
        for side, rid in (("left", p.id1), ("right", p.id2)):
            rec = by_id.loc[rid]
            row[f"id_{side}"] = rid
            row[f"brand_{side}"] = rec.get("artist", "")
            row[f"title_{side}"] = rec.get("title", "")
            row[f"description_{side}"] = describe(rec, include_category)
            row[f"price_{side}"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/cddb", help="folder with cddb.tsv, cddb_DPL.tsv, cddb_NDPL.tsv")
    ap.add_argument("--out", default="data/processed/cddb_pairs.csv")
    ap.add_argument("--no-category", action="store_true",
                    help="leave out the freeDB category (an upload bucket, often unrelated to the genre)")
    args = ap.parse_args(argv)

    pairs = build_pairs(Path(args.raw), include_category=not args.no_category)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out, index=False)
    print(f"Wrote {len(pairs)} pairs ({int(pairs['label'].sum())} duplicates, "
          f"{int((pairs['label'] == 0).sum())} non-duplicates) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

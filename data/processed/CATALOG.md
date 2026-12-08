# RoDaLi Shared Dataset Catalog

Every prepared dataset lives in its own folder under `data/processed/<name>/` and follows the
**same canonical CSV schema** (`pairs.csv`) plus a machine-readable `dataset_card.json`
(and optional validated `attacked_pairs.csv` for System teams to evaluate robustness).

## Canonical Columns (`pairs.csv`)

`pair_id, label, id_left, brand_left, title_left, description_left, price_left, id_right, brand_right, title_right, description_right, price_right`

## Available Prepared Datasets

| dataset             | domain   | format     |   pairs |   matches |   non_matches | with_model_codes   |   attacked_export |
|:--------------------|:---------|:-----------|--------:|----------:|--------------:|:-------------------|------------------:|
| cddb                | cd       | hpi_tsv    |    3300 |       300 |          3000 | 352 (11%)          |               225 |
| model_code_products | product  | pair_table |      30 |        15 |            15 | 30 (100%)          |                59 |
| sample_products     | product  | pair_table |      16 |         8 |             8 | 4 (25%)            |                 0 |

## How to Add a New Dataset

Add an entry to `data/datasets.json` (format: `hpi_tsv`, `two_table`, or `pair_table`) and run:

```bash
python -m src.prepare_data --from-registry data/datasets.json --all
```

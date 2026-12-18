import random
from pathlib import Path

import pandas as pd
import pytest

from src.attack_generator import default_transforms, generate_attacks
from src.evaluate import confusion_metrics
from src.llm_matcher import parse_answer
from src.load_data import Pair, Record, load_pairs
from src.run_experiment import main
from src.transformations import get_transform, numbers, validate

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_pairs.csv"


def test_loader_detects_columns_and_samples():
    pairs = load_pairs(SAMPLE)
    assert len(pairs) == 16 and sum(p.label for p in pairs) == 8
    assert pairs[0].left.name and pairs[0].right.brand
    sub = load_pairs(SAMPLE, n_pos=3, n_neg=2, seed=1)
    assert sum(p.label for p in sub) == 3 and len(sub) == 5


@pytest.mark.parametrize("text,expected", [
    ("YES", 1), ("No.", 0), (" yes, they match", 1), ("Ja", 1), ("NEIN", 0), ("maybe", None), ("", None)])
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_numbers_treats_decimal_comma_as_equal():
    assert numbers("1,7 l") == numbers("1.7 L")


def test_positive_transforms_never_add_or_change_numbers():
    pairs = [p for p in load_pairs(SAMPLE) if p.label == 1]
    names = default_transforms(combos=2)
    cases = generate_attacks(pairs, names, variants=3, seed=7)
    assert cases, "expected some attacks"
    for c in cases:
        if c.valid:
            assert not (numbers(f"{c.attacked.right.name} {c.attacked.right.description}")
                        - numbers(f"{c.original.right.name} {c.original.right.description}"))


def test_validator_rejects_changed_size():
    left = Record(brand="X", name="Shoe Grey 43")
    pair = Pair("p", left, left.with_(name="Shoe grey 43"), 1)
    bad = Pair("p", left, left.with_(name="Shoe grey 44"), 1)
    assert validate(pair, pair)[0]
    assert not validate(pair, bad)[0]


def test_validator_rejects_negative_that_loses_difference():
    pair = Pair("n", Record(name="Lamp", description="160 cm"), Record(name="Lamp", description="180 cm"), 0)
    attacked = get_transform("neg_drop_description_both")(pair, random.Random(0))
    ok, reason = validate(pair, attacked)
    assert not ok


def test_metrics():
    m = confusion_metrics([1, 1, 0, 0], [1, 0, 1, None])
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["invalid"]) == (1, 1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_end_to_end_mock(tmp_path):
    out = tmp_path / "run"
    rc = main(["--data", str(SAMPLE), "--backend", "mock", "--out", str(out),
               "--cache", str(tmp_path / "cache.jsonl"), "--combos", "2", "--workers", "1"])
    assert rc == 0
    for f in ["baseline.csv", "attacks.csv", "attack_summary.csv", "summary.md", "config.json"]:
        assert (out / f).exists()
    attacks = pd.read_csv(out / "attacks.csv")
    assert attacks["valid"].any()
    # second run must be fully served from cache and give identical predictions
    rc = main(["--data", str(SAMPLE), "--backend", "mock", "--out", str(tmp_path / "run2"),
               "--cache", str(tmp_path / "cache.jsonl"), "--combos", "2", "--workers", "1"])
    a2 = pd.read_csv(tmp_path / "run2" / "attacks.csv")
    assert attacks["attacked_pred"].equals(a2["attacked_pred"])


# ---------------------------------------------------------------- CD dataset (HPI freeDB)
from src.llm_matcher import build_prompt
from src.prepare_cddb import build_pairs

CDDB = Path(__file__).resolve().parent / "fixtures" / "cddb"


def test_prepare_cddb_builds_labelled_pairs(tmp_path):
    df = build_pairs(CDDB)
    assert len(df) == 3 and df["label"].tolist() == [1, 0, 0]
    first = df.iloc[0]
    assert first["brand_left"] == "Backstreet Boys" and first["title_right"] == "Millenium"
    assert "Tracks (3)" in first["description_left"]  # trailing empty pipes removed
    out = tmp_path / "cddb_pairs.csv"
    df.to_csv(out, index=False)
    pairs = load_pairs(out)
    assert {p.label for p in pairs} == {0, 1}


def test_cd_prompt_uses_cd_wording():
    df = build_pairs(CDDB)
    out_pairs = df.to_dict("records")
    left = Record(brand=out_pairs[0]["brand_left"], name=out_pairs[0]["title_left"])
    prompt = build_prompt("rule_guided", left, left, domain="cd")
    assert "Artist: Backstreet Boys" in prompt and "Record 2:" in prompt and "CD" in prompt


def test_end_to_end_mock_cd(tmp_path):
    csv = tmp_path / "cddb_pairs.csv"
    build_pairs(CDDB).to_csv(csv, index=False)
    rc = main(["--data", str(csv), "--backend", "mock", "--domain", "cd", "--out", str(tmp_path / "cd"),
               "--cache", str(tmp_path / "c.jsonl"), "--workers", "1"])
    assert rc == 0
    attacks = pd.read_csv(tmp_path / "cd" / "attacks.csv")
    assert attacks["attacked_left"].str.contains("Artist:").any()
    # cd1 vs cd2 must never be merged by a negative transformation
    neg = attacks[(attacks["label"] == 0) & attacks["valid"]]
    assert not neg["attacked_left"].eq(neg["attacked_right"]).any()


def test_env_file_flag_loads_custom_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    env_file = tmp_path / ".env.custom"
    env_file.write_text("LLM_MODEL=meta-llama-3.1-8b-instruct\n", encoding="utf-8")
    out = tmp_path / "env_run"
    rc = main(["--data", str(SAMPLE), "--backend", "mock", "--env-file", str(env_file),
               "--out", str(out), "--skip-attacks", "--cache", str(tmp_path / "c.jsonl"),
               "--n-pos", "2", "--n-neg", "2", "--workers", "1"])
    assert rc == 0
    import os
    assert os.environ.get("LLM_MODEL") == "meta-llama-3.1-8b-instruct"


def test_all_prompts_build_for_both_domains():
    from src.llm_matcher import PROMPT_NAMES, system_message
    rec = Record(brand="Sony", name="Sony WH-1000XM4 Black")
    for domain in ("product", "cd"):
        for pname in PROMPT_NAMES:
            txt = build_prompt(pname, rec, rec, domain=domain)
            assert "Sony WH-1000XM4 Black" in txt
            assert system_message(pname)
    assert "1-2 sentence" in system_message("cot")
    assert "one word" in system_message("typo_tolerant")


def test_prompt_ablation_end_to_end_mock(tmp_path):
    from src.prompt_ablation import main as ablation_main
    out = tmp_path / "ablation"
    rc = ablation_main([
        "--data", str(SAMPLE),
        "--backend", "mock",
        "--prompts", "simple,rule_guided,typo_tolerant,few_shot",
        "--transforms", "typo,case_noise,neg_lowercase_both",
        "--out", str(out),
        "--cache", str(tmp_path / "c.jsonl"),
        "--workers", "1",
    ])
    assert rc == 0
    for f in ["baseline_comparison.csv", "flip_rate_matrix.csv", "ablation_summary.md"]:
        assert (out / f).exists()
    bdf = pd.read_csv(out / "baseline_comparison.csv")
    assert len(bdf) == 5  # 4 prompts + edit_distance baseline
    mdf = pd.read_csv(out / "flip_rate_matrix.csv")
    assert "diagnosis" in mdf.columns and "edit_distance" in mdf.columns and "typo" in set(mdf["transform"])
    assert (out / "llm_only_failures.csv").exists()


def test_model_code_detection_and_typos():
    from src.transformations import code_format, code_letter_typo, code_swap, is_model_code
    assert is_model_code("WH-1000XM4")
    assert is_model_code("PX20")
    assert is_model_code("GSR-18V-55")
    assert not is_model_code("160cm")
    assert not is_model_code("20000mAh")
    assert not is_model_code("18V")
    assert not is_model_code("Headphones")

    rec = Record(brand="Sony", name="Sony WH-1000XM4 Wireless Headphones Black")
    t1 = code_letter_typo(rec, random.Random(1))
    assert t1 is not None and t1.name != rec.name
    assert numbers(t1.name) == numbers(rec.name)  # digits preserved!

    t2 = code_swap(rec, random.Random(1))
    assert t2 is not None and t2.name != rec.name
    assert numbers(t2.name) == numbers(rec.name)

    t3 = code_format(rec, random.Random(1))
    assert t3 is not None and "WH1000XM4" in t3.name


def test_edit_distance_matcher_handles_model_code_typo_vs_real_variant():
    from src.edit_distance_matcher import EditDistanceMatcher
    matcher = EditDistanceMatcher(threshold=0.72)
    base = Record(brand="Sony", name="Sony WH-1000XM4 Wireless Headphones Black")
    typo_variant = Record(brand="Sony", name="Sony WH-1000XN4 Wireless Headphones Black")
    next_gen = Record(brand="Sony", name="Sony WH-1000XM5 Wireless Headphones Black")
    assert matcher.predict_records(base, typo_variant)["pred"] == 1
    assert matcher.predict_records(base, next_gen)["pred"] == 0


def test_prepare_data_all_three_adapters_and_registry(tmp_path):
    import json
    from src.prepare_data import CANONICAL_COLUMNS, main as prep_main

    # 1. hpi_tsv adapter (using cddb fixture) + attack export
    out_cddb = tmp_path / "out_cddb"
    rc = prep_main([
        "--format", "hpi_tsv", "--input", str(CDDB), "--name", "cddb_test",
        "--domain", "cd", "--out", str(out_cddb), "--export-attacks",
        "--attack-transforms", "typo,case_noise",
    ])
    assert rc == 0
    df_cd = pd.read_csv(out_cddb / "pairs.csv")
    assert list(df_cd.columns) == CANONICAL_COLUMNS and len(df_cd) == 3
    card = json.loads((out_cddb / "dataset_card.json").read_text(encoding="utf-8"))
    assert card["stats"]["n_matches"] == 1 and "attacked_pairs" in card["files"]
    assert (out_cddb / "attacked_pairs.csv").exists()

    # 2. two_table adapter (Magellan / Abt-Buy layout)
    tt_dir = tmp_path / "abt_buy"
    tt_dir.mkdir()
    (tt_dir / "tableA.csv").write_text(
        "id,brand,name,description,price\n"
        "a1,Sony,Sony WH-1000XM4 Black,ANC Headphones,279\n"
        "a2,Sony,Sony WH-1000XM5 Black,ANC Headphones,349\n",
        encoding="utf-8",
    )
    (tt_dir / "tableB.csv").write_text(
        "id,brand,name,description,price\n"
        "b1,Sony,Sony WH-1000XM4 Wireless Black,Over-ear ANC,269\n",
        encoding="utf-8",
    )
    (tt_dir / "test.csv").write_text("ltable_id,rtable_id,label\na1,b1,1\na2,b1,0\n", encoding="utf-8")

    out_tt = tmp_path / "out_tt"
    rc = prep_main([
        "--format", "two_table", "--input", str(tt_dir), "--name", "abt_buy_mini",
        "--domain", "product", "--out", str(out_tt),
    ])
    assert rc == 0
    df_tt = pd.read_csv(out_tt / "pairs.csv")
    assert len(df_tt) == 2 and df_tt["label"].tolist() == [1, 0]
    card_tt = json.loads((out_tt / "dataset_card.json").read_text(encoding="utf-8"))
    assert card_tt["stats"]["pairs_with_model_codes"] == 2

    # 3. Registry mode with pair_table + catalog output
    reg_path = tmp_path / "datasets.json"
    reg_path.write_text(json.dumps({
        "datasets": [
            {"name": "sample_mini", "format": "pair_table", "domain": "product",
             "input": str(SAMPLE), "out": str(tmp_path / "reg_out")},
            {"name": "missing_ds", "format": "pair_table", "domain": "product",
             "input": str(tmp_path / "does_not_exist.csv"), "out": str(tmp_path / "skip_out")},
        ]
    }), encoding="utf-8")
    cat_path = tmp_path / "CATALOG.md"
    rc = prep_main(["--from-registry", str(reg_path), "--all", "--catalog-out", str(cat_path)])
    assert rc == 0
    assert (tmp_path / "reg_out" / "pairs.csv").exists()
    assert cat_path.exists() and "sample_mini" in cat_path.read_text(encoding="utf-8")


def test_hybrid_code_sensor_and_matcher(tmp_path):
    from src.hybrid_matcher import HybridMatcher, analyze_pair_codes, build_hybrid_prompt
    from src.llm_matcher import MockMatcher, ResponseCache

    base = Record(brand="Sony", name="Sony WH-1000XM4 Wireless Headphones Black")
    typo_1 = Record(brand="Sony", name="Sony WH-1000XN4 Wireless Headphones Black")
    swap_1 = Record(brand="Dell", name="Dell PXS-9340 Laptop 16GB 512GB")
    dell_orig = Record(brand="Dell", name="Dell XPS-9340 Laptop 16GB 512GB")
    next_gen = Record(brand="Sony", name="Sony WH-1000XM5 Wireless Headphones Black")
    fmt_diff = Record(brand="Sony", name="Sony WH1000XM4 Wireless Headphones Black")

    h_typo = analyze_pair_codes(base, typo_1)
    assert "edit_distance=1" in h_typo and "ALL digits identical" in h_typo

    h_swap = analyze_pair_codes(dell_orig, swap_1)
    assert "adjacent letter swap" in h_swap and "ALL digits identical" in h_swap

    h_gen = analyze_pair_codes(base, next_gen)
    assert "DIGITS DIFFER" in h_gen and "DIFFERENT model/generation" in h_gen

    h_fmt = analyze_pair_codes(base, fmt_diff)
    assert "IDENTICAL after ignoring hyphens/spaces" in h_fmt

    prompt = build_hybrid_prompt("few_shot", base, typo_1, domain="product")
    assert "Automated Character & Numeric Check" in prompt
    assert prompt.endswith("\n\nAnswer:")

    cache = ResponseCache(tmp_path / "hcache.jsonl")
    hm = HybridMatcher(MockMatcher(prompt_name="few_shot", cache=cache, domain="product"))
    assert hm.model.startswith("hybrid+")
    r1 = hm.predict_records(base, typo_1)
    r2 = hm.predict_records(base, typo_1)
    assert r1["pred"] in (0, 1) and r2["cached"] is True

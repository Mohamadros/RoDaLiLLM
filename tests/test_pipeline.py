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

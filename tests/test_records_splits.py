import json
from pathlib import Path

import pytest
import yaml

from srs.bench import splits
from srs.records import Criteria, Decision, Record, field_names, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_roundtrip_and_empty_abstract_is_missing(tmp_path):
    p = tmp_path / "r.jsonl"
    write_jsonl(p, [Record("rev", "1", title="t", abstract="   ", label=1)])
    (r,) = list(read_jsonl(p, Record))
    assert r.abstract is None and r.label == 1


def test_unknown_field_is_loud(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"review_id": "a", "record_id": "1", "surprise": 1}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        list(read_jsonl(p, Record))


@pytest.mark.parametrize("bad", [True, 2, -1])
def test_bad_labels(bad):
    with pytest.raises(ValueError):
        Record("a", "1", label=bad).validate()


def test_decision_validation():
    with pytest.raises(ValueError):
        Decision("a", "1", "L1_rct", "INCLUDE").validate()   # INCLUDE is never automatic
    with pytest.raises(ValueError):
        Decision("a", "1", "L1_rct", "EXCLUDE", score=1.5).validate()


def test_json_schemas_match_dataclasses():
    for cls, name in [(Record, "record"), (Criteria, "criteria"), (Decision, "decision")]:
        schema = json.loads((ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))
        assert sorted(schema["properties"]) == sorted(field_names(cls)), name


def test_split_constants_match_protocol():
    proto = yaml.safe_load((ROOT / "protocol" / "protocol.yaml").read_text(encoding="utf-8"))
    assert proto["split_salt"] == splits.SALT
    assert proto["splits"]["synergy"]["n_calibration"] == splits.N_CALIBRATION


def test_synergy_split_deterministic_and_disjoint():
    names = [f"R{i}" for i in range(26)]
    a, b = splits.synergy_split(names), splits.synergy_split(list(reversed(names)))
    assert a == b
    assert len(a["calibration"]) == 6 and len(a["test"]) == 20
    assert not set(a["calibration"]) & set(a["test"])


def test_corpus_split_proportions():
    from collections import Counter
    c = Counter(splits.corpus_split("chan", str(i)) for i in range(5000))
    assert 0.77 < c["train"] / 5000 < 0.83
    assert 0.08 < c["validation"] / 5000 < 0.12

import json
from dataclasses import asdict

import pytest

from scripts import build_p70_pairs as b
from srs.records import Criteria, Record


def _w(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _rec(rid, i, label, pmid, abstract="a"):
    return asdict(Record(review_id=rid, record_id=f"r{i}", title="t", abstract=abstract, pmid=pmid, label=label))


@pytest.fixture
def world(tmp_path):
    pools, cal = tmp_path / "pools", tmp_path / "cal"
    pools.mkdir(), cal.mkdir()
    rows = [_rec("p70:A", i, 1, f"1{i}") for i in range(3)]
    rows += [_rec("p70:A", 10 + i, 0, f"2{i}") for i in range(40)]
    rows.append(_rec("p70:A", 99, 0, "LEAKCAL"))
    rows.append(_rec("p70:A", 98, 1, "LEAKLINK"))
    rows.append(_rec("p70:A", 97, 1, "x", abstract=None))
    _w(pools / "p70%3AA.jsonl", rows)
    _w(pools / "p70%3AB.jsonl", [_rec("p70:B", 0, 0, "50")])          # no include -> dropped
    _w(cal / "p70%3AC.jsonl", [_rec("p70:C", 0, 0, "LEAKCAL")])
    _w(tmp_path / "crit.jsonl", [asdict(Criteria(review_id=r, question="q")) for r in ("p70:A", "p70:B", "p70:C", "p70:D")])
    _w(tmp_path / "links.jsonl", [{"review_id": "p70:D", "pmid": "LEAKLINK", "confidence": "low"}])
    split = {"train": ["p70:A", "p70:B"], "calibration": ["p70:C"], "test": ["p70:D"]}
    return tmp_path, pools, cal, split


def test_build_applies_d5_rules(world):
    tmp, pools, cal, split = world
    m = b.build(pools, tmp / "crit.jsonl", tmp / "links.jsonl", split, cal, tmp / "out")
    rows = [json.loads(l) for l in open(tmp / "out" / "pairs.jsonl", encoding="utf-8")]
    pmids = {r["record"]["pmid"] for r in rows}
    assert "LEAKCAL" not in pmids and "LEAKLINK" not in pmids      # leakage dropped
    assert m["counts"]["dropped_leak"] == 2
    assert sum(r["label"] for r in rows) == 3                       # includes w/ abstract only
    assert sum(1 - r["label"] for r in rows) == 20                  # max(MIN_NEG, 3*3)
    assert m["counts"]["dropped_no_include"] == ["p70:B"]
    assert all(set(r) == {"review_id", "criteria", "record", "label"} for r in rows)


def test_build_is_deterministic(world):
    tmp, pools, cal, split = world
    a = b.build(pools, tmp / "crit.jsonl", tmp / "links.jsonl", split, cal, tmp / "o1")
    c = b.build(pools, tmp / "crit.jsonl", tmp / "links.jsonl", split, cal, tmp / "o2")
    assert a["pairs_sha256"] == c["pairs_sha256"]


def test_refuses_non_train_pool(world):
    tmp, pools, cal, split = world
    _w(pools / "p70%3AD.jsonl", [_rec("p70:D", 0, 1, "9")])
    with pytest.raises(SystemExit, match="non-train"):
        b.build(pools, tmp / "crit.jsonl", tmp / "links.jsonl", split, cal, tmp / "out")


def test_refuses_cochrane_marker(world):
    tmp, pools, cal, split = world
    _w(tmp / "crit.jsonl", [asdict(Criteria(review_id=r, question="SELECTION CRITERIA: x")) for r in ("p70:A", "p70:B")])
    with pytest.raises(SystemExit, match="Cochrane"):
        b.build(pools, tmp / "crit.jsonl", tmp / "links.jsonl", split, cal, tmp / "out")

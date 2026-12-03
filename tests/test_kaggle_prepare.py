import json

import pytest

from scripts import kaggle_prepare as kp


def write_pairs(path, criteria):
    rec = {"review_id": "chan:CD1", "record_id": "1", "title": "t", "abstract": "a", "label": 1}
    path.write_text(json.dumps({"review_id": "chan:CD1", "criteria": criteria, "record": rec,
                                "label": 1}) + "\n", encoding="utf-8")


def base(**kw):
    c = {"review_id": "chan:CD1", "question": "Aspirin for migraine", "population": "migraine",
         "intervention": "Aspirin", "comparator": "", "outcomes": "", "design": "RCT", "other": "",
         "source": "x"}
    c.update(kw)
    return c


def test_public_title_derived_criteria_pass(tmp_path):
    p = tmp_path / "pairs.jsonl"
    write_pairs(p, base())
    assert kp.check_public(p) == 1


@pytest.mark.parametrize("kw", [
    {"other": "Selection criteria: RCTs of adults"},          # the ingested Chan criteria shape
    {"question": "Aspirin for migraine OBJECTIVES to assess"},
    {"question": "Background: migraine is common"},
])
def test_cochrane_text_is_refused(tmp_path, kw):
    p = tmp_path / "pairs.jsonl"
    write_pairs(p, base(**kw))
    with pytest.raises(SystemExit, match="REFUSED"):
        kp.check_public(p)


def test_missing_token_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(kp.Path, "home", lambda: tmp_path)
    with pytest.raises(SystemExit, match="not found"):
        kp.username()


def test_members_dataset_starts_from_trained_members(tmp_path):
    pairs = tmp_path / "pairs"
    pairs.mkdir()
    write_pairs(pairs / "pairs.jsonl", base())
    (pairs / "split.json").write_text(json.dumps({"train": ["chan:CD1"], "validation": []}), encoding="utf-8")
    work = tmp_path / "work"
    kp.main(["--pairs-dir", str(pairs), "--work", str(work), "--user", "u", "--slug", "p",
             "--kernel-slug", "k", "--members-dataset", "m", "--max-steps", "3000", "--learning-rate", "1e-5"])
    run = json.loads((work / "dataset" / "run.json").read_text(encoding="utf-8"))
    assert run["max_steps"] == 3000 and run["learning_rate"] == 1e-5
    assert [m["checkpoint"] for m in run["members"]] == ["dataset:biomedbert", "dataset:biolinkbert"]
    meta = json.loads((work / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_sources"] == ["u/p", "u/m"] and meta["is_private"] is True

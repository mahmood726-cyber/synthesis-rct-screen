import json
import re
import subprocess
import sys

import pytest

from srs.bench import evaluate, metrics
from srs.records import Decision, Record, write_jsonl


@pytest.fixture
def inputs(tmp_path):
    records, decisions = [], []
    for rid, positives, misses in [("small", 9, 1), ("big", 20, 1), ("perfect", 5, 0),
                                   ("outside", 6, 6)]:
        for i in range(positives + 2):
            r = Record(rid, str(i), pmid=f"pmid-{rid}-{i}", label=int(i < positives))
            records.append(r)
            # The perfect review's landmark has no decision: it must count HUMAN.
            if (rid, i) == ("perfect", 0):
                continue
            route = "EXCLUDE" if i < misses or i == positives else "HUMAN"
            decisions.append(Decision(rid, str(i), "COMBINE", route))
    rp, dp, sp, lp = [tmp_path / name for name in ("records.jsonl", "decisions.jsonl", "splits.json", "landmarks.json")]
    write_jsonl(rp, records)
    write_jsonl(dp, decisions)
    sp.write_text(json.dumps({"calibration": ["small", "big", "perfect"], "test": ["small"]}), encoding="utf-8")
    lp.write_text(json.dumps({"small": "pmid-small-0", "big": "1", "perfect": "pmid-perfect-0",
                              "outside": "pmid-outside-0", "unlinked": {"another": "unresolved"}}), encoding="utf-8")
    return rp, dp, sp, lp, records, decisions


def report_for(inputs):
    rp, dp, sp, lp, *_ = inputs
    return evaluate.evaluate(rp, dp, sp, "calibration", lp)


def test_worst_case_small_stratum_and_statistics(inputs):
    report = report_for(inputs)
    assert report["worst_case"]["worst_review"] == {
        "review_id": "small", "recall": 8 / 9, "tp": 8, "n_included": 9, "misses": 1}
    small = report["small_stratum"]
    assert (small["n_reviews"], small["n_records"], small["n_included"]) == (2, 18, 14)
    assert small["n_reviews_with_any_miss"] == 1
    assert small["recall_pooled"]["x"] == 13
    conf = {"small": metrics.Confusion("small", tp=8, fn=1, tn=1, fp=1),
            "perfect": metrics.Confusion("perfect", tp=5, tn=1, fp=1, undecided=1)}
    expected = metrics.summarise(conf)
    assert small["recall_cluster_ci95"] == expected["recall_cluster_ci95"]
    assert small["recall_pooled"]["lower95_one_sided"] == expected["recall_pooled"]["lower95_one_sided"]
    assert small["per_review"] == expected["per_review"]
    assert report["recall_pooled"]["x"] == 32
    assert report["specificity_pooled"]["x"] == 3
    assert report["specificity_pooled"]["n"] == 6
    assert report["manual_fraction_pooled"]["x"] == 35
    assert report["manual_fraction_pooled"]["n"] == 40


def test_landmark_miss_missing_decision_and_split_scope(inputs):
    report = report_for(inputs)
    lm = report["landmarks"]
    assert [m["review_id"] for m in lm["misses"]] == ["small"]
    assert lm["n_missing_decisions_counted_as_human"] == 1
    assert lm["n_unlinked_input"] == 1
    assert lm["n_matched"] == 3
    assert report["n_undecided_counted_as_human"] == 1
    assert "outside" not in report["reviews"]
    assert report["n_reviews"] == 3 and report["n_records"] == 40
    assert any("perfect: recall is 100%" in flag for flag in report["flags"])
    assert next(m for m in lm["matches"] if m["review_id"] == "big")["matched_by"] == "record_id"


@pytest.mark.parametrize("directory", [False, True])
def test_cli_and_markdown(inputs, tmp_path, directory):
    rp, dp, sp, lp, records, _ = inputs
    if directory:
        rp = tmp_path / "per-review"
        for rid in {r.review_id for r in records}:
            write_jsonl(rp / f"{rid}.jsonl", [r for r in records if r.review_id == rid])
    output, md = tmp_path / "report.json", tmp_path / "report.md"
    result = subprocess.run([sys.executable, "-m", "srs.bench.evaluate", "--records", str(rp),
                             "--decisions", str(dp), "--split-file", str(sp), "--split-name", "calibration",
                             "--landmarks", str(lp), "--out", str(output), "--out-md", str(md)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["n_records"] == 40
    text = md.read_text(encoding="utf-8")
    for value in ("32/34 (94.12%)", "3/6 (50.00%)", "35/40 (87.50%)", "8/9 (88.89%)"):
        assert value in text
    assert re.search(r"\d+/\d+ \(\d+\.\d+%\)", text)
    assert "MISS: small" in text and "WORST-CASE" in text
    assert "N = included records" in text
    assert "defect to investigate" in text


@pytest.mark.parametrize("present", [[], ["PROTOCOL_SHA.txt"], ["THRESHOLDS_SHA.txt"]])
def test_refuse_test_split_before_reading_inputs(tmp_path, monkeypatch, capsys, present):
    protocol = tmp_path / "frozen"
    protocol.mkdir()
    monkeypatch.setattr(evaluate.splits, "PROTOCOL", protocol)
    for name in present:
        (protocol / name).write_text("synthetic-sha", encoding="utf-8")
    output, md = tmp_path / "report.json", tmp_path / "report.md"
    assert evaluate.main(["--records", "absent", "--decisions", "absent", "--split-file", "absent",
                          "--split-name", "test", "--out", str(output), "--out-md", str(md)]) == 3
    error = capsys.readouterr().err
    assert "REFUSED" in error and "frozen first" in error
    if "THRESHOLDS_SHA.txt" not in present:
        assert "protocol/THRESHOLDS_SHA.txt" in error
    assert not output.exists() and not md.exists()


def test_test_split_with_both_freeze_files(inputs, tmp_path, monkeypatch):
    protocol = tmp_path / "frozen"
    protocol.mkdir()
    monkeypatch.setattr(evaluate.splits, "PROTOCOL", protocol)
    for name in ("PROTOCOL_SHA.txt", "THRESHOLDS_SHA.txt"):
        (protocol / name).write_text("synthetic-sha", encoding="utf-8")
    rp, dp, sp, lp, *_ = inputs
    report = evaluate.evaluate(rp, dp, sp, "test", lp)
    assert report["n_reviews"] == 1
    assert report["meta"]["thresholds_sha"] == "synthetic-sha"


def test_final_routes_pmid_precedence_and_flags(tmp_path):
    rp, dp, sp, lp = [tmp_path / name for name in ("r.jsonl", "d.jsonl", "s.json", "l.json")]
    records = [Record("r", "target", pmid="other", label=1),
               Record("r", "actual", pmid="target", label=1),
               Record("r", "flagged", label=0), Record("r", "excluded", label=0)]
    decisions = [Decision("r", "target", "L1_rct", "EXCLUDE"),
                 Decision("r", "target", "COMBINE", "EXCLUDE"),
                 Decision("r", "target", "HUMAN", "HUMAN"),
                 Decision("r", "target", "L2_pico", "EXCLUDE"),
                 Decision("r", "actual", "L1_rct", "EXCLUDE"),
                 Decision("r", "actual", "L2_pico", "EXCLUDE"),
                 Decision("r", "flagged", "L1_rct", "EXCLUDE", flags=["uncertain"]),
                 Decision("r", "excluded", "L1_rct", "HUMAN"),
                 Decision("r", "excluded", "COMBINE", "EXCLUDE")]
    write_jsonl(rp, records)
    write_jsonl(dp, decisions)
    sp.write_text(json.dumps({"calibration": ["r"]}), encoding="utf-8")
    lp.write_text(json.dumps({"r": "target"}), encoding="utf-8")
    report = evaluate.evaluate(rp, dp, sp, "calibration", lp)
    assert report["reviews"]["r"] == {"tp": 1, "fn": 1, "tn": 1, "fp": 1, "undecided": 0}
    assert report["landmarks"]["misses"][0]["record_id"] == "actual"
    assert report["small_stratum"]["n_reviews"] == 0


def test_unmatched_and_no_landmarks_are_visible(inputs):
    rp, dp, sp, lp, *_ = inputs
    lp.write_text(json.dumps({"small": "absent", "unlinked": 2}), encoding="utf-8")
    report = report_for(inputs)
    assert report["landmarks"]["unmatched"] == [{"review_id": "small", "identifier": "absent"}]
    assert "UNMATCHED: small" in evaluate.render_markdown(report)
    report = evaluate.evaluate(rp, dp, sp, "calibration")
    assert "was not assessed" in evaluate.render_markdown(report)


def test_perfect_specificity_is_flagged(inputs):
    rp, dp, sp, lp, records, _ = inputs
    write_jsonl(dp, [Decision(r.review_id, r.record_id, "COMBINE", "HUMAN" if r.label else "EXCLUDE")
                     for r in records])
    report = report_for(inputs)
    for rid in report["reviews"]:
        assert any(f"{rid}: specificity is 100%" in flag for flag in report["flags"])
        assert any(f"{rid}: recall is 100%" in flag for flag in report["flags"])


def test_small_stratum_inclusive_boundaries(tmp_path):
    rp, dp, sp = [tmp_path / name for name in ("r.jsonl", "d.jsonl", "s.json")]
    records = [Record(str(n), str(i), label=1) for n in (4, 5, 15, 16) for i in range(n)]
    write_jsonl(rp, records)
    write_jsonl(dp, [])
    sp.write_text(json.dumps({"calibration": ["4", "5", "15", "16"]}), encoding="utf-8")
    report = evaluate.evaluate(rp, dp, sp, "calibration")
    assert set(report["small_stratum"]["reviews"]) == {"5", "15"}
    assert report["small_stratum"]["n_included"] == 20
    assert report["n_undecided_counted_as_human"] == 40
    assert "0/0 (undefined)" in evaluate.render_markdown(report)


def test_duplicate_records_rejected(inputs):
    rp, _, _, _, records, _ = inputs
    write_jsonl(rp, records + [records[0]])
    with pytest.raises(ValueError, match="duplicate record keys"):
        report_for(inputs)

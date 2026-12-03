import json

import pytest

from srs.combine import combine
from srs.layers.base import check_contract
from srs.layers.l4_recovery import L4Recovery, normalise_title, registry_ids
from srs.records import Criteria, Record


@pytest.mark.parametrize("identifier", [
    "NCT01234567", "ISRCTN12345678", "ACTRN12624000123456",
    "ChiCTR-TRC-14005012", "ChiCTR2300071234", "EudraCT 2023-001234-56",
    "DRKS00012345", "CTRI/2024/01/012345", "CTRI/2024/001/012345",
    "PACTR202401123456789", "PACTR2024011234567890", "UMIN000012345",
    "JPRN-UMIN000012345",
])
@pytest.mark.parametrize("punctuation", ["({}).", "[{}];", "{}."])
def test_registry_patterns_in_punctuation(identifier, punctuation):
    text = "Trial registered as " + punctuation.format(identifier)
    assert registry_ids(text) == [identifier]
    r = Record("rev", "1", abstract=text)
    (d,) = L4Recovery().decide([r], Criteria("rev"))
    assert d.route == "HUMAN"
    assert d.flags == ["recovery_flag", "registry_id"]


@pytest.mark.parametrize("text", [
    "NCT0123456", "NCT012345678", "prefixNCT01234567", "NCT01234567suffix",
    "_NCT01234567", "ISRCTN123456789", "ACTRN126240001234567",
    "PACTR20240112345678", "UMIN0000123456", "Nothing registered here.",
    "ChiCTR-TRC-12345678901", "JPRN-" + "A" * 33 + "1",
])
def test_registry_negative_boundaries(text):
    assert registry_ids(text) == []


def test_default_never_uses_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("network must stay off")
    monkeypatch.setattr("srs.layers.l4_recovery.urlopen", forbidden)
    rs = [Record("rev", "1", title="(NCT01234567).")]
    assert L4Recovery().decide(rs, Criteria("rev"))[0].route == "HUMAN"


def test_no_objection_is_not_an_exclusion_vote():
    rs = [Record("rev", "1", title="An unrelated study", abstract="Methods")]
    ds = L4Recovery().decide(rs, Criteria("rev"))
    check_contract(rs, ds, "L4_recovery")
    assert ds[0].route == "EXCLUDE" and ds[0].flags == []
    assert ds[0].reason == "no recovery objection"
    assert combine(rs, {"L4_recovery": ds})[0].route == "HUMAN"


@pytest.mark.parametrize("extension", ["csv", "jsonl"])
@pytest.mark.parametrize("field,value,query", [
    ("doi", "10.1000/abc", "https://doi.org/10.1000/ABC"),
    ("pmid", "12345678", " 12345678 "),
    ("title", "Trial: aspirin, and stroke!", "TRIAL aspirin AND stroke"),
])
def test_prior_meta_analysis_matches(tmp_path, extension, field, value, query):
    path = tmp_path / ("prior." + extension)
    if extension == "jsonl":
        path.write_text(json.dumps({field: value}) + "\n", encoding="utf-8")
    else:
        import csv
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[field])
            writer.writeheader()
            writer.writerow({field: value})
    r = Record("rev", "1", abstract="Methods", **{field: query})
    (d,) = L4Recovery(path).decide([r], Criteria("rev"))
    assert d.flags == ["recovery_flag", "prior_ma_match"]


def test_empty_identifiers_do_not_match_and_multiple_lists_work(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text('{}\n', encoding="utf-8")
    second.write_text('{"pmid": "42"}\n', encoding="utf-8")
    rs = [Record("rev", "1"), Record("rev", "2", pmid="42")]
    ds = L4Recovery([first, second]).decide(rs, Criteria("rev"))
    assert ds[0].flags == []
    assert "prior_ma_match" in ds[1].flags


def test_secondary_report_threshold_marks_both_and_ignores_empty_titles():
    rs = [Record("rev", "1", title="A B C D"),
          Record("rev", "2", title="A B C D E"),
          Record("rev", "3", title="Different trial"), Record("rev", "4"),
          Record("rev", "5")]
    ds = L4Recovery().decide(rs, Criteria("rev"))
    assert all("possible_secondary_report" in d.flags for d in ds[:2])
    assert all(d.flags == [] for d in ds[2:])
    assert all(d.flags == [] for d in L4Recovery(title_jaccard=0.81).decide(rs, Criteria("rev")))


def test_single_record_does_not_match_itself():
    rs = [Record("rev", "1", title="A trial of aspirin")]
    assert L4Recovery().decide(rs, Criteria("rev"))[0].flags == []
    assert normalise_title(" A: TRIAL-of  aspirin! ") == "a trial of aspirin"


def test_all_recovery_flags_accumulate(tmp_path):
    path = tmp_path / "prior.jsonl"
    path.write_text('{"pmid": "42"}\n', encoding="utf-8")
    rs = [Record("rev", str(i), title="(NCT01234567).", pmid="42") for i in range(2)]
    ds = L4Recovery(path).decide(rs, Criteria("rev"))
    assert all(set(d.flags) == {"recovery_flag", "prior_ma_match", "registry_id",
                               "possible_secondary_report"} for d in ds)

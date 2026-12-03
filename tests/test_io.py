import csv
import json
from pathlib import Path

import pytest

from srs.io.csvio import load_csv, safe_cell, write_csv
from srs.io.export import export_bundle, human_decision, statuses
from srs.io.ris import load_ris, write_ris
from srs.layers.base import make
from srs.records import Decision, Record

FX = Path(__file__).parent / "fixtures"


def test_pubmed_style_ris():
    recs, warns = load_ris(FX / "pubmed_style.ris", "rv", source="pm.ris")
    assert len(recs) == 2 and warns == []
    a, b = recs
    assert a.record_id == "26378978" and a.pmid == "26378978"
    assert a.title.startswith("Empagliflozin") and a.abstract.startswith("Synthetic abstract for parser tests.")
    assert a.year == 2015 and a.doi == "10.1056/NEJMoa1504720"
    assert a.journal == "The New England journal of medicine"
    assert a.pub_types == ["Randomized Controlled Trial", "Journal Article"]
    assert "Diabetes Mellitus, Type 2" in a.mesh
    assert b.doi == "10.1212/WNL.0000000000000001"       # doi.org prefix stripped
    assert a.source == "pm.ris"


def test_endnote_n2_multiline_and_non_ascii():
    recs, warns = load_ris(FX / "endnote_n2.ris", "rv")
    assert len(recs) == 2
    a, b = recs
    assert a.record_id == "17" and a.year == 2019 and a.journal == "N Engl J Med"
    # continuation lines are joined (single space) into the N2 abstract
    assert "ends here and continues on a second line" in a.abstract
    assert "(marker 2)" in a.abstract and a.abstract.endswith("4744 patients.")
    assert a.mesh == ["heart failure", "SGLT2"]
    assert b.title == "Résumé of trials in Zürich: café-based intervention – a pilot"
    assert b.abstract is None
    assert any("no title" not in w for w in warns) or warns == []


def test_ris_bom_crlf_and_no_er():
    text = (FX / "pubmed_style.ris").read_text(encoding="utf-8")
    text = text.rstrip().rsplit("ER  -", 1)[0]          # drop the final ER terminator
    data = b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8")
    recs, warns = load_ris(data, "rv")
    assert len(recs) == 2, "an unterminated last record must be kept, not dropped"
    assert recs[0].title.startswith("Empagliflozin")      # BOM did not break the first tag
    assert any("no ER terminator" in w for w in warns)
    assert "\r" not in recs[0].abstract


def test_ris_cp1252_fallback_warns():
    data = "TY  - JOUR\r\nTI  - Café au lait – trial\r\nER  - \r\n".encode("cp1252")
    recs, warns = load_ris(data, "rv")
    assert recs[0].title == "Café au lait – trial"
    assert any("Windows-1252" in w for w in warns)


def test_empty_files(tmp_path):
    p = tmp_path / "empty.ris"
    p.write_bytes(b"")
    recs, warns = load_ris(p, "rv")
    assert recs == [] and any("no records" in w for w in warns)
    recs, warns, _ = load_csv(b"", "rv")
    assert recs == [] and any("no records" in w for w in warns)


def test_medline_nbib():
    recs, warns = load_ris(FX / "pubmed.nbib", "rv")
    assert [r.record_id for r in recs] == ["26378978", "31535829"]
    a = recs[0]
    assert a.doi == "10.1056/NEJMoa1504720" and a.year == 2015
    assert a.abstract.endswith("are not known.") and "randomised and the outcomes" in a.abstract
    assert "Randomized Controlled Trial" in a.pub_types
    assert "Diabetes Mellitus, Type 2/drug therapy" in a.mesh


def test_ris_duplicate_ids_kept_and_renamed():
    t = "TY  - JOUR\nID  - 1\nTI  - a\nER  - \nTY  - JOUR\nID  - 1\nTI  - b\nER  - \n"
    recs, warns = load_ris(t, "rv")
    assert [r.record_id for r in recs] == ["1", "1#2"]
    assert any("duplicate" in w for w in warns)


def test_zotero_csv_missing_abstract_non_ascii_blank_row():
    recs, warns, mapping = load_csv(FX / "zotero.csv", "rv")
    assert mapping["title"] == "Title" and mapping["abstract"] == "Abstract Note"
    assert mapping["record_id"] == "Key" and mapping["journal"] == "Publication Title"
    assert len(recs) == 3
    a, b, c = recs
    assert a.record_id == "ABCD1234" and a.year == 2018 and a.mesh == ["falls", "vitamin D"]
    assert b.title == "Gesundheitsförderung für ältere Menschen – Übersicht"
    assert b.abstract is None and any("missing abstract" in w for w in warns)
    assert c.title.startswith("=HYPERLINK")             # imported verbatim; neutralised on export


@pytest.mark.parametrize("name,rid,title", [
    ("rayyan.csv", "rayyan-1", "Aspirin for primary prevention: an RCT"),
    ("covidence.tsv", "#12", "Trial of X"),
    ("pubmed.csv", "26378978", "Empagliflozin, Cardiovascular Outcomes, and Mortality in Type 2 Diabetes."),
])
def test_csv_autodetect_formats(name, rid, title):
    recs, warns, _ = load_csv(FX / name, "rv")
    assert len(recs) == 1 and recs[0].record_id == rid and recs[0].title == title


def test_pubmed_csv_has_no_abstract_column_warns():
    recs, warns, _ = load_csv(FX / "pubmed.csv", "rv")
    assert recs[0].pmid == "26378978" and recs[0].abstract is None
    assert any("no abstract column" in w for w in warns)


def test_csv_comma_only_row_is_reported():
    recs, warns, _ = load_csv(b"Title,Abstract\nA,x\n,\nB,y\n", "rv")
    assert [r.title for r in recs] == ["A", "B"]
    assert any("1 blank row" in w for w in warns)


def test_csv_explicit_mapping_and_errors():
    data = b"Heading,Body\nT1,B1\n"
    with pytest.raises(ValueError, match="title column"):
        load_csv(data, "rv")
    recs, _, m = load_csv(data, "rv", mapping={"title": "Heading", "abstract": "Body"})
    assert recs[0].title == "T1" and recs[0].abstract == "B1"
    with pytest.raises(ValueError, match="not in file"):
        load_csv(data, "rv", mapping={"title": "Nope"})


@pytest.mark.parametrize("v,want", [
    ("=1+1", "'=1+1"), ("+cmd", "'+cmd"), ("@SUM(A1)", "'@SUM(A1)"), ("\tx", "'\tx"), ("\rx", "'\rx"),
    ("-0.5", "-0.5"), ("-x", "-x"), ("plain", "plain"), (None, ""), (3, "3"),
])
def test_safe_cell(v, want):
    assert safe_cell(v) == want


def _decisions(recs):
    ds = []
    for i, r in enumerate(recs):
        route = "HUMAN" if i % 2 == 0 else "EXCLUDE"
        ds.append(make(r, "L1_rct", route, score=0.5, reason="l1", model="fake-l1 v0", protocol_sha="abc"))
        ds.append(make(r, "COMBINE", route, reason="combined", model="combine v0", protocol_sha="abc"))
    return ds


def test_csv_export_neutralises_injection_and_roundtrips(tmp_path):
    recs, _, _ = load_csv(FX / "zotero.csv", "rv")
    ds = _decisions(recs)
    ds.append(human_decision(recs[0], "include", "Alice"))
    out = export_bundle(tmp_path / "exp", recs, ds, thresholds={"combine": 0.02})
    raw = (tmp_path / "exp" / "screened.csv").read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(raw.splitlines()))
    by = {r["record_id"]: r for r in rows}
    assert by["IJKL9012"]["title"].startswith("'=HYPERLINK")
    assert by["IJKL9012"]["abstract"] == "-0.5 mean difference; +3 points"   # '-' untouched
    assert by["ABCD1234"]["final_decision"] == "include" and by["ABCD1234"]["adjudicated_by"] == "Alice"
    assert by["EFGH5678"]["final_decision"] == "auto_exclude"
    assert by["EFGH5678"]["title"] == "Gesundheitsförderung für ältere Menschen – Übersicht"
    # re-import the exported CSV: same ids, titles (minus the neutralising quote), abstracts
    back, _, _ = load_csv(tmp_path / "exp" / "screened.csv", "rv")
    assert [r.record_id for r in back] == [r.record_id for r in recs]
    assert [r.abstract for r in back] == [r.abstract for r in recs]
    assert out["counts"]["include"] == 1


def test_ris_roundtrip(tmp_path):
    for fx in ("pubmed_style.ris", "endnote_n2.ris", "pubmed.nbib"):
        recs, _ = load_ris(FX / fx, "rv")
        write_ris(tmp_path / "o.ris", recs)
        back, warns = load_ris(tmp_path / "o.ris", "rv")
        assert warns == []
        for a, b in zip(recs, back, strict=True):
            for f in ("record_id", "title", "abstract", "year", "doi", "pmid", "journal", "pub_types", "mesh"):
                assert getattr(a, f) == getattr(b, f), (fx, f)


def test_ris_export_cannot_be_broken_by_newlines(tmp_path):
    r = Record("rv", "x", title="evil\nER  - \nTY  - JOUR\nTI  - injected", abstract="a")
    write_ris(tmp_path / "o.ris", [r])
    back, _ = load_ris(tmp_path / "o.ris", "rv")
    assert len(back) == 1


def test_decision_log_and_declaration(tmp_path):
    recs, _ = load_ris(FX / "pubmed_style.ris", "rv")
    ds = _decisions(recs)
    ds.append(human_decision(recs[0], "exclude", "Alice", note="not population"))
    ds.append(human_decision(recs[1], "include", "Bob", audit=True))
    so = [{"name": "Alice", "role": "reviewer", "utc": "2026-12-01T00:00:00Z", "what": "adjudicated 1"}]
    export_bundle(tmp_path, recs, ds, thresholds={"l2": 0.1}, signoffs=so)
    lines = (tmp_path / "decision_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(ds)
    assert json.loads(lines[-1])["actor"] == "Bob" and json.loads(lines[-1])["layer"] == "HUMAN"
    assert b"\r" not in (tmp_path / "ai_use_declaration.md").read_bytes()     # LF on every OS
    md = (tmp_path / "ai_use_declaration.md").read_text(encoding="utf-8")
    assert "fake-l1 v0" in md and "abc" in md and "l2: 0.1" in md
    assert "Routed HUMAN by the machine: 1 of 2" in md and "Routed EXCLUDE by the machine: 1 of 2" in md
    assert "overridden by a human (include/unsure): 1" in md
    assert "| Alice | reviewer |" in md
    assert json.loads((tmp_path / "signoffs.json").read_text(encoding="utf-8"))[0]["name"] == "Alice"


def test_declaration_says_not_recorded_when_missing(tmp_path):
    recs, _ = load_ris(FX / "pubmed_style.ris", "rv")
    export_bundle(tmp_path, recs, [])
    md = (tmp_path / "ai_use_declaration.md").read_text(encoding="utf-8")
    assert "NOT RECORDED" in md
    assert "including 2 with no machine decision" in md     # fail-closed count is visible


def test_status_no_combine_is_human_fail_closed():
    r = Record("rv", "1", title="t", abstract="a")
    st = statuses([r], [])
    assert st["1"].auto_route == "HUMAN" and st["1"].final == "pending"


def test_human_decision_requires_actor_and_label():
    r = Record("rv", "1", title="t")
    with pytest.raises(ValueError):
        human_decision(r, "include", "  ")
    with pytest.raises(ValueError):
        human_decision(r, "maybe", "A")
    d = human_decision(r, "unsure", "A")
    assert isinstance(d, Decision) and d.route == "HUMAN" and d.actor == "A"

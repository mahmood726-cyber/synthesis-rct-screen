import base64
import http.client
import json
import re
import time
from pathlib import Path

import pytest

from srs.records import Decision, read_jsonl
from srs.ui.project import Project
from srs.ui.server import page_html, serve_in_thread

FX = Path(__file__).parent / "fixtures"

# 4 records: R1 randomised (HUMAN), R2 cohort (auto EXCLUDE), R3 no abstract (HUMAN), R4 cohort (auto EXCLUDE)
RIS = """TY  - JOUR
ID  - R1
TI  - <script>alert('x')</script> A randomised trial of drug A
AB  - We randomly assigned 200 adults.
DO  - 10.1/r1
ER  -
TY  - JOUR
ID  - R2
TI  - A cohort study of drug A in adults
AB  - We followed 2000 adults for 5 years.
DO  - 10.1/r2
ER  -
TY  - JOUR
ID  - R3
TI  - Drug A versus B in adults
ER  -
TY  - JOUR
ID  - R4
TI  - Registry analysis of drug A outcomes
AB  - Retrospective registry data.
ER  -
"""
PRIOR = "TY  - JOUR\nTI  - Some other paper\nDO  - 10.1/R2\nER  - \n"
CRIT = {"question": "Does drug A help adults?", "population": "adults", "intervention": "drug A",
        "design": "RCT"}


def b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode()


def ran_project(tmp_path) -> Project:
    p = Project(tmp_path / "proj", fake_pipeline=True)
    p.upload("tiny.ris", RIS.encode())
    p.set_criteria(CRIT)
    p.start_run(background=False)
    assert p.state["run"]["status"] == "done", p.state["run"]
    return p


# ------------------------------------------------------------------ project logic
def test_run_routes_and_queue(tmp_path):
    p = ran_project(tmp_path)
    st = p.status()
    assert {k: s.auto_route for k, s in st.items()} == {"R1": "HUMAN", "R2": "EXCLUDE", "R3": "HUMAN",
                                                        "R4": "EXCLUDE"}
    assert [q["record_id"] for q in p.queue()] == ["R1", "R3"]
    assert p.queue()[1]["layers"][0]["flags"] == ["missing_abstract"]


def test_signoff_blocked_until_queue_adjudicated(tmp_path):
    p = ran_project(tmp_path)
    p.finish_prior("Alice", skipped=True)
    with pytest.raises(PermissionError, match="2 record"):
        p.signoff("Alice")
    p.adjudicate("R1", "include", "Alice")
    with pytest.raises(PermissionError, match="1 record"):
        p.signoff("Alice")
    p.adjudicate("R3", "unsure", "Alice")
    so = p.signoff("Alice")
    assert so["name"] == "Alice" and "1 include" in so["what"] and "2 excluded automatically" in so["what"]


def test_signoff_blocked_until_prior_check(tmp_path):
    p = ran_project(tmp_path)
    p.adjudicate("R1", "include", "Alice")
    p.adjudicate("R3", "exclude", "Alice")
    with pytest.raises(PermissionError, match="previous-reviews"):
        p.signoff("Alice")


def test_cannot_adjudicate_outside_queue_or_without_name(tmp_path):
    p = ran_project(tmp_path)
    with pytest.raises(ValueError, match="not in the adjudication queue"):
        p.adjudicate("R2", "include", "Alice")
    with pytest.raises(ValueError, match="name"):
        p.adjudicate("R1", "include", "")


def test_human_actions_logged_as_human_decisions(tmp_path):
    p = ran_project(tmp_path)
    p.adjudicate("R1", "include", "Alice", note="clear RCT")
    log = list(read_jsonl(p.dir / "decisions.jsonl", Decision))
    h = [d for d in log if d.layer == "HUMAN"]
    assert len(h) == 1 and h[0].actor == "Alice" and h[0].record_id == "R1" and "clear RCT" in h[0].reason


def test_prior_reviews_recover_auto_excluded(tmp_path):
    p = ran_project(tmp_path)
    r = p.add_prior("prior.ris", PRIOR.encode())
    assert r["matched"] == [{"record_id": "R2", "by": "doi", "was_auto_excluded": True}]   # DOI case-insensitive
    assert [q["record_id"] for q in p.queue()] == ["R1", "R2", "R3"]
    assert any(d.layer == "L4_recovery" and d.flags == ["prior_review_match"] for d in p.decisions)
    with pytest.raises(ValueError, match="name"):
        p.finish_prior("", skipped=False)
    assert p.finish_prior("Alice", skipped=False)["status"] == "done"


def test_audit_include_blocks_signoff_until_escalated_and_resolved(tmp_path):
    p = ran_project(tmp_path)
    p.adjudicate("R1", "include", "Alice")
    p.adjudicate("R3", "exclude", "Alice")
    p.finish_prior("Alice", skipped=True)
    with pytest.raises(ValueError, match="different person"):
        p.start_audit("Alice", 5)
    a = p.start_audit("Bob", 5)
    assert sorted(a["sample"]) == ["R2", "R4"] and a["population"] == 2
    with pytest.raises(PermissionError, match="audit incomplete"):
        p.signoff("Alice")
    with pytest.raises(ValueError, match="named auditor"):
        p.audit_decide("R2", "include", "Alice")
    p.audit_decide("R2", "include", "Bob")
    p.audit_decide("R4", "exclude", "Bob")
    with pytest.raises(PermissionError, match="AUDIT FOUND 1 INCLUDE"):
        p.signoff("Alice")
    p.escalate("Alice")
    # R2 and R4 now have audit adjudications, so nothing auto-excluded is left unresolved
    assert p.blockers() == []
    so = p.signoff("Alice")
    assert "audit 2/2 sampled, 1 include(s)" in so["what"]
    with pytest.raises(ValueError, match="auditor cannot also"):
        p.signoff("Bob", "reviewer")
    p.signoff("Bob", "auditor")
    out = p.export()
    md = (Path(out["dir"]) / "ai_use_declaration.md").read_text(encoding="utf-8")
    assert "FAKE-DEMO-PIPELINE" in md and "Includes found in sample: 1" in md
    assert "overridden by a human (include/unsure): 1" in md


def test_audit_requires_escalation_with_unseen_exclusions(tmp_path):
    p = Project(tmp_path / "p", fake_pipeline=True)
    many = "".join(f"TY  - JOUR\nID  - C{i}\nTI  - Cohort {i}\nAB  - cohort data\nER  - \n" for i in range(10))
    p.upload("c.ris", many.encode())
    p.set_criteria(CRIT)
    p.start_run(background=False)
    p.finish_prior("Alice", skipped=True)
    a = p.start_audit("Bob", 2)
    for rid in a["sample"]:
        p.audit_decide(rid, "include", "Bob")
    p.escalate("Alice")
    b = p.blockers()
    assert any("8 left" in x for x in b) and any("8 record(s) in the queue" in x for x in b)
    for q in p.queue():
        if q["adjudication"] is None:
            p.adjudicate(q["record_id"], "exclude", "Alice")
    assert p.blockers() == []


def test_export_requires_signoff(tmp_path):
    p = ran_project(tmp_path)
    with pytest.raises(PermissionError, match="sign off"):
        p.export()


def test_resume_after_restart(tmp_path):
    p = ran_project(tmp_path)
    p.adjudicate("R1", "include", "Alice")
    q = Project(tmp_path / "proj", fake_pipeline=True)
    assert q.state["run"]["status"] == "done" and len(q.records) == 4
    assert [x["adjudication"] for x in q.queue()] == ["include", None]
    with pytest.raises(ValueError, match="already done"):
        q.start_run(background=False)


def test_interrupted_run_is_not_trusted(tmp_path):
    p = Project(tmp_path / "p", fake_pipeline=True)
    p.upload("tiny.ris", RIS.encode())
    p.state["run"]["status"] = "running"
    p._save_state()
    q = Project(tmp_path / "p", fake_pipeline=True)
    assert q.state["run"]["status"] == "interrupted"


def test_missing_real_pipeline_fails_loudly(tmp_path, monkeypatch):
    import srs.ui.project as proj
    def boom(fake):
        raise RuntimeError("srs.pipeline is not available")
    monkeypatch.setattr(proj, "load_pipeline", boom)
    p = Project(tmp_path / "p")
    p.upload("tiny.ris", RIS.encode())
    p.set_criteria(CRIT)
    p.start_run(background=False)
    assert p.state["run"]["status"] == "failed" and "not available" in p.state["run"]["error"]
    assert p.decisions == []


def test_pipeline_missing_combine_is_fail_closed(tmp_path, monkeypatch):
    import srs.ui.fake_pipeline as fp
    real = fp.screen
    monkeypatch.setattr(fp, "screen", lambda recs, crit, progress=None:
                        [d for d in real(recs, crit) if not (d.layer == "COMBINE" and d.record_id == "R2")])
    p = Project(tmp_path / "p", fake_pipeline=True)
    p.upload("tiny.ris", RIS.encode())
    p.set_criteria(CRIT)
    p.start_run(background=False)
    assert any("1 of 4 records had no COMBINE" in w for w in p.state["run"]["warnings"])
    assert "R2" in [q["record_id"] for q in p.queue()]


# ------------------------------------------------------------------ page safety
def test_page_has_no_innerhtml_and_one_script_close():
    html = page_html()
    assert "innerHTML" not in html and "outerHTML" not in html and "insertAdjacentHTML" not in html
    assert html.count("</script>") == 1 and html.count("<script") == 1
    assert not re.search(r"https?://", html), "page must be fully offline (no external URLs)"
    assert html.count("<div") == html.count("</div>")


# ------------------------------------------------------------------ HTTP
@pytest.fixture
def server(tmp_path):
    httpd = serve_in_thread(tmp_path / "web", 0, fake_pipeline=True)
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def call(httpd, method, path, body=None, headers=None):
    port = httpd.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    ctype = r.getheader("Content-Type", "")
    return r.status, (json.loads(raw) if ctype.startswith("application/json") else raw), r


def test_http_end_to_end(server):
    assert server.server_address[0] == "127.0.0.1"
    st, page, r = call(server, "GET", "/")
    assert st == 200 and b"Synthesis-RCT-Screen" in page and "default-src 'none'" in r.getheader("Content-Security-Policy")
    st, j, _ = call(server, "POST", "/api/upload", {"filename": "tiny.ris", "data_b64": b64(RIS)})
    assert st == 200 and j["n"] == 4
    st, j, _ = call(server, "POST", "/api/run", {})
    assert st == 400 and "criteria" in j["error"]
    assert call(server, "POST", "/api/criteria", CRIT)[0] == 200
    assert call(server, "POST", "/api/run", {})[0] == 200
    for _ in range(100):
        s = call(server, "GET", "/api/state")[1]
        if s["run"]["status"] != "running":
            break
        time.sleep(0.05)
    assert s["run"]["status"] == "done" and s["queue_pending"] == 2 and s["fake_pipeline"] is True
    st, q, _ = call(server, "GET", "/api/queue")
    assert q[0]["title"].startswith("<script>")       # returned as JSON data; the page renders it as text
    st, j, _ = call(server, "POST", "/api/signoff", {"name": "Alice"})
    assert st == 409 and "not adjudicated" in j["error"]
    for rid, lab in (("R1", "include"), ("R3", "exclude")):
        assert call(server, "POST", "/api/adjudicate", {"record_id": rid, "label": lab, "actor": "Alice"})[0] == 200
    assert call(server, "POST", "/api/prior", {"filename": "prior.ris", "data_b64": b64(PRIOR)})[0] == 200
    st, j, _ = call(server, "POST", "/api/signoff", {"name": "Alice"})
    assert st == 409                                   # R2 recovered into the queue, and prior check not finished
    call(server, "POST", "/api/adjudicate", {"record_id": "R2", "label": "exclude", "actor": "Alice"})
    call(server, "POST", "/api/prior/finish", {"actor": "Alice"})
    st, j, _ = call(server, "POST", "/api/export", {})
    assert st == 409
    assert call(server, "POST", "/api/signoff", {"name": "Alice"})[0] == 200
    st, j, _ = call(server, "POST", "/api/export", {})
    assert st == 200 and j["counts"]["auto_exclude"] == 1
    st, raw, r = call(server, "GET", "/api/export/csv")
    assert st == 200 and "attachment" in r.getheader("Content-Disposition")
    assert "'<script>" not in raw.decode("utf-8-sig")  # '<' is not a formula trigger; text kept verbatim
    st, raw, _ = call(server, "GET", "/api/export/declaration")
    assert b"Routed EXCLUDE by the machine: 2 of 4" in raw


def test_http_rejects_bad_host_origin_and_content_type(server):
    port = server.server_address[1]
    assert call(server, "GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
    assert call(server, "POST", "/api/criteria", CRIT, headers={"Origin": "http://evil.example"})[0] == 403
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/api/criteria", body="population=x",
              headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/x-www-form-urlencoded"})
    assert c.getresponse().status == 415
    c.close()
    assert call(server, "POST", "/api/upload", {"filename": "a.ris", "data_b64": "@@@"})[0] == 400
    assert call(server, "GET", "/api/export/../../etc")[0] == 404


def test_http_empty_upload_is_an_error(server):
    st, j, _ = call(server, "POST", "/api/upload", {"filename": "empty.ris", "data_b64": ""})
    assert st == 400 and "no records" in j["error"]

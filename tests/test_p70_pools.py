"""Offline pool tests: transports are mocked and real networking is prohibited."""
import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from srs.p70 import pools
from srs.records import Criteria, Record, read_jsonl, write_jsonl


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected real network call")
    monkeypatch.setattr(pools, "urlopen", forbidden)


def criteria():
    return Criteria("p70:CD000028", question="Aspirin for migraine", population="People with migraine", intervention="Aspirin")


def link(pmid, confidence="high", label=None):
    return {"review_id": "p70:CD000028", "review_doi": "10.1000/review", "study_label": label or f"Study {pmid}",
            "study_year": 1990, "pmid": pmid, "confidence": confidence, "method": "test", "evidence": {}}


def row(pmid, **kwargs):
    return {"id": pmid, "source": "MED", "pmid": pmid, "title": f"Trial {pmid}", "pubYear": "2010", **kwargs}


def page(rows, count=None, cursor=None):
    obj = {"hitCount": len(rows) if count is None else count, "resultList": {"result": rows}}
    if cursor:
        obj["nextCursorMark"] = cursor
    return json.dumps(obj)


class Response(io.BytesIO):
    def __init__(self, body, content_type="application/json"):
        super().__init__(body.encode())
        self.headers = {"Content-Type": content_type}


class Transport:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.urls = []

    def __call__(self, request, timeout):
        self.urls.append(request.full_url)
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, Response) else Response(item)


class FakeBibliography:
    def __init__(self, pmids=("1", "2", "3")):
        self.pmids, self.fetched, self.searched = pmids, [], 0

    def search(self, c, year, cap, rct_filter=True):
        self.searched += 1
        return [pools.europepmc_record(row(p), c.review_id) for p in self.pmids[:cap]], {
            "provider": "europepmc", "executed_query": pools.build_query(c, year), "hit_count": len(self.pmids)}

    def fetch_pmid(self, pmid, review_id):
        self.fetched.append(pmid)
        return pools.europepmc_record(row(pmid), review_id)


def test_query_deterministic_and_date_limited():
    c = criteria()
    c.population, c.intervention = "migraine migraine with aura", "aspirin; ibuprofen"
    expected = ('(TITLE_ABS:"aura" OR TITLE_ABS:"migraine") AND '
                '(TITLE_ABS:"aspirin" OR TITLE_ABS:"ibuprofen") AND '
                '(PUB_TYPE:"randomized controlled trial" OR TITLE_ABS:"randomised" OR TITLE_ABS:"randomized") '
                'AND FIRST_PDATE:[1000-01-01 TO 2018-12-31]')
    assert pools.build_query(c, 2018) == expected
    c.population, c.intervention = "Aura, with MIGRAINE", "ibuprofen aspirin"
    assert pools.build_query(c, 2018) == expected
    assert "2018/12/31" in pools.build_query(c, 2018, pubmed=True)


def test_title_derived_query_and_missing_terms():
    c = Criteria("p70:title", question="Aspirin for migraine")
    assert '(TITLE_ABS:"aspirin" OR TITLE_ABS:"migraine")' in pools.build_query(c, 2010)
    with pytest.raises(ValueError, match="no population"):
        pools.build_query(Criteria("p70:empty"), 2010)
    with pytest.raises(ValueError, match="four-digit"):
        pools.build_query(c, None)


def test_include_guarantee_count_cap_and_labels():
    client = FakeBibliography(("1", "2", "3", "4", "5", "6"))
    links = [link("1"), link("7"), link("2", "medium"), link("3", "low"), link(None, "none")]
    records, manifest = pools.build_pool(criteria(), links, 2018, client, cap=6)
    by_pmid = {r.pmid: r for r in records}
    assert len(records) == 6
    assert by_pmid["1"].label == by_pmid["7"].label == 1
    assert by_pmid["2"].label is None and by_pmid["3"].label is None
    assert by_pmid["4"].label == by_pmid["5"].label == 0
    assert by_pmid["1"].source == by_pmid["2"].source == "p70-include"
    assert by_pmid["4"].source == "pool:europepmc-query"
    assert client.fetched == ["7"]
    assert manifest["include_not_in_pool"] == manifest["includes_retrieved"] == 1
    assert manifest["query_recall"] == 0.5
    assert manifest["query_records"] == 6 and manifest["query_records_displaced"] == 1
    assert manifest["unlinked_studies"] == 1
    assert manifest["counts_by_source"] == {"p70-include": 4, "pool:europepmc-query": 2}


def test_duplicate_links_strongest_confidence_and_uncertain_injection():
    links = [link("9", "low"), link("9", "high", "duplicate label"), link("8", "medium")]
    records, info = pools.build_pool(criteria(), links, 2018, FakeBibliography(()), cap=2)
    assert [(r.pmid, r.label) for r in records] == [("8", None), ("9", 1)]
    assert info["high_confidence_includes"] == info["include_not_in_pool"] == 1
    assert info["query_recall"] == 0 and info["uncertain_includes_added"] == 1


def test_cap_too_small_fails_before_network():
    client = FakeBibliography()
    with pytest.raises(ValueError, match="increase --cap"):
        pools.build_pool(criteria(), [link("1"), link("2")], 2018, client, cap=1)
    assert client.searched == 0


@pytest.mark.parametrize("bad", [link(None, "high"), link("12", "none"), link("12", "bad"), link("12 OR 1", "high")])
def test_invalid_links_fail_loudly(bad):
    with pytest.raises(ValueError):
        pools.link_confidences([bad])


@pytest.mark.parametrize("body,content_type", [
    ("<html><body>Gateway failure</body></html>", "text/html"),
    ("<html>Failure</html>", "application/json"),
    ('{"hitCount":', "application/json"),
    ('{"error":"invalid query"}', "application/json"),
    ('{"hitCount":1,"resultList":{"result":[{}]}}', "application/json"),
])
def test_error_pages_never_cached(tmp_path, body, content_type):
    transport = Transport([Response(body, content_type), Response(body, content_type)])
    sleeps = []
    http = pools.CachedHTTP(tmp_path, opener=transport, attempts=2, sleep=sleeps.append)
    with pytest.raises(pools.APIError, match="after 2 attempts"):
        http.get(pools.EUROPE_PMC, {"query": "x"}, pools._search_json)
    assert len(transport.urls) == 2 and not list(tmp_path.glob("*.json"))
    assert 1 in sleeps


def test_cache_paging_and_retry(tmp_path):
    transport = Transport(["<html>bad gateway</html>", page([row("1")], 2, "next"), page([row("2")], 2)])
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport, attempts=2, sleep=lambda _: None), page_size=1, ncbi_fallback=False)
    result, info = client.search(criteria(), 2018, 5)
    assert [r.pmid for r in result] == ["1", "2"] and info["hit_count"] == 2
    params = parse_qs(urlsplit(transport.urls[-1]).query)
    assert params["cursorMark"] == ["next"]
    assert params["resultType"] == ["core"] and params["format"] == ["json"]
    restarted = pools.Bibliography(pools.CachedHTTP(tmp_path), page_size=1, ncbi_fallback=False)
    assert len(restarted.search(criteria(), 2018, 5)[0]) == 2
    assert len(transport.urls) == 3


def test_corrupt_cache_refetched(tmp_path):
    transport = Transport([page([]), page([row("1")])])
    http = pools.CachedHTTP(tmp_path, opener=transport, sleep=lambda _: None)
    http.get(pools.EUROPE_PMC, {"query": "x"}, pools._search_json)
    next(tmp_path.glob("*.json")).write_text("<html>broken cache</html>")
    assert http.get(pools.EUROPE_PMC, {"query": "x"}, pools._search_json)["hitCount"] == 1


def test_stalled_paging_is_an_error(tmp_path):
    transport = Transport([page([row("1")], 10, "*")])
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport), ncbi_fallback=False)
    with pytest.raises(pools.APIError, match="pagination"):
        client.search(criteria(), 2018, 5)


XML = '''<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>7</PMID><Article>
<ArticleTitle>A <i>trial</i></ArticleTitle><Abstract><AbstractText>First.</AbstractText><AbstractText>Second.</AbstractText></Abstract>
<Journal><Title>Journal</Title><JournalIssue><PubDate><Year>2009</Year><Month>12</Month></PubDate></JournalIssue></Journal>
<PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article><MeshHeadingList><MeshHeading><DescriptorName>Migraine</DescriptorName></MeshHeading></MeshHeadingList></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/test</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle></PubmedArticleSet>'''


def test_ncbi_fallback_is_rate_limited_and_parses_metadata(tmp_path):
    transport = Transport(["<html>error</html>", json.dumps({"esearchresult": {"idlist": ["7"], "count": "1"}}), Response(XML, "text/xml")])
    now, sleeps = [0.0], []
    def sleep(delay):
        sleeps.append(delay)
        now[0] += delay
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport, attempts=1, clock=lambda: now[0], sleep=sleep))
    records, info = client.search(criteria(), 2018, 5)
    assert info["provider"] == "pubmed-fallback" and "[Title/Abstract]" in info["executed_query"]
    rec = records[0]
    assert rec.pmid == "7" and rec.title == "A trial" and rec.year == 2009
    assert rec.abstract == "First.\nSecond." and rec.doi == "10.1/test"
    assert rec.mesh == ["Migraine"] and rec.pub_types == ["Randomized Controlled Trial"]
    assert sleeps == [1.0]


def test_pmid_injection_uses_primary_api_then_fallback(tmp_path):
    transport = Transport([page([]), Response(XML, "text/xml")])
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport, sleep=lambda _: None))
    assert client.fetch_pmid("7", "p70:test").pmid == "7"
    assert "EXT_ID%3A7" in transport.urls[0] and "efetch.fcgi" in transport.urls[1]


def test_no_fake_include_when_both_sources_missing(tmp_path):
    transport = Transport([page([]), Response("<PubmedArticleSet/>", "text/xml")])
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport))
    with pytest.raises(pools.APIError, match="Could not retrieve"):
        client.fetch_pmid("7", "p70:test")


def test_epmc_metadata_and_missing_abstract_validate():
    rec = pools.europepmc_record(row("1", doi="10.1/a", journalInfo={"journal": {"title": "Trials"}},
                                   pubTypeList={"pubType": ["RCT"]}, meshHeadingList={"meshHeading": [{"descriptorName": "Headache"}]}), "p70:test")
    rec.validate()
    assert rec.abstract is None and rec.year == 2010
    assert rec.journal == "Trials" and rec.pub_types == ["RCT"] and rec.mesh == ["Headache"]
    other = pools.europepmc_record({"id": "PMC1", "source": "PMC", "abstractText": " "}, "p70:test")
    assert other.pmid is None and other.record_id == "epmc:PMC:PMC1" and other.abstract is None


def test_review_year_from_doi_not_study_year(tmp_path):
    transport = Transport([page([row("123", doi="10.1000/review", pubYear="2018")])])
    client = pools.Bibliography(pools.CachedHTTP(tmp_path, opener=transport))
    assert client.review_year(criteria(), [link("7")]) == 2018
    assert 'DOI:"10.1000/review"' == parse_qs(urlsplit(transport.urls[0]).query)["query"][0]
    with pytest.raises(ValueError, match="supply --review-year"):
        client.review_year(criteria(), [])


def inputs(tmp_path):
    cp, lp = tmp_path / "criteria.jsonl", tmp_path / "links.jsonl"
    write_jsonl(cp, [criteria()])
    lp.write_text(json.dumps(link("7")) + "\n", encoding="utf-8")
    return cp, lp


def test_outputs_validate_and_resume_checks_content_and_inputs(tmp_path):
    cp, lp = inputs(tmp_path)
    client = FakeBibliography()
    first = pools.run(cp, lp, tmp_path / "out", cap=3, review_year=2018, bibliography=client)
    entry = first["reviews"][criteria().review_id]
    path = tmp_path / "out" / entry["file"]
    assert path.name == "p70%3ACD000028.jsonl"
    records = list(read_jsonl(path, Record))
    assert len(records) == 3 and sum(r.label == 1 for r in records) == 1
    assert records[0].review_id == "p70:CD000028"
    assert entry["retrieval_date"] and entry["query"] and entry["include_not_in_pool"] == 1
    assert pools.run(cp, lp, tmp_path / "out", cap=3, review_year=2018, bibliography=client) == first
    assert client.searched == 1
    path.write_text("corrupted", encoding="utf-8")
    pools.run(cp, lp, tmp_path / "out", cap=3, review_year=2018, bibliography=client)
    assert client.searched == 2 and len(list(read_jsonl(path, Record))) == 3
    lp.write_text(json.dumps(link("8")) + "\n", encoding="utf-8")
    pools.run(cp, lp, tmp_path / "out", cap=3, review_year=2018, bibliography=client)
    assert client.searched == 3 and "8" in {r.pmid for r in read_jsonl(path, Record)}


def test_fetch_failure_does_not_commit_incomplete_pool(tmp_path):
    cp, lp = inputs(tmp_path)
    client = FakeBibliography()
    def fail(*args):
        raise pools.APIError("unavailable")
    client.fetch_pmid = fail
    # Requirement: no incomplete pool is ever written, and the failure stays visible in the
    # manifest (per-review isolation: one review's failure does not stop the run).
    manifest = pools.run(cp, lp, tmp_path / "out", review_year=2018, bibliography=client)
    assert not list((tmp_path / "out").rglob("*.jsonl"))
    (entry,) = manifest["reviews"].values()
    assert entry["status"] == "failed" and "APIError" in entry["error"]
    saved = json.loads((tmp_path / "out/pools/manifest.json").read_text(encoding="utf-8"))
    assert saved["reviews"] == manifest["reviews"]


def test_cli_counts_only(tmp_path, monkeypatch, capsys):
    from scripts import p70_pools
    cp, lp = inputs(tmp_path)
    monkeypatch.setattr(p70_pools, "Bibliography", lambda *args, **kwargs: FakeBibliography())
    assert p70_pools.main(["--criteria", str(cp), "--links", str(lp), "--out", str(tmp_path / "out"),
                           "--review-year", "2018", "--cap", "3"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["reviews"] == 1 and output["records"] == 3 and output["include_not_in_pool"] == 1
    assert all(isinstance(v, int) for v in output.values())


def test_ambiguous_low_link_marks_all_candidates_uncertain_never_negative():
    from srs.p70.pools import link_confidences
    rows = [{"confidence": "low", "pmid": None, "evidence": ["111", "222"]},
            {"confidence": "high", "pmid": "333", "evidence": ["333"]},
            {"confidence": "none", "pmid": None, "evidence": []}]
    assert link_confidences(rows) == {"111": "low", "222": "low", "333": "high"}


def test_high_link_without_pmid_is_still_an_error():
    import pytest
    from srs.p70.pools import link_confidences
    with pytest.raises(ValueError):
        link_confidences([{"confidence": "high", "pmid": None, "evidence": []}])


def test_unfiltered_query_drops_only_the_rct_clause():
    c = criteria()
    filtered = pools.build_query(c, 2018)
    unfiltered = pools.build_query(c, 2018, rct_filter=False)
    assert "randomi" not in unfiltered.lower() and "PUB_TYPE" not in unfiltered
    assert unfiltered.split(" AND FIRST_PDATE")[0] in filtered and "2018-12-31" in unfiltered
    assert "randomi" not in pools.build_query(c, 2018, pubmed=True, rct_filter=False).lower()

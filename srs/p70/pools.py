"""Reconstructed Pairwise70 candidate pools; labels are pooled-study proxies.

No model cleans negatives: an apparent negative may be an unpooled include.
The cap includes injected positives. All linked PMIDs (including uncertain links)
are reserved; a cap too small for them is an error. Query recall is measured
before injection, against unique high-confidence PMIDs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from srs.records import Criteria, Record, read_jsonl, write_jsonl

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
VERSION = 1
LABEL_NOTE = (
    "Positives are high-confidence links to pooled trials only. Pool negatives "
    "may be included-but-not-pooled studies; no model cleans them. Specificity "
    "is a lower bound and recall is an approximation (AMENDMENT_v0.2 section 3)."
)
STOP = set("a an and are as at be by for from in into is of on or the to versus vs "
           "with without people patients participants adults children treatment "
           "therapy interventions intervention effects effectiveness review "
           "systematic randomised randomized controlled trials trial".split())


class APIError(RuntimeError):
    """Transport failure or an invalid upstream response (never usable data)."""


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _terms(text: str) -> list[str]:
    return sorted(set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower())) - STOP)


def build_query(criteria: Criteria, review_year: int, *, pubmed: bool = False, rct_filter: bool = True) -> str:
    """Stable OR terms within P/I, AND between P/I; question/title fallback.

    Criteria.question is the title-derived question supplied by the linker.
    It supplies terms when either P/I field has no usable terms. No guessed
    synonyms, learned expansion, or current-year default is used.
    """
    criteria.validate()
    if isinstance(review_year, bool) or not isinstance(review_year, int) or not 1000 <= review_year <= 9999:
        raise ValueError("review_year must be a four-digit publication year")
    groups = [_terms(criteria.population), _terms(criteria.intervention)]
    title_terms = _terms(criteria.question)
    groups = [g or title_terms for g in groups]
    groups = list(dict.fromkeys(tuple(g) for g in groups if g))
    if not groups:
        raise ValueError(f"{criteria.review_id}: no population, intervention or title terms")
    def field(term):
        return f'"{term}"[Title/Abstract]' if pubmed else f'TITLE_ABS:"{term}"'
    topic = " AND ".join("(" + " OR ".join(map(field, g)) + ")" for g in groups)
    if pubmed:
        trial = '("randomized controlled trial"[Publication Type] OR "randomised"[Title/Abstract] OR "randomized"[Title/Abstract])'
        dates = f'("1000/01/01"[Date - Publication] : "{review_year}/12/31"[Date - Publication])'
    else:
        trial = '(PUB_TYPE:"randomized controlled trial" OR TITLE_ABS:"randomised" OR TITLE_ABS:"randomized")'
        dates = f"FIRST_PDATE:[1000-01-01 TO {review_year}-12-31]"
    # rct_filter=False (DEVIATIONS D3): topic + dates only, the pool Gate 1 is calibrated on.
    return f"{topic} AND {trial} AND {dates}" if rct_filter else f"{topic} AND {dates}"


def _search_json(raw: str) -> dict:
    try:
        obj = json.loads(raw)
        rows = obj["resultList"]["result"]
        count = int(obj["hitCount"])
        if not isinstance(rows, list) or count < 0 or any(not isinstance(r, dict) or not r.get("id") for r in rows):
            raise ValueError("invalid search results")
        if not rows and count and obj.get("request", {}).get("cursorMark", "*") == "*":
            raise ValueError("nonempty hit count with empty first page")
        return obj
    except (ValueError, KeyError, TypeError) as exc:
        raise APIError("Invalid Europe PMC JSON/search response") from exc


def _esearch_json(raw: str) -> dict:
    try:
        obj = json.loads(raw)["esearchresult"]
        if obj.get("errorlist") or not isinstance(obj["idlist"], list) or int(obj["count"]) < 0:
            raise ValueError("invalid esearch")
        if any(not isinstance(p, str) or not p.isdigit() for p in obj["idlist"]):
            raise ValueError("invalid PMID")
        return obj
    except (ValueError, KeyError, TypeError) as exc:
        raise APIError("Invalid NCBI JSON/search response") from exc


def _pubmed_xml(raw: str):
    try:
        root = ET.fromstring(raw)
        if root.tag != "PubmedArticleSet" or root.find(".//ERROR") is not None:
            raise ValueError("not a PubMed article response")
        return root
    except (ET.ParseError, ValueError) as exc:
        raise APIError("Invalid NCBI XML response") from exc


class CachedHTTP:
    """URL-addressed validated cache; retries and per-host request spacing.

    Defaults: Europe PMC <= 2 requests/s, NCBI <= 1 request/s, including retries.
    One client is shared by the entire run. Cache hits make no network requests.
    """
    def __init__(self, cache_dir, *, attempts=4, timeout=60, opener=None,
                 sleep=time.sleep, clock=time.monotonic):
        if attempts < 1:
            raise ValueError("attempts must be positive")
        self.cache_dir = Path(cache_dir)
        self.attempts, self.timeout = attempts, timeout
        self.opener, self.sleep, self.clock = opener or urlopen, sleep, clock
        self.last = {}
        self.retrieval_dates = {}

    def get(self, base: str, params: dict, parser):
        url = base + "?" + urlencode(sorted(params.items()))
        path = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if path.exists():
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry["url"] != url:
                    raise ValueError("cache URL mismatch")
                parsed = parser(entry["body"])
                self.retrieval_dates[url] = entry["retrieved_utc"]
                return parsed
            except (ValueError, KeyError, TypeError, APIError):
                pass  # Corrupt/interrupted cache entries are fetched again.
        host = urlsplit(base).hostname
        interval = 1.0 if host == "eutils.ncbi.nlm.nih.gov" else 0.5
        for attempt in range(self.attempts):
            try:
                delay = self.last.get(host, -float("inf")) + interval - self.clock()
                if delay > 0:
                    self.sleep(delay)
                self.last[host] = self.clock()
                request = Request(url, headers={"User-Agent": "Synthesis-RCT-Screen/p70-pools", "Accept": "application/json, application/xml"})
                with self.opener(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8-sig")
                    if "text/html" in response.headers.get("Content-Type", "").lower():
                        raise APIError("HTML error page returned by API")
                parsed = parser(body)  # Parse and validate BEFORE caching.
                retrieved = datetime.now(timezone.utc).isoformat()
                _json_write(path, {"url": url, "body": body, "retrieved_utc": retrieved})
                self.retrieval_dates[url] = retrieved
                return parsed
            except (URLError, TimeoutError, OSError, UnicodeError, APIError) as exc:
                if attempt + 1 == self.attempts:
                    raise APIError(f"API request failed after {self.attempts} attempts: {base}") from exc
                retry_after = getattr(exc, "headers", {}).get("Retry-After", "0")
                try:
                    retry_after = float(retry_after)
                except (ValueError, TypeError):
                    retry_after = 0
                self.sleep(max(2 ** attempt, retry_after))


def _year(value):
    match = re.search(r"\b(\d{4})\b", str(value or ""))
    return int(match[1]) if match else None


def europepmc_record(row: dict, review_id: str) -> Record:
    pmid = str(row.get("pmid") or (row.get("id") if row.get("source") == "MED" else "") or "") or None
    journal = row.get("journalInfo") or {}
    rec = Record(
        review_id=review_id, record_id=f"pmid:{pmid}" if pmid else f"epmc:{row.get('source', 'unknown')}:{row['id']}",
        title=row.get("title") or "", abstract=row.get("abstractText") or None,
        year=_year(row.get("pubYear") or row.get("firstPublicationDate")),
        doi=row.get("doi") or None, pmid=pmid,
        journal=(journal.get("journal") or {}).get("title") or row.get("journalTitle"),
        pub_types=(row.get("pubTypeList") or {}).get("pubType") or [],
        mesh=[m["descriptorName"] for m in (row.get("meshHeadingList") or {}).get("meshHeading", []) if m.get("descriptorName")],
    )
    rec.validate()
    return rec


def pubmed_records(root, review_id):
    def txt(node):
        return "".join(node.itertext()).strip() if node is not None else ""
    records = []
    for node in root.findall("PubmedArticle"):
        citation = node.find("MedlineCitation")
        if citation is None or not txt(citation.find("PMID")):
            raise APIError("NCBI article has no PMID")
        article = citation.find("Article")
        if article is None:
            raise APIError("NCBI article has no bibliographic metadata")
        pmid = txt(citation.find("PMID"))
        abstracts = [txt(a) for a in article.findall("Abstract/AbstractText")]
        rec = Record(
            review_id=review_id, record_id=f"pmid:{pmid}", pmid=pmid,
            title=txt(article.find("ArticleTitle")), abstract="\n".join(filter(None, abstracts)) or None,
            year=_year(txt(article.find("ArticleDate/Year")) or txt(article.find("Journal/JournalIssue/PubDate/Year"))
                       or txt(article.find("Journal/JournalIssue/PubDate/MedlineDate"))),
            doi=txt(node.find("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")) or None,
            journal=txt(article.find("Journal/Title")) or None,
            pub_types=[txt(p) for p in article.findall("PublicationTypeList/PublicationType")],
            mesh=[txt(m) for m in citation.findall("MeshHeadingList/MeshHeading/DescriptorName")],
        )
        rec.validate()
        records.append(rec)
    return records


class Bibliography:
    def __init__(self, http: CachedHTTP, *, ncbi_fallback=True, page_size=200):
        if not 1 <= page_size <= 1000:
            raise ValueError("page_size must be 1..1000")
        self.http, self.ncbi_fallback, self.page_size = http, ncbi_fallback, page_size

    def epmc_page(self, query, cursor="*", page_size=None):
        return self.http.get(EUROPE_PMC, {"query": query, "resultType": "core", "format": "json",
                             "cursorMark": cursor, "pageSize": page_size or self.page_size}, _search_json)

    def search(self, criteria, year, cap, rct_filter=True):
        query = build_query(criteria, year, rct_filter=rct_filter)
        try:
            records, seen, cursors, cursor = [], set(), set(), "*"
            hit_count = 0
            while len(records) < cap:
                page = self.epmc_page(query, cursor, min(self.page_size, cap - len(records)))
                hit_count = int(page["hitCount"])
                rows = page["resultList"]["result"]
                for row in rows:
                    rec = europepmc_record(row, criteria.review_id)
                    if rec.record_id not in seen:
                        seen.add(rec.record_id)
                        records.append(rec)
                if len(records) >= cap or len(seen) >= hit_count:
                    break
                next_cursor = page.get("nextCursorMark")
                if not rows or not next_cursor or next_cursor == cursor or next_cursor in cursors:
                    raise APIError("Europe PMC pagination stopped before all results were read")
                cursors.add(cursor)
                cursor = next_cursor
            return records[:cap], {"provider": "europepmc", "executed_query": query, "hit_count": hit_count}
        except APIError:
            if not self.ncbi_fallback:
                raise
        # Re-run the complete query on fallback; never silently use a partial pool.
        if cap > 10000:
            raise APIError("NCBI fallback supports caps <= 10000; retry Europe PMC")
        fallback_query = build_query(criteria, year, pubmed=True, rct_filter=rct_filter)
        page = self.http.get(NCBI + "esearch.fcgi", {"db": "pubmed", "term": fallback_query,
                             "retmode": "json", "retmax": cap, "sort": "relevance"}, _esearch_json)
        ids = page["idlist"]
        records = []
        for offset in range(0, len(ids), 100):
            records.extend(self.ncbi_fetch(ids[offset:offset + 100], criteria.review_id))
        if {r.pmid for r in records} != set(ids):
            raise APIError("NCBI fallback did not return all requested PMIDs")
        return records, {"provider": "pubmed-fallback", "executed_query": fallback_query, "hit_count": int(page["count"])}

    def ncbi_fetch(self, pmids, review_id):
        root = self.http.get(NCBI + "efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids),
                             "retmode": "xml"}, _pubmed_xml)
        return pubmed_records(root, review_id)

    def fetch_pmid(self, pmid, review_id):
        try:
            page = self.epmc_page(f"EXT_ID:{pmid} AND SRC:MED", page_size=1)
            for row in page["resultList"]["result"]:
                rec = europepmc_record(row, review_id)
                if rec.pmid == pmid:
                    return rec
        except APIError:
            if not self.ncbi_fallback:
                raise
        if self.ncbi_fallback:
            for rec in self.ncbi_fetch([pmid], review_id):
                if rec.pmid == pmid:
                    return rec
        raise APIError(f"Could not retrieve linked PMID {pmid}; pool not committed")

    def review_year(self, criteria, links):
        dois = {str(r["review_doi"]).removeprefix("https://doi.org/").lower() for r in links if r.get("review_doi")}
        match = re.search(r"(?:doi:|doi\.org/)(10\.\d{4,9}/[^\s;]+)", criteria.source, re.I)
        if match:
            dois.add(match[1].lower())
        if len(dois) != 1:
            raise ValueError(f"{criteria.review_id}: supply --review-year or --review-years; expected one review DOI")
        doi = next(iter(dois))
        page = self.epmc_page(f'DOI:"{doi}"', page_size=10)
        years = {_year(row.get("pubYear")) for row in page["resultList"]["result"] if (row.get("doi") or "").lower() == doi}
        years.discard(None)
        if len(years) != 1:
            raise ValueError(f"{criteria.review_id}: review publication year is ambiguous/missing; supply an explicit year")
        return years.pop()


def link_confidences(links):
    ranks = {"none": 0, "low": 1, "medium": 2, "high": 3}
    result = {}
    for row in links:
        confidence, pmid = row.get("confidence"), row.get("pmid")
        if confidence not in ranks:
            raise ValueError(f"Invalid link confidence: {confidence!r}")
        if confidence == "none":
            if pmid is not None:
                raise ValueError("Unlinked (none-confidence) row must have pmid=null")
            continue
        if pmid is None and confidence in ("low", "medium"):
            # Ambiguous link (docs/DATA_P70.md): the include is one of the candidate PMIDs in
            # `evidence`. Mark every candidate uncertain (label null) so a likely include can
            # never enter the pool as a negative.
            for cand in row.get("evidence") or []:
                if isinstance(cand, str) and cand.isdigit() and ranks["low"] > ranks.get(result.get(cand), -1):
                    result[cand] = "low"
            continue
        if not isinstance(pmid, str) or not pmid.isdigit():
            raise ValueError("A linked include must have a numeric string PMID")
        if ranks[confidence] > ranks.get(result.get(pmid), -1):
            result[pmid] = confidence
    return result


def build_pool(criteria, links, review_year, bibliography, *, cap=3000, rct_filter=True):
    """Build in memory, then let the caller atomically commit a complete pool."""
    confidence = link_confidences(links)
    if cap < 1 or len(confidence) > cap:
        raise ValueError(f"Pool cap {cap} cannot fit {len(confidence)} linked PMIDs; increase --cap")
    query = build_query(criteria, review_year, rct_filter=rct_filter)
    retrieved, search_info = bibliography.search(criteria, review_year, cap, rct_filter=rct_filter)
    by_id = {r.record_id: r for r in retrieved}
    retrieved_pmids = {r.pmid for r in retrieved if r.pmid}
    high = {p for p, c in confidence.items() if c == "high"}
    missing = high - retrieved_pmids
    for pmid in sorted(confidence):
        if pmid not in retrieved_pmids:
            rec = bibliography.fetch_pmid(pmid, criteria.review_id)
            if rec.pmid != pmid:
                raise APIError(f"PMID fetch returned a different record for {pmid}")
            by_id[rec.record_id] = rec
    linked = [r for r in by_id.values() if r.pmid in confidence]
    negatives = [r for r in by_id.values() if r.pmid not in confidence]
    records = linked + negatives[:cap - len(linked)]
    if not high <= {r.pmid for r in records}:
        raise APIError("Incomplete high-confidence includes; pool not committed")
    for rec in records:
        c = confidence.get(rec.pmid)
        rec.label = 1 if c == "high" else None if c in ("medium", "low") else 0
        rec.source = "p70-include" if c else "pool:europepmc-query"
        rec.validate()
    records.sort(key=lambda r: r.record_id)
    return records, {
        "query": query, "rct_filter": rct_filter, "review_year": review_year, "date_window": ["1000-01-01", f"{review_year}-12-31"],
        **search_info, "cap": cap, "records": len(records), "query_records": len({r.record_id for r in retrieved}),
        "counts_by_source": dict(sorted(Counter(r.source for r in records).items())),
        "counts_by_label": dict(Counter("null" if r.label is None else str(r.label) for r in records)),
        "high_confidence_includes": len(high), "includes_retrieved": len(high - missing),
        "include_not_in_pool": len(missing), "query_recall": len(high - missing) / len(high) if high else None,
        "uncertain_includes_added": len((confidence.keys() - high) - retrieved_pmids),
        "query_records_displaced": max(0, len(by_id) - cap),
        "link_rows_by_confidence": dict(Counter(r["confidence"] for r in links)),
        "unlinked_studies": sum(r["confidence"] == "none" for r in links),
        "label_note": LABEL_NOTE,
    }


def run(criteria_path, links_path, out_dir, *, cap=3000, review_year=None,
        review_years=None, bibliography=None, cache_dir=None, only=None, rct_filter=True):
    criteria = list(read_jsonl(criteria_path, Criteria))
    if len({c.review_id for c in criteria}) != len(criteria):
        raise ValueError("Duplicate review_id in criteria")
    grouped = {}
    with open(links_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                grouped.setdefault(row["review_id"], []).append(row)
    if set(grouped) - {c.review_id for c in criteria}:
        raise ValueError("links.jsonl contains reviews absent from criteria.jsonl")
    if only and set(only) - {c.review_id for c in criteria}:
        raise ValueError("--only contains unknown review IDs")
    out_dir = Path(out_dir)
    pool_dir = out_dir / "pools"
    manifest_path = pool_dir / "manifest.json"
    bibliography = bibliography or Bibliography(CachedHTTP(cache_dir or out_dir / "cache"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"version": VERSION, "reviews": {}}
    for c in sorted(criteria, key=lambda c: c.review_id):
        if only and c.review_id not in only:
            continue
        links = grouped.get(c.review_id, [])
        link_confidences(links)
        explicit_year = (review_years or {}).get(c.review_id, review_year)
        fingerprint = _digest({"version": VERSION, "criteria": asdict(c), "links": sorted(links, key=lambda r: json.dumps(r, sort_keys=True)),
                               "cap": cap, "year": explicit_year,
                               **({} if rct_filter else {"rct_filter": False})})
        # Portable on Windows as well as POSIX; manifest maps IDs to filenames.
        filename = quote(c.review_id, safe="") + ".jsonl"
        path = pool_dir / filename
        previous = manifest["reviews"].get(c.review_id, {})
        if previous.get("fingerprint") == fingerprint and path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() == previous.get("sha256"):
                continue
        http = getattr(bibliography, "http", None)
        if http:
            http.retrieval_dates.clear()
        try:
            year = explicit_year if explicit_year is not None else bibliography.review_year(c, links)
            records, entry = build_pool(c, links, year, bibliography, cap=cap, rct_filter=rct_filter)
        except (APIError, ValueError) as exc:
            # Per-review isolation: one review's failure must not stop the run, and it must
            # stay visible in coverage. Nothing is written for it (no incomplete pool).
            manifest["reviews"][c.review_id] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300],
                                                "built_utc": datetime.now(timezone.utc).isoformat()}
            if path.exists():
                path.unlink()
            _json_write(manifest_path, manifest)
            continue
        write_jsonl(path, records)
        now = datetime.now(timezone.utc).isoformat()
        entry.update({"file": "pools/" + filename, "fingerprint": fingerprint,
                      "retrieval_date": now[:10], "built_utc": now,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        # Cache timestamps distinguish a resumed/cached snapshot from fresh data.
        entry["response_retrieval_dates"] = sorted(set(http.retrieval_dates.values())) if http else []
        if entry["response_retrieval_dates"]:
            entry["retrieval_date"] = max(entry["response_retrieval_dates"])[:10]
        manifest["reviews"][c.review_id] = entry
        _json_write(manifest_path, manifest)
    if not manifest_path.exists():
        _json_write(manifest_path, manifest)
    return manifest

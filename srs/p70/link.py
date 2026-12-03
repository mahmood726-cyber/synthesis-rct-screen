"""Link Pairwise70 study labels ("Carter 1970") to PubMed ids via each Cochrane
review's own reference list (Europe PMC), and derive criteria and landmarks.

Contract: docs/DATA_P70.md. Rules: protocol/AMENDMENT_v0.2.md sections 1, 3.
Cochrane text (abstract sections) is written to criteria_verbatim.jsonl only and is
never printed or returned in summaries.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
UA = {"User-Agent": "srs-research-client/0.2"}
LABEL_RE = re.compile(r"^(?P<name>.{1,80}?)[\s,]+(?P<year>(?:19|20)\d{2})(?P<suffix>[a-z]{0,2})$")


# ---------------- HTTP with cache, pacing, retries ----------------
class Http:
    def __init__(self, cache_dir: Path | str, min_interval: float = 0.5, retries: int = 4):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.min_interval, self.retries, self._last = min_interval, retries, 0.0
        self.n_requests = 0

    def get(self, url: str, kind: str = "json"):
        key = self.cache / (hashlib.sha256(url.encode()).hexdigest() + "." + kind)
        if key.exists():
            raw = key.read_bytes()
        else:
            raw = self._fetch(url)
            _validate(raw, kind, url)           # never cache an error page
            tmp = key.with_suffix(key.suffix + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(key)
        return json.loads(raw.decode("utf-8")) if kind == "json" else raw

    def _fetch(self, url: str) -> bytes:
        delay = 2.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                self.n_requests += 1
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries:
                    raise
            time.sleep(delay)
            delay *= 2
        raise RuntimeError("unreachable")


def _validate(raw: bytes, kind: str, url: str) -> None:
    head = raw[:200].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise ValueError(f"HTML error page from {url}")
    if kind == "json":
        json.loads(raw.decode("utf-8"))
    elif kind == "xml":
        ET.fromstring(raw)


# ---------------- name normalisation and label parsing ----------------
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.lower())


_TRAIL_PAREN = re.compile(r"^(?P<core>.+?)\s*\((?P<alt>[^()]{1,60})\)\s*$")


def parse_label(label: str):
    label = (label or "").strip()
    alt = None
    t = _TRAIL_PAREN.match(label)                            # "Carson 2011 (FOCUS)" -> core + alt acronym
    if t and LABEL_RE.match(t.group("core")):
        label, alt = t.group("core"), t.group("alt").strip()
    m = LABEL_RE.match(label)
    if not m:
        return None
    name = m.group("name").strip()
    name = re.sub(r"\s*\(.{0,60}\)\s*$", "", name)          # "Smith (Trial X) 2001" -> "Smith"
    return {"name": name, "key": norm_name(name), "year": int(m.group("year")),
            "suffix": m.group("suffix"), "acronym": bool(re.fullmatch(r"[A-Z0-9\-]{3,20}", name)),
            "alt": alt}


def first_author_surname(author_string: str) -> str:
    first = (author_string or "").split(",")[0].strip()
    toks = first.split()
    while len(toks) > 1 and re.fullmatch(r"[A-Z]{1,4}\.?", toks[-1]):
        toks.pop()                                           # drop trailing initials
    return norm_name(" ".join(toks))


def match_label(lab: dict, refs: list) -> dict:
    """refs: [{'pmid','surname','year','title'}]. Returns confidence/pmid/method/evidence."""
    if lab is None:
        return {"pmid": None, "confidence": "none", "method": "unparseable_label", "evidence": []}
    exact = [r for r in refs if r["surname"] == lab["key"] and r["year"] == lab["year"]]
    if len(exact) == 1:
        return {"pmid": exact[0]["pmid"], "confidence": "high", "method": "surname+year unique in review refs",
                "evidence": [exact[0]["pmid"]]}
    if len(exact) > 1:
        return {"pmid": None, "confidence": "low", "method": "surname+year ambiguous in review refs",
                "evidence": sorted(r["pmid"] for r in exact)}
    near = [r for r in refs if r["surname"] == lab["key"] and r["year"] and abs(r["year"] - lab["year"]) == 1]
    if len(near) == 1:
        return {"pmid": near[0]["pmid"], "confidence": "medium", "method": "surname+year+-1 unique",
                "evidence": [near[0]["pmid"]]}
    acr = lab["name"] if lab["acronym"] else (lab.get("alt") if lab.get("alt") and
                                              re.fullmatch(r"[A-Za-z0-9\-]{3,30}", lab["alt"]) else None)
    if acr:
        pat = re.compile(r"\b" + re.escape(acr) + r"\b")
        hits = [r for r in refs if pat.search(r["title"] or "")]
        if len(hits) == 1:
            return {"pmid": hits[0]["pmid"], "confidence": "medium", "method": "acronym in title unique",
                    "evidence": [hits[0]["pmid"]]}
        if len(hits) > 1:
            return {"pmid": None, "confidence": "low", "method": "acronym in title ambiguous",
                    "evidence": sorted(r["pmid"] for r in hits)}
    return {"pmid": None, "confidence": "none", "method": "no match in review refs", "evidence": []}


# ---------------- criteria (title-derived, deterministic) ----------------
_TITLE_RE = re.compile(r"^(?P<i>.+?)\s+(?:versus|vs\.?|compared with)\s+(?P<c>.+?)\s+(?:for|in)\s+(?P<p>.+)$", re.I)
_TITLE_RE2 = re.compile(r"^(?P<i>.+?)\s+(?:for|in)\s+(?P<p>.+)$", re.I)


def criteria_from_title(review_id: str, doi: str, title: str, analyses: list) -> dict:
    t = re.sub(r"\s+", " ", (title or "").strip().rstrip("."))
    m = _TITLE_RE.match(t) or _TITLE_RE2.match(t)
    i = m.group("i") if m else t
    p = m.group("p") if m else ""
    c = m.groupdict().get("c") if m else ""
    return {"review_id": review_id, "question": t, "population": p, "intervention": i,
            "comparator": c or "", "outcomes": "; ".join(analyses[:3]), "design": "RCT",
            "other": "", "source": f"doi:{doi}; paraphrased from published criteria (title-derived v1)"}


# ---------------- landmarks ----------------
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def landmark_label(rows: list):
    """AMENDMENT_v0.2 s1: largest Weight in the first analysis; ties -> larger total N, then label."""
    def akey(r):
        g, n = _num(r["Analysis.group"]), _num(r["Analysis.number"])
        sub = _num(r.get("Subgroup.number"))
        return (g if g is not None else 1e9, n if n is not None else 1e9,
                0 if not (r.get("Subgroup") or "").strip() else 1, sub if sub is not None else 1e9)
    if not rows:
        return None
    first = min(akey(r)[:2] for r in rows)
    cand = [r for r in rows if akey(r)[:2] == first]
    best_sub = min(akey(r)[2:] for r in cand)
    cand = [r for r in cand if akey(r)[2:] == best_sub]
    cand = [r for r in cand if _num(r["Weight"]) is not None] or cand
    def score(r):
        n = (_num(r.get("Experimental.N")) or 0) + (_num(r.get("Control.N")) or 0)
        return (-(_num(r["Weight"]) or 0), -n, r["Study"])
    return sorted(cand, key=score)[0]["Study"]


# ---------------- the run ----------------
def review_id_of(doi: str) -> str:
    m = re.search(r"(CD\d{6})", doi or "")
    return f"p70:{m.group(1)}" if m else f"p70:{doi}"


def load_rows(csv_path) -> dict:
    by = defaultdict(list)
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by[r["review_doi"]].append(r)
    return by


def epmc_review(http: Http, doi: str):
    q = urllib.parse.urlencode({"query": f'DOI:"{doi}"', "format": "json", "resultType": "lite"})
    res = http.get(f"{EPMC}/search?{q}")
    hits = [h for h in res.get("resultList", {}).get("result", []) if h.get("pmid")]
    return (hits[0]["pmid"], hits[0].get("title") or "") if hits else (None, "")


def epmc_refs(http: Http, pmid: str) -> list:
    out, page = [], 1
    while True:
        res = http.get(f"{EPMC}/MED/{pmid}/references?format=json&pageSize=1000&page={page}")
        refs = res.get("referenceList", {}).get("reference", [])
        for x in refs:
            if x.get("source") == "MED" and x.get("id"):
                y = x.get("pubYear")
                out.append({"pmid": str(x["id"]), "surname": first_author_surname(x.get("authorString", "")),
                            "year": int(y) if str(y).isdigit() else None, "title": x.get("title") or ""})
        if len(refs) < 1000:
            return out
        page += 1


def pubmed_sections(http: Http, pmid: str) -> list:
    raw = http.get(f"{EUTILS}/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml", kind="xml")
    root = ET.fromstring(raw)
    out = []
    for at in root.iter("AbstractText"):
        lab = (at.get("Label") or "").upper()
        if lab in ("SELECTION CRITERIA", "OBJECTIVES"):
            out.append((lab, "".join(at.itertext()).strip()))
    return out


def run(csv_path, out_dir, cache_dir, limit=None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    http = Http(cache_dir)
    by = load_rows(csv_path)
    dois = sorted(by)[:limit] if limit else sorted(by)
    links, crit, verb, landmarks, unl = [], [], [], {}, {}
    stats = defaultdict(int)
    t0 = time.time()
    for k, doi in enumerate(dois, 1):
        rows = by[doi]
        rid = review_id_of(doi)
        labels = sorted({r["Study"].strip() for r in rows})
        try:
            pmid, title = epmc_review(http, doi)
            refs = epmc_refs(http, pmid) if pmid else []
        except Exception as e:                       # a review we cannot resolve: all labels unlinked
            pmid, title, refs = None, "", []
            stats["review_lookup_error"] += 1
            log(f"WARN {rid}: lookup failed: {type(e).__name__}")
        stats["reviews_with_pmid"] += bool(pmid)
        stats["reviews_with_refs"] += bool(refs)
        lab_links = {}
        for lab in labels:
            parsed = parse_label(lab)
            m = match_label(parsed, refs) if refs else {"pmid": None, "confidence": "none",
                                                      "method": "no review refs", "evidence": []}
            year = parsed["year"] if parsed else None
            links.append({"review_id": rid, "review_doi": doi, "study_label": lab, "study_year": year, **m})
            lab_links[lab] = m
            stats[f"conf_{m['confidence']}"] += 1
        analyses = []
        for r in sorted(rows, key=lambda r: (_num(r["Analysis.group"]) or 1e9, _num(r["Analysis.number"]) or 1e9)):
            if r["Analysis.name"] not in analyses:
                analyses.append(r["Analysis.name"])
        crit.append(criteria_from_title(rid, doi, title, analyses))
        if pmid:
            try:
                for sec, text in pubmed_sections(http, pmid):
                    verb.append({"review_id": rid, "section": sec, "text": text,
                                 "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
            except Exception as e:
                stats["verbatim_error"] += 1
                log(f"WARN {rid}: verbatim criteria fetch failed: {type(e).__name__}")
        lm = landmark_label(rows)
        lk = lab_links.get(lm)
        if lk and lk["confidence"] == "high":
            landmarks[rid] = lk["pmid"]
        else:
            unl[rid] = lm
        if k % 25 == 0:
            log(f"{k}/{len(dois)} reviews, {http.n_requests} requests, {time.time() - t0:.0f}s")
    _write_jsonl(out / "links.jsonl", links)
    _write_jsonl(out / "criteria.jsonl", crit)
    _write_jsonl(out / "criteria_verbatim.jsonl", verb)
    (out / "landmarks.json").write_text(json.dumps({**landmarks, "unlinked": unl}, indent=1), encoding="utf-8")
    stats.update({"reviews": len(dois), "labels": len(links), "landmarks_linked": len(landmarks),
                  "landmarks_unlinked": len(unl), "verbatim_sections": len(verb),
                  "reviews_with_verbatim": len({v["review_id"] for v in verb}),
                  "seconds": round(time.time() - t0)})
    return dict(stats)


def _write_jsonl(path: Path, rows: list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)

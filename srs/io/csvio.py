"""CSV/TSV import (column mapping with auto-detection) and formula-safe CSV writing.

Auto-detection knows the column names used by EndNote, Zotero, Rayyan, Covidence,
PubMed, Scopus and Web of Science exports. A mapping {field: column} overrides it.

    records, warnings, mapping = load_csv(path_or_bytes, review_id="r", mapping=None)
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Iterable, Optional

from srs.io.ris import clean_doi, decode_bytes, parse_year
from srs.records import Record

# field -> candidate column names (compared after lower-casing and dropping non-alphanumerics)
SYNONYMS: dict[str, list[str]] = {
    "record_id": ["record_id", "id", "key", "covidence #", "covidence", "rayyan id", "ref", "refid",
                  "record number"],
    "title": ["title", "article title", "primary title", "document title", "ti", "title of article"],
    "abstract": ["abstract", "abstract note", "ab", "abstracts", "summary"],
    "year": ["year", "publication year", "published year", "pubyear", "py", "date", "publication date",
             "create date"],
    "doi": ["doi", "digital object identifier"],
    "pmid": ["pmid", "pubmed id", "pubmed_id", "pubmedid", "pm id"],
    "journal": ["journal", "publication title", "journal/book", "secondary title", "source title",
                "journal title", "jo"],
    "keywords": ["keywords", "manual tags", "author keywords", "keyword", "kw", "automatic tags"],
    "pub_types": ["publication type", "publication types", "pub_types", "publication_types", "pt",
                  "document type"],
    "mesh": ["mesh", "mesh terms", "mesh headings"],
    "label": ["label_included"],
}
_MULTI = ("keywords", "pub_types", "mesh")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9#]", "", s.lower())


def detect_mapping(columns: list[str]) -> dict:
    by_norm = {}
    for c in columns:
        by_norm.setdefault(_norm(c), c)
    mapping = {}
    for fld, cands in SYNONYMS.items():
        for cand in cands:
            if _norm(cand) in by_norm:
                mapping[fld] = by_norm[_norm(cand)]
                break
    return mapping


def _split_multi(v: str) -> list:
    return [p.strip() for p in re.split(r"[;|]\s*", v or "") if p.strip()]


def load_csv(src, review_id: str, mapping: Optional[dict] = None, source: str = ""
             ) -> tuple[list[Record], list[str], dict]:
    if isinstance(src, (bytes, bytearray)):
        text, warnings = decode_bytes(bytes(src))
    elif isinstance(src, Path):
        text, warnings = decode_bytes(src.read_bytes())
    else:
        text, warnings = str(src).lstrip("﻿"), []
    if not text.strip():
        return [], warnings + ["no records found in file (empty)"], {}
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        dialect = csv.excel_tab if sample.count("\t") > sample.count(",") else csv.excel
    reader = csv.DictReader(io.StringIO(text, newline=""), dialect=dialect)
    columns = [c for c in (reader.fieldnames or []) if c is not None]
    auto = detect_mapping(columns)
    used = dict(auto)
    if mapping:
        for fld, col in mapping.items():
            if fld not in SYNONYMS:
                raise ValueError(f"unknown field in mapping: {fld!r}")
            if col and col not in columns:
                raise ValueError(f"mapped column {col!r} for {fld} not in file columns {columns}")
            if col:
                used[fld] = col
            else:
                used.pop(fld, None)
    if "title" not in used:
        raise ValueError(f"could not find a title column among {columns}; pass a column mapping")
    if "abstract" not in used:
        warnings.append("no abstract column found - every record will go to a human")
    records: list[Record] = []
    seen: dict = {}
    blank = 0
    for i, row in enumerate(reader, 1):
        if not any((v or "").strip() for k, v in row.items() if k is not None):
            blank += 1
            continue
        if None in row:
            warnings.append(f"row {i}: more cells than header columns - extra cells ignored")

        def get(fld):
            col = used.get(fld)
            v = row.get(col) if col else None
            return v.strip() if isinstance(v, str) and v.strip() else None

        pmid = get("pmid")
        if pmid and not pmid.isdigit():
            pmid = None
        rid = get("record_id") or pmid or f"row{i:05d}"
        label = get("label")
        rec = Record(
            review_id=review_id, record_id=rid,
            title=get("title") or "", abstract=get("abstract"),
            year=parse_year(get("year")), doi=clean_doi(get("doi")), pmid=pmid,
            journal=get("journal"),
            pub_types=_split_multi(get("pub_types") or ""),
            mesh=_split_multi(get("mesh") or "") + _split_multi(get("keywords") or ""),
            source=source,
            label=int(label) if label in ("0", "1") else None,
        )
        rec.validate()
        if rec.record_id in seen:
            seen[rec.record_id] += 1
            new = f"{rec.record_id}#{seen[rec.record_id]}"
            warnings.append(f"duplicate record id {rec.record_id!r} renamed to {new!r}")
            rec.record_id = new
        else:
            seen[rec.record_id] = 1
        if rec.abstract is None and "abstract" in used:
            warnings.append(f"record {rec.record_id}: missing abstract - will go to a human")
        records.append(rec)
    if blank:
        warnings.append(f"{blank} blank row(s) skipped")
    if not records:
        warnings.append("no records found in file")
    return records, warnings, used


# ---------------------------------------------------------------- export
_DANGEROUS = ("=", "+", "@", "\t", "\r")


def safe_cell(v) -> str:
    """Neutralise spreadsheet formula injection. '-' is deliberately NOT prefixed
    (negative numbers and hyphenated text are legitimate)."""
    if v is None:
        return ""
    s = str(v)
    if s.startswith(_DANGEROUS):
        return "'" + s
    return s


def write_csv(path, header: list[str], rows: Iterable[list]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([safe_cell(h) for h in header])
        for r in rows:
            w.writerow([safe_cell(c) for c in r])
            n += 1
    tmp.replace(path)
    return n

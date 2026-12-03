"""RIS (and PubMed MEDLINE/.nbib) import and RIS export.

Import never drops a record silently: anything odd (no ER terminator, no title,
duplicate id, text before the first TY) is kept and reported in `warnings`.

    records, warnings = load_ris(path_or_bytes, review_id="my-review", source="upload.ris")
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from srs.records import Record

# Standard RIS tags plus PT (publication type, used by several exporters).
KNOWN_TAGS = set("""
TY ER A1 A2 A3 A4 AB AD AN AU BT C1 C2 C3 C4 C5 C6 C7 C8 CA CN CP CT CY DA DB DO DP ED EP ET
ID IS J1 J2 JA JF JO KW L1 L2 L3 L4 LA LB LK M1 M2 M3 N1 N2 NV OP PB PP PT PY RI RN RP SE SN SP
ST T1 T2 T3 TA TI TT U1 U2 U3 U4 U5 UR VL Y1 Y2
""".split())

_TAG = re.compile(r"^([A-Z][A-Z0-9])\s{1,2}-(?:\s(.*)|\s*)$")
_MEDLINE_TAG = re.compile(r"^([A-Z][A-Z0-9]{1,3})\s*- (.*)$")
_YEAR = re.compile(r"(?<!\d)(1[89]\d\d|20\d\d|2100)(?!\d)")
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)


def decode_bytes(data: bytes) -> tuple[str, list[str]]:
    """UTF-8 (BOM tolerated) -> UTF-16 by BOM -> Windows-1252 fallback with a warning."""
    warnings: list[str] = []
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), warnings
    try:
        return data.decode("utf-8-sig"), warnings
    except UnicodeDecodeError as e:
        warnings.append(f"file is not valid UTF-8 (byte {e.start}); decoded as Windows-1252 - "
                        "check non-ASCII characters (accents, symbols) in titles and abstracts")
        return data.decode("cp1252", errors="replace"), warnings


def _read_input(src) -> tuple[str, list[str]]:
    """bytes -> decoded; Path -> file read; str -> already-decoded text."""
    if isinstance(src, (bytes, bytearray)):
        return decode_bytes(bytes(src))
    if isinstance(src, Path):
        return decode_bytes(src.read_bytes())
    return str(src).lstrip("﻿"), []


def clean_doi(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    v = _DOI_PREFIX.sub("", v.strip()).strip()
    v = re.sub(r"\s*\[doi\]$", "", v)
    return v or None


def parse_year(v: Optional[str]) -> Optional[int]:
    if not v:
        return None
    m = _YEAR.search(str(v))
    return int(m.group(1)) if m else None


def _is_medline(lines: list[str]) -> bool:
    return any(ln.startswith("PMID-") for ln in lines[:200])


def parse_ris_text(text: str) -> tuple[list[dict], list[str]]:
    """Split RIS text into a list of {tag: [values]} dicts. Continuation lines join the last tag."""
    lines = text.splitlines()
    if _is_medline(lines):
        return _parse_medline(lines)
    entries: list[dict] = []
    warnings: list[str] = []
    cur: Optional[dict] = None
    last = None
    stray = 0
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip()
        m = _TAG.match(line)
        tag = m.group(1) if m and m.group(1) in KNOWN_TAGS else None
        if tag == "TY":
            if cur is not None:
                warnings.append(f"line {n}: new TY before ER - previous record kept")
                entries.append(cur)
            cur, last = {"TY": [(m.group(2) or "").strip()]}, "TY"
            cur["_line"] = n
        elif tag == "ER":
            if cur is None:
                warnings.append(f"line {n}: ER without a record")
            else:
                entries.append(cur)
            cur, last = None, None
        elif tag:
            if cur is None:
                warnings.append(f"line {n}: tag {tag} outside a record (no TY) - started a record")
                cur = {"_line": n}
            cur.setdefault(tag, []).append((m.group(2) or "").strip())
            last = tag
        elif line.strip():
            if cur is not None and last is not None:
                vals = cur[last]
                vals[-1] = (vals[-1] + " " + line.strip()).strip()
            else:
                stray += 1
    if cur is not None:
        warnings.append(f"record starting at line {cur.get('_line')} has no ER terminator - kept")
        entries.append(cur)
    if stray:
        warnings.append(f"{stray} non-empty line(s) outside any record were ignored")
    return entries, warnings


def _parse_medline(lines: list[str]) -> tuple[list[dict], list[str]]:
    entries: list[dict] = []
    cur: Optional[dict] = None
    last = None
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip()
        if not line.strip():
            continue
        m = _MEDLINE_TAG.match(line)
        if m and not raw.startswith(" "):
            tag, val = m.group(1), m.group(2).strip()
            if tag == "PMID":
                if cur is not None:
                    entries.append(cur)
                cur = {"_line": n}
            if cur is None:
                cur = {"_line": n}
            cur.setdefault(tag, []).append(val)
            last = tag
        elif cur is not None and last is not None:
            cur[last][-1] = (cur[last][-1] + " " + line.strip()).strip()
    if cur is not None:
        entries.append(cur)
    # map MEDLINE tags onto the RIS vocabulary used by entry_to_record
    out = []
    for e in entries:
        r: dict = {"_line": e.get("_line"), "_medline": True}
        r["TI"] = e.get("TI", [])
        r["AB"] = e.get("AB", [])
        r["PY"] = e.get("DP", [])
        r["AN"] = e.get("PMID", [])
        r["JO"] = e.get("JT", []) or e.get("TA", [])
        r["PT"] = e.get("PT", [])
        r["KW"] = [v.replace("*", "") for v in e.get("MH", [])] + e.get("OT", [])
        dois = [v for v in e.get("LID", []) + e.get("AID", []) if v.endswith("[doi]")]
        r["DO"] = dois[:1]
        out.append(r)
    return out, []


def _first(e: dict, *tags) -> Optional[str]:
    for t in tags:
        for v in e.get(t, []):
            if v and v.strip():
                return v.strip()
    return None


def entry_to_record(e: dict, review_id: str, index: int, source: str = "") -> Record:
    an = _first(e, "AN")
    pmid = an if an and an.isdigit() else None
    rid = _first(e, "ID") or an or f"rec{index:05d}"
    kw: list = []
    for v in e.get("KW", []):
        kw.extend(p.strip() for p in re.split(r";\s*", v) if p.strip())
    rec = Record(
        review_id=review_id,
        record_id=rid,
        title=_first(e, "TI", "T1", "CT", "BT") or "",
        abstract=_first(e, "AB", "N2"),
        year=parse_year(_first(e, "PY", "Y1", "DA")),
        doi=clean_doi(_first(e, "DO")),
        pmid=pmid,
        journal=_first(e, "JO", "JF", "T2", "JA", "J2"),
        pub_types=[v for v in e.get("PT", []) if v],
        mesh=kw,
        source=source,
    )
    rec.validate()
    return rec


def load_ris(src, review_id: str, source: str = "") -> tuple[list[Record], list[str]]:
    text, warnings = _read_input(src)
    entries, w2 = parse_ris_text(text)
    warnings += w2
    records: list[Record] = []
    seen: dict = {}
    for i, e in enumerate(entries, 1):
        rec = entry_to_record(e, review_id, i, source)
        if rec.record_id in seen:
            seen[rec.record_id] += 1
            new = f"{rec.record_id}#{seen[rec.record_id]}"
            warnings.append(f"duplicate record id {rec.record_id!r} renamed to {new!r} (possible duplicate record)")
            rec.record_id = new
        else:
            seen[rec.record_id] = 1
        if not rec.title and rec.abstract is None:
            warnings.append(f"record {rec.record_id}: no title and no abstract - kept, will go to a human")
        records.append(rec)
    if not records:
        warnings.append("no records found in file")
    return records, warnings


# ---------------------------------------------------------------- export
def _one_line(v) -> str:
    return re.sub(r"[\r\n]+", " ", str(v)).strip()


def record_to_ris(rec: Record, extra_notes: Iterable[str] = ()) -> str:
    out = ["TY  - JOUR", f"ID  - {_one_line(rec.record_id)}"]

    def add(tag, v):
        if v is not None and str(v).strip():
            out.append(f"{tag}  - {_one_line(v)}")

    add("TI", rec.title)
    add("AB", rec.abstract)
    add("PY", rec.year)
    add("DO", rec.doi)
    add("AN", rec.pmid)
    add("JO", rec.journal)
    for k in rec.mesh:
        add("KW", k)
    for p in rec.pub_types:
        add("PT", p)
    for n in extra_notes:
        add("N1", n)
    out.append("ER  - ")
    return "\n".join(out) + "\n"


def write_ris(path, records: Iterable[Record], notes: Optional[dict] = None) -> int:
    notes = notes or {}
    n = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\r\n") as fh:
        for r in records:
            fh.write(record_to_ris(r, notes.get(r.record_id, ())) + "\n")
            n += 1
    tmp.replace(path)
    return n

"""Leakage filter between training corpora and SYNERGY (protocol: splits.training_corpora.leakage_exclusion).

Two rules:
  1. record level: a training record that matches a SYNERGY record is dropped.
  2. review level: a training review whose INCLUDED records overlap the included
     records of a SYNERGY test review is dropped entirely.

Match keys, strongest first: DOI, PMID, OpenAlex id, and a normalised-title key.
The title key is a DEVIATION from the protocol text (which names DOI/PMID/OpenAlex
only); it is needed because some corpora (Chan et al.) carry no identifiers at
all, so an identifier-only filter would drop nothing and report a false zero.
Titles shorter than MIN_TITLE normalised characters are not used as keys (too
generic, e.g. "Editorial").

Labels of SYNERGY records are read ONLY for rule 2 (which SYNERGY records are
included), never for training. Counts are reported separately for SYNERGY
calibration and test reviews; by default both are filtered, because the
calibration reviews also set thresholds.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from srs.records import Record

MIN_TITLE = 30


def norm_doi(d: str | None) -> str | None:
    if not d:
        return None
    d = d.strip().lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    d = d.removeprefix("doi:").strip()
    return d or None


def norm_title(t: str | None) -> str | None:
    if not t:
        return None
    k = re.sub(r"[^a-z0-9]+", "", t.lower())
    return k if len(k) >= MIN_TITLE else None


def keys(r: Record) -> list[str]:
    out = []
    d = norm_doi(r.doi)
    if d:
        out.append("doi:" + d)
    if r.pmid and str(r.pmid).strip():
        out.append("pmid:" + str(r.pmid).strip().rsplit("/", 1)[-1])
    if r.openalex_id and str(r.openalex_id).strip():
        out.append("oa:" + str(r.openalex_id).strip().rsplit("/", 1)[-1].upper())
    t = norm_title(r.title)
    if t:
        out.append("title:" + t)
    return out


class SynergyIndex:
    """Key -> set of SYNERGY review names, for all records and for included records."""

    def __init__(self, records: Iterable[Record], calibration: Iterable[str], test: Iterable[str]):
        self.calibration = {_name(n) for n in calibration}
        self.test = {_name(n) for n in test}
        self.any: dict[str, set] = {}
        self.included_test: dict[str, set] = {}
        self.n_records = 0
        for r in records:
            self.n_records += 1
            name = _name(r.review_id)
            for k in keys(r):
                self.any.setdefault(k, set()).add(name)
                if r.label == 1 and name in self.test:
                    self.included_test.setdefault(k, set()).add(name)

    def match(self, r: Record) -> tuple[str | None, set]:
        """(key kind that matched, SYNERGY review names) or (None, empty)."""
        for k in keys(r):
            hit = self.any.get(k)
            if hit:
                return k.split(":", 1)[0], hit
        return None, set()

    def included_overlap(self, r: Record) -> set:
        for k in keys(r):
            hit = self.included_test.get(k)
            if hit:
                return hit
        return set()


def _name(review_id: str) -> str:
    return review_id.split(":", 1)[1] if review_id.startswith("synergy:") else review_id


def filter_records(records: list[Record], idx: SynergyIndex, final_included: dict | None = None,
                   test_only: bool = False) -> tuple[list[Record], dict]:
    """Apply both rules to one batch of training records (any number of reviews).

    final_included: optional {(review_id, record_id): 0/1} - the corpus's own FINAL
    inclusion flag (for Chan: stage == "included"). If absent, Record.label is used.
    Returns (kept, report).
    """
    rep = Counter()
    by_kind = Counter()
    drop_reviews: dict[str, set] = {}
    for r in records:
        inc = (final_included or {}).get(r.key, r.label)
        if inc == 1:
            ov = idx.included_overlap(r)
            if ov:
                drop_reviews.setdefault(r.review_id, set()).update(ov)
    kept = []
    for r in records:
        if r.review_id in drop_reviews:
            rep["dropped_review_level_records"] += 1
            continue
        kind, names = idx.match(r)
        if names:
            in_test = bool(names & idx.test)
            if test_only and not in_test:
                kept.append(r)
                continue
            rep["dropped_record_level"] += 1
            rep["dropped_record_level_matching_test" if in_test else "dropped_record_level_matching_calibration_only"] += 1
            by_kind[kind] += 1
            continue
        kept.append(r)
    rep["dropped_reviews"] = len(drop_reviews)
    rep["kept"] = len(kept)
    rep["seen"] = len(records)
    out = dict(rep)
    out["record_level_by_key"] = dict(by_kind)
    out["dropped_review_ids"] = {k: sorted(v) for k, v in sorted(drop_reviews.items())}
    return kept, out

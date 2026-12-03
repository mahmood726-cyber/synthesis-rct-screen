"""Deterministic recovery vetoes; network lookups are opt-in only."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import re
from urllib.request import urlopen

from srs.layers.base import make
from srs.records import Criteria, Decision, Record

LOG = logging.getLogger(__name__)

# All repetitions are bounded, including separators and the JPRN suffix.
# Lookarounds reject IDs embedded in words but accept parentheses and periods.
REGISTRY_RE = re.compile(
    r"(?<!\w)(?:NCT\d{8}|ISRCTN\d{8}|ACTRN\d{14}|"
    r"ChiCTR-?[A-Z]{0,4}-?\d{8,10}|EudraCT[ \t]{1,3}\d{4}-\d{6}-\d{2}|"
    r"DRKS\d{8}|CTRI/\d{4}/\d{2,3}/\d{6}|PACTR\d{15,16}|"
    r"UMIN\d{9}|JPRN-[A-Za-z]{1,32}\d{1,32})(?!\w)",
    re.IGNORECASE,
)


def normalise_title(title: str | None) -> str:
    """Lowercase, retain alphanumerics, replace punctuation with spaces."""
    return " ".join("".join(c if c.isalnum() else " " for c in (title or "").lower()).split())


def registry_ids(text: str) -> list[str]:
    return list(dict.fromkeys(m.group(0) for m in REGISTRY_RE.finditer(text)))


def _doi(value):
    value = str(value or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/",
                   "http://dx.doi.org/", "doi:"):
        if value.startswith(prefix):
            return value[len(prefix):].strip()
    return value


def _pmid(value):
    return str(value or "").strip()


def load_prior_references(paths):
    """Accept one path or an iterable of JSONL/CSV included-study lists."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    references = []
    for path in paths:
        path = Path(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = (csv.DictReader(stream) if path.suffix.lower() == ".csv"
                    else (json.loads(line) for line in stream if line.strip()))
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: expected a reference object")
                references.append(row)
    return references


class L4Recovery:
    name = "L4_recovery"
    model = "deterministic-recovery-v1"

    def __init__(self, prior_ma_paths=(), *, title_jaccard=0.8, resolve_nct=False,
                 request_timeout=5.0):
        if not 0 <= title_jaccard <= 1:
            raise ValueError("title_jaccard must be in [0, 1]")
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        self.title_jaccard = title_jaccard
        self.resolve_nct = resolve_nct
        self.request_timeout = request_timeout
        refs = load_prior_references(prior_ma_paths)
        self.dois = {_doi(r.get("doi")) for r in refs} - {""}
        self.pmids = {_pmid(r.get("pmid")) for r in refs} - {""}
        self.titles = {normalise_title(r.get("title")) for r in refs} - {""}

    def _resolve(self, identifier):
        # https://clinicaltrials.gov/data-api/api : GET /api/v2/studies/{nctId}
        with urlopen("https://clinicaltrials.gov/api/v2/studies/" + identifier.upper(),
                     timeout=self.request_timeout) as response:
            return json.load(response)

    def decide(self, records: list[Record], criteria: Criteria) -> list[Decision]:
        tokens = [set(normalise_title(r.title).split()) for r in records]
        secondary = set()
        for i, left in enumerate(tokens):
            if not left:
                continue
            for j in range(i + 1, len(tokens)):
                right = tokens[j]
                if right and len(left & right) / len(left | right) >= self.title_jaccard:
                    secondary.update((i, j))
        decisions = []
        for i, record in enumerate(records):
            specific = []
            if (_doi(record.doi) in self.dois or _pmid(record.pmid) in self.pmids
                    or normalise_title(record.title) in self.titles):
                specific.append("prior_ma_match")
            ids = registry_ids(record.title + "\n" + (record.abstract or ""))
            if ids:
                specific.append("registry_id")
            if i in secondary:
                specific.append("possible_secondary_report")
            details = []
            if self.resolve_nct:
                for identifier in ids:
                    if re.fullmatch(r"NCT\d{8}", identifier, re.IGNORECASE):
                        try:
                            self._resolve(identifier)
                            details.append("resolved " + identifier)
                        except Exception as exc:
                            # Resolution failure can never remove the lexical veto.
                            LOG.warning("NCT lookup failed for %s: %s", identifier, exc)
                            if "layer_error" not in specific:
                                specific.append("layer_error")
            flags = ["recovery_flag", *specific] if specific else []
            reason = "; ".join(specific + details) if specific else "no recovery objection"
            decisions.append(make(record, self.name, "HUMAN" if flags else "EXCLUDE",
                                  flags=flags, reason=reason, model=self.model))
        return decisions

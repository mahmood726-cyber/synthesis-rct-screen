"""Canonical data format for Synthesis-RCT-Screen.

Three record types, each one JSON object per line (JSONL), UTF-8:

  Record    - one bibliographic record to be screened
  Criteria  - one review's eligibility criteria (PICO + design)
  Decision  - one layer's decision on one record (append-only log)

The JSON Schemas in schemas/ are generated from / kept in sync with these
definitions (tests/test_records.py checks the field names match).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Iterator, Optional

ROUTES = ("EXCLUDE", "HUMAN")
LAYERS = ("L1_rct", "L2_pico", "L3_llm", "L4_recovery", "COMBINE", "HUMAN")
LABELS = (0, 1)


@dataclass
class Record:
    review_id: str                      # e.g. "synergy:Appenzeller-Herzog_2019"
    record_id: str                      # unique within review
    title: str = ""
    abstract: Optional[str] = None      # None = missing (forces HUMAN downstream)
    year: Optional[int] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    openalex_id: Optional[str] = None
    journal: Optional[str] = None
    pub_types: list = field(default_factory=list)   # e.g. ["Randomized Controlled Trial"]
    mesh: list = field(default_factory=list)
    source: str = ""                    # dataset or upload name
    label: Optional[int] = None         # gold label (benchmark only), 1 = included

    def validate(self) -> None:
        if not self.review_id or not self.record_id:
            raise ValueError("review_id and record_id are required")
        if self.label is not None and (isinstance(self.label, bool) or self.label not in LABELS):
            raise ValueError(f"label must be 0, 1 or None, got {self.label!r}")
        if self.abstract is not None and not isinstance(self.abstract, str):
            raise ValueError("abstract must be str or None")
        if self.abstract is not None and not self.abstract.strip():
            self.abstract = None        # empty string is missing, not present

    @property
    def key(self) -> tuple:
        return (self.review_id, self.record_id)


@dataclass
class Criteria:
    review_id: str
    question: str = ""
    population: str = ""
    intervention: str = ""
    comparator: str = ""
    outcomes: str = ""
    design: str = "RCT"                 # "RCT" | "RCT+quasi" | "any"
    other: str = ""
    source: str = ""                    # where the criteria text came from

    def validate(self) -> None:
        if not self.review_id:
            raise ValueError("review_id is required")
        if self.design not in ("RCT", "RCT+quasi", "any"):
            raise ValueError(f"unknown design {self.design!r}")


@dataclass
class Decision:
    review_id: str
    record_id: str
    layer: str                          # one of LAYERS
    route: str                          # EXCLUDE | HUMAN
    score: Optional[float] = None       # layer's probability of relevance, if any
    reason: str = ""                    # short machine/human-readable reason
    flags: list = field(default_factory=list)   # e.g. ["missing_abstract", "disagreement"]
    model: str = ""                     # model id + version
    protocol_sha: str = ""
    created_utc: str = ""
    actor: str = ""                     # "auto" or reviewer identifier for HUMAN layer

    def validate(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"unknown layer {self.layer!r}")
        if self.route not in ROUTES:
            raise ValueError(f"unknown route {self.route!r}")
        if self.score is not None and not (0.0 <= float(self.score) <= 1.0):
            raise ValueError(f"score out of [0,1]: {self.score!r}")


_TYPES = {"record": Record, "criteria": Criteria, "decision": Decision}


def field_names(cls) -> list:
    return [f.name for f in fields(cls)]


def read_jsonl(path: Path | str, cls) -> Iterator:
    """Read and validate; unknown keys are an error (schema drift must be loud)."""
    allowed = set(field_names(cls))
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            extra = set(obj) - allowed
            if extra:
                raise ValueError(f"{path}:{n}: unknown fields {sorted(extra)}")
            item = cls(**obj)
            item.validate()
            yield item


def write_jsonl(path: Path | str, items: Iterable) -> int:
    n = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            it.validate()
            fh.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n

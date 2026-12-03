"""DEMO/TEST stand-in for srs.pipeline.screen. NOT a screening model.

Only used when the UI is started with --fake-pipeline (or by tests). Every decision
it emits carries the model string FAKE_MODEL so it can never pass for a real run in
the decision log or the AI-use declaration.
"""
from __future__ import annotations

import re

from srs.layers.base import make
from srs.records import Criteria, Decision, Record

FAKE_MODEL = "FAKE-DEMO-PIPELINE v0 (keyword rule, not a screening model)"
THRESHOLDS = {"fake_rule": "exclude only if no random* keyword and an abstract is present"}
_RAND = re.compile(r"random|rct\b|placebo", re.I)


def screen(records: list[Record], criteria: Criteria, progress=None) -> list[Decision]:
    out: list[Decision] = []
    n = len(records)
    for i, r in enumerate(records, 1):
        text = f"{r.title} {r.abstract or ''} {' '.join(r.pub_types)}"
        if r.abstract is None:
            l1 = make(r, "L1_rct", "HUMAN", reason="missing abstract", flags=["missing_abstract"],
                      model=FAKE_MODEL)
        elif _RAND.search(text):
            l1 = make(r, "L1_rct", "HUMAN", score=0.9, reason="randomisation keyword", model=FAKE_MODEL)
        else:
            l1 = make(r, "L1_rct", "EXCLUDE", score=0.05, reason="no randomisation keyword", model=FAKE_MODEL)
        comb = make(r, "COMBINE", l1.route, score=l1.score, reason=f"L1: {l1.reason}", flags=l1.flags,
                    model=FAKE_MODEL)
        out += [l1, comb]
        if progress:
            progress(i, n, "fake L1")
    return out

"""Review study-design scope from the review's own verbatim SELECTION CRITERIA.

Why: Gate 1 is an RCT filter, but Pairwise70 includes are not all RCTs. On the calibration
split every Gate 1 "miss" fell in a review whose criteria admit non-randomised studies
(CD013800 "RCTs and NRSIs"; CD015124 prognostic cohorts). Scoring Gate 1 against such
reviews measures the label assumption, not the filter (protocol/DEVIATIONS.md D3).

The rule reads ONLY the criteria text, never any Gate 1 score, so it cannot be tuned to
the filter's errors. Fail-closed direction: a review with no criteria text is "unknown"
and stays IN the evaluation (keeping it can only lower measured recall).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NON_RCT = re.compile(
    r"\b(cohort|observational|non[- ]?randomi[sz]ed|nrsis?|nrs\b|case[- ]control|cross[- ]sectional|"
    r"prognos\w*|before[- ]and[- ]after|controlled before|interrupted time series|case series)",
    re.I)
QUASI = re.compile(r"\bquasi[- ]?(randomi[sz]ed|rcts?|experimental)", re.I)

RULE = ("non_randomised iff SELECTION CRITERIA matches NON_RCT; else rct_quasi iff it matches QUASI; "
        "else rct_only; unknown iff no SELECTION CRITERIA text. Gate 1 scope = every design except "
        "non_randomised (quasi-RCTs must be kept by an RCT screener; unknown stays in, fail-closed).")
IN_GATE1_SCOPE = ("rct_only", "rct_quasi", "unknown")


def classify(criteria_text: str | None) -> dict:
    if not criteria_text or not criteria_text.strip():
        return {"design": "unknown", "matched": []}
    nr = sorted({m.group(0).lower() for m in NON_RCT.finditer(criteria_text)})
    qu = sorted({m.group(0).lower() for m in QUASI.finditer(criteria_text)})
    design = "non_randomised" if nr else "rct_quasi" if qu else "rct_only"
    return {"design": design, "matched": nr + qu}


def classify_file(verbatim_path, review_ids) -> dict:
    sel = {}
    for line in Path(verbatim_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("section") == "SELECTION CRITERIA":
                sel[r["review_id"]] = (sel.get(r["review_id"], "") + " " + r["text"]).strip()
    return {rid: classify(sel.get(rid)) for rid in sorted(review_ids)}

"""L1: does the record report a randomised controlled trial?

Two independent signals, combined conservatively:

  1. Deterministic rules over publication types, MeSH, title and abstract.
     They give one of three verdicts:
       RCT      - explicit randomisation / RCT publication type          -> HUMAN
       UNSURE   - trial-like vocabulary (trial, placebo, blinded, allocated,
                  crossover, registration id, negated randomisation ...)  -> HUMAN
       NOT_RCT  - none of the above
  2. A pretrained RCT model (`RCTModel`), giving P(RCT) per record.

Route semantics (EXCLUDE is the only automatic route; everything else is HUMAN):
  * criteria.design != "RCT"         -> every record HUMAN ("L1 disabled for design=...")
  * search_rct_filtered=True         -> every record HUMAN (DEVIATIONS D3: on a search that
    already applies an RCT filter Gate 1 removed <= 10/148,433 calibration records while
    risking includes; it runs only on unfiltered searches)
  * threshold=None                   -> every record HUMAN (rule v2 found no qualifying t)
  * abstract present: EXCLUDE only if rules say NOT_RCT, or rules mark the record
    as a non-primary publication (see below), AND the model's P(RCT) < threshold.
    Rules and model must agree; either one alone never excludes.
  * abstract missing: HUMAN with flag "missing_abstract", with ONE exception:
    the publication-type metadata explicitly marks the record as a review,
    meta-analysis, editorial, comment, letter, news item or erratum, it carries no
    trial publication type, AND the title itself agrees (e.g. "... a systematic
    review", "Editorial: ...", "Reply to ...") with no randomisation or trial
    vocabulary in it. Those are excluded on metadata alone, reason
    "metadata_nonprimary"; no model is consulted because there is no text to score.
  * model unavailable / raised / returned None for a record that needs it -> HUMAN
    via fail_closed (flag "layer_error").

Judgement calls (documented, deliberately conservative):
  * Background mentions of trials ("no randomised trials have tested ...") still
    count as RCT signal and route HUMAN. This costs specificity, never recall.
  * Secondary analyses, post-hoc analyses, protocols and design papers of RCTs
    almost always say "randomised" and therefore route HUMAN. The rules never
    exclude them; whether they are eligible is the reviewer's call.
  * Negated randomisation ("non-randomised", "not randomized", "quasi-random")
    is removed before positive matching, and its presence makes the verdict
    UNSURE, never NOT_RCT.
  * EXCLUDE decisions carry no flags: the benchmark's conjunction rule treats any
    flag as a reason to keep the record, so a flagged EXCLUDE would be a
    contradiction.

The score written to each Decision is the model's P(RCT) (None when no model
score exists). The exclusion threshold is a constructor argument; the default is
deliberately low and must be calibrated on calibration data only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

from srs.layers.base import fail_closed, make
from srs.records import Criteria, Decision, Record

NAME = "L1_rct"
DEFAULT_THRESHOLD = 0.05   # P(RCT) below which the model counts as "confidently not RCT"


class RCTModel(Protocol):
    """Anything that scores records for being an RCT report.

    predict_proba returns one value per record, in order: P(RCT) in [0, 1], or
    None when the model cannot score that record. It may raise; L1 fails closed.
    """
    model_id: str

    def predict_proba(self, records: Sequence[Record]) -> list[Optional[float]]:
        ...


class UnavailableModel:
    """Fallback used when no pretrained RCT model is installed.

    It scores nothing, so L1 can never exclude a record that has an abstract;
    every such record goes to HUMAN via fail_closed. This is intentional: rules
    alone are not allowed to exclude.
    """
    def __init__(self, why: str = "no RCT model configured"):
        self.why = why
        self.model_id = f"unavailable ({why})"

    def predict_proba(self, records):
        raise RuntimeError(f"RCT model unavailable: {self.why}")


# ---------------------------------------------------------------- rules

RCT_PUBTYPES = {
    "randomized controlled trial", "d016449", "pragmatic clinical trial",
    "equivalence trial", "controlled clinical trial", "clinical trial",
    "clinical trial, phase i", "clinical trial, phase ii", "clinical trial, phase iii",
    "clinical trial, phase iv", "clinical trial protocol", "adaptive clinical trial",
    "randomized controlled trial, veterinary", "clinical trial, veterinary",
}
RCT_MESH = {"random allocation", "double-blind method", "single-blind method",
            "cross-over studies", "randomized controlled trials as topic"}
NONPRIMARY_PUBTYPES = {
    "review", "systematic review", "meta-analysis", "editorial", "comment", "letter",
    "news", "newspaper article", "published erratum", "biography", "retraction notice",
    "scoping review", "practice guideline", "guideline", "historical article", "lecture",
    "interview", "portrait", "obituary",
}

_NEG = re.compile(
    r"\b(?:non|not|quasi|pseudo|without|no)[\s-]*(?:been\s+|being\s+|truly\s+)?"
    r"random(?:i[sz]\w*|ly\s+\w+|\b)",
    re.I)
_POS = [
    ("randomised", re.compile(r"\brandomi[sz](?:e|ed|es|ing|ation|ations)\b", re.I)),
    ("randomly_assigned", re.compile(
        r"\brandomly\s+(?:assign|allocat|divid|distribut|split|plac|enrol|receiv|given|chosen\s+to\s+receive)", re.I)),
    ("at_random", re.compile(
        r"\b(?:assign|allocat|divid|distribut|split|plac)\w*\s+(?:\w+\s+){0,3}at\s+random\b", re.I)),
    ("random_allocation", re.compile(r"\brandom\s+(?:allocation|assignment)\b", re.I)),
    ("rct", re.compile(r"\bRCTs?\b")),
]
_UNSURE = [
    ("trial", re.compile(r"\btrials?\b", re.I)),
    ("placebo", re.compile(r"\bplacebo|\bsham\b", re.I)),
    ("blinded", re.compile(r"\b(?:single|double|triple)[\s-]*(?:blind|mask)|\bblinded\b|\bmasked\b", re.I)),
    ("crossover", re.compile(r"\bcross[\s-]?over\b", re.I)),
    ("allocated", re.compile(r"\ballocat\w*|\bassign(?:ed|ment)\b|\bsealed\s+(?:opaque\s+)?envelope", re.I)),
    ("arms", re.compile(r"\b(?:intervention|treatment|study|control|placebo)\s+(?:arm|group)s?\b|"
                        r"\b(?:two|three|four|both|each|\d+)\s+(?:\w+\s+)?arms\b", re.I)),
    ("registration", re.compile(
        r"\bNCT\d{8}\b|\bISRCTN\d+|\bACTRN\d+|\bChiCTR|\bEudraCT\b|\bCTRI/|\bDRKS\d+|\bIRCT\d+|\bUMIN\d+|\bJPRN|\bPACTR\d+",
        re.I)),
    ("stepped_wedge", re.compile(r"\bstepped[\s-]wedge\b", re.I)),
]
_NONPRIMARY_TITLE = re.compile(
    r"systematic\s+review|meta[\s-]?analys[ie]s|umbrella\s+review|scoping\s+review|"
    r"literature\s+review|narrative\s+review|\breview\b|\beditorial\b|\bcomment(?:ary)?\b|"
    r"\bletter\b|\breply\b|\bin\s+response\b|\bresponse\s+to\b|\berratum\b|\bcorrigendum\b|"
    r"\bcorrection\b|\bguideline|\bnews\b|\bobituary\b|\binterview\b", re.I)


def _norm(xs) -> set:
    return {str(x).strip().lower() for x in (xs or []) if str(x).strip()}


@dataclass
class RuleResult:
    verdict: str                       # "RCT" | "UNSURE" | "NOT_RCT"
    evidence: list = field(default_factory=list)
    nonprimary: bool = False           # pub type + title mark a review/editorial/letter...


def text_signals(text: str) -> tuple[list, list, bool]:
    """Return (positive, unsure, negated) evidence names found in text."""
    text = text or ""
    negated = bool(_NEG.search(text))
    stripped = _NEG.sub(" ", text)
    pos = [n for n, rx in _POS if rx.search(stripped)]
    uns = [n for n, rx in _UNSURE if rx.search(stripped)]
    return pos, uns, negated


def apply_rules(rec: Record) -> RuleResult:
    pts, mesh = _norm(rec.pub_types), _norm(rec.mesh)
    ev: list = []
    rct_pt = sorted(pts & RCT_PUBTYPES)
    if rct_pt:
        ev += [f"pubtype:{p}" for p in rct_pt]
    rct_mesh = sorted(mesh & RCT_MESH)
    if rct_mesh:
        ev += [f"mesh:{m}" for m in rct_mesh]
    pos, uns, neg = text_signals(f"{rec.title or ''}\n{rec.abstract or ''}")
    ev += [f"text:{p}" for p in pos]

    title_pos, title_uns, title_neg = text_signals(rec.title or "")
    nonprimary = bool(pts & NONPRIMARY_PUBTYPES) and not rct_pt \
        and bool(_NONPRIMARY_TITLE.search(rec.title or "")) and not title_pos \
        and not title_uns and not title_neg

    if ev:
        return RuleResult("RCT", ev, nonprimary)
    soft = [f"text:{u}" for u in uns] + (["text:negated_randomisation"] if neg else [])
    if soft:
        return RuleResult("UNSURE", soft, nonprimary)
    return RuleResult("NOT_RCT", ["no_rct_vocabulary"], nonprimary)


# ---------------------------------------------------------------- layer

class L1RCT:
    name = NAME

    def __init__(self, model: Optional[RCTModel] = None, threshold: Optional[float] = DEFAULT_THRESHOLD,
                 protocol_sha: str = "", search_rct_filtered: bool = False,
                 nonprimary_extension: bool = False):
        self.search_rct_filtered = bool(search_rct_filtered)
        # DEVIATIONS D3 calibrated ONLY "abstract AND NOT_RCT AND p < t". The non-primary
        # extension (metadata exclusion without abstract; non-primary records whatever the
        # rule verdict) was not calibrated, so it is opt-in and off by default.
        self.nonprimary_extension = bool(nonprimary_extension)
        self.off = threshold is None
        if threshold is None:
            threshold = 0.0
        if not (0.0 <= threshold < 1.0):
            raise ValueError(f"threshold must be in [0, 1), got {threshold!r}")
        self.rct_model = model if model is not None else UnavailableModel()
        self.threshold = float(threshold)
        self.protocol_sha = protocol_sha
        self.model = f"L1_rct rules-v1 + {getattr(self.rct_model, 'model_id', type(self.rct_model).__name__)}" \
                     f" @thr={self.threshold:g}" + (" +nonprimary_ext" if nonprimary_extension else "")

    def _d(self, rec, route, *, score=None, reason="", flags=()):
        return make(rec, NAME, route, score=score, reason=reason[:300], flags=flags,
                    model=self.model, protocol_sha=self.protocol_sha)

    def decide(self, records: list[Record], criteria: Criteria) -> list[Decision]:
        if criteria.design != "RCT":
            return [self._d(r, "HUMAN", reason=f"L1 disabled for design={criteria.design}")
                    for r in records]
        if self.search_rct_filtered:
            return [self._d(r, "HUMAN", reason="L1 not applied: search already RCT-filtered (D3)")
                    for r in records]
        if self.off:
            return [self._d(r, "HUMAN", reason="L1 off: no threshold satisfied rule v2 (D3)")
                    for r in records]
        out: list[Optional[Decision]] = [None] * len(records)
        rules: list[Optional[RuleResult]] = []
        for r in records:
            try:
                rules.append(apply_rules(r))
            except Exception as e:      # a rule crash must never exclude
                rules.append(None)
                out[len(rules) - 1] = fail_closed(r, NAME, f"rules: {type(e).__name__}: {e}", self.model)

        # Score only records that have an abstract (the model needs text).
        need = [i for i, r in enumerate(records) if r.abstract is not None and rules[i] is not None]
        probs: dict = {}
        model_err = ""
        if need:
            try:
                ps = self.rct_model.predict_proba([records[i] for i in need])
                if len(ps) != len(need):
                    raise RuntimeError(f"model returned {len(ps)} scores for {len(need)} records")
                for i, p in zip(need, ps):
                    if p is None:
                        continue
                    p = float(p)
                    if not (0.0 <= p <= 1.0) or p != p:
                        raise RuntimeError(f"model score out of [0,1]: {p!r}")
                    probs[i] = p
            except Exception as e:
                model_err = f"model: {type(e).__name__}: {e}"
                probs = {}

        for i, r in enumerate(records):
            if out[i] is not None:
                continue
            rr = rules[i]
            ev = ",".join(rr.evidence)[:200]
            if r.abstract is None:
                if self.nonprimary_extension and rr.nonprimary and rr.verdict == "NOT_RCT":
                    out[i] = self._d(r, "EXCLUDE", reason=(
                        "metadata_nonprimary: pub type and title both mark a non-primary "
                        "publication; abstract missing"))
                else:
                    out[i] = self._d(r, "HUMAN", reason=f"missing abstract; rules={rr.verdict} [{ev}]",
                                     flags=["missing_abstract"])
                continue
            p = probs.get(i)
            if p is None:
                if rr.verdict == "RCT":
                    # Already a keep; still record that the model did not score it.
                    out[i] = self._d(r, "HUMAN", reason=f"rules=RCT [{ev}]; model did not score",
                                     flags=["model_unavailable"])
                else:
                    out[i] = fail_closed(r, NAME, model_err or "model returned no score", self.model)
                continue
            rules_say_not = rr.verdict == "NOT_RCT" or (self.nonprimary_extension and rr.nonprimary)
            if rules_say_not and p < self.threshold:
                why = "nonprimary" if rr.nonprimary else "no_rct_vocabulary"
                out[i] = self._d(r, "EXCLUDE", score=p,
                                 reason=f"not RCT: rules={why}, P(RCT)={p:.4f} < {self.threshold:g}")
            else:
                flags = []
                # Disagreement = the model positively calls it an RCT (p >= 0.5) while the
                # rules found no trial vocabulary; or the rules found RCT evidence while the
                # model is confident it is not one. A p between threshold and 0.5 is mere
                # uncertainty and is not flagged.
                if rr.verdict == "NOT_RCT" and p >= 0.5:
                    flags = ["rules_model_disagree"]
                elif rr.verdict == "RCT" and p < self.threshold:
                    flags = ["rules_model_disagree"]
                out[i] = self._d(r, "HUMAN", score=p, flags=flags,
                                 reason=f"rules={rr.verdict} [{ev}]; P(RCT)={p:.4f}")
        return out


def build(model: Optional[RCTModel] = None, threshold: Optional[float] = DEFAULT_THRESHOLD, **kw) -> L1RCT:
    return L1RCT(model=model, threshold=threshold, **kw)

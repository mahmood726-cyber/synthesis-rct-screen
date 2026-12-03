"""Combination policy: one COMBINE decision per record. Pure functions over Decisions.

Layers answer DIFFERENT questions (L1: is it an RCT? L2/L3: does it meet the PICO?),
and inclusion needs all of them, so one layer's well-supported EXCLUDE is a valid
reason to exclude. A layer passing a record on (route HUMAN) is "no exclusion",
not positive evidence. An exclusion stands only if nothing contradicts it:

  override (always HUMAN): missing abstract; any HUMAN decision carrying a hard flag;
      any L4 objection (L4 route HUMAN, flagged or not); any layer contract failure.
  contradiction (HUMAN, flag "disagreement"):
      - any voting layer's score inside its uncertainty band (uncertainty), or
      - L3 routed HUMAN on a record another layer excluded (independent check objects), or
      - L1 excluded as not-RCT while L2 scored relevance >= l2_overrides_l1_at.
  l3_mode:
      "audit" (default): L3 is run on the would-be exclusions with the highest L2
          relevance score (budgeted). It can only ADD human review; it never resolves
          a contradiction. Records beyond the budget keep their supported exclusion,
          and reason records that L3 did not audit them.
      "adjudicate": L3 is run on uncertainty-only contradictions; a clean, confident
          L3 EXCLUDE resolves them. Budget overflow goes HUMAN. This mode exists for
          comparison on calibration data; the brief's rule ("model disagreement
          overrides an automated exclusion") is the default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from srs.layers.base import check_contract
from srs.records import Decision, Record

VOTING_LAYERS = ("L1_rct", "L2_pico", "L3_llm")
HARD_FLAGS = frozenset({
    "missing_abstract", "layer_error", "disagreement", "recovery_flag", "uncertain",
})
L3_MODES = ("audit", "adjudicate")


@dataclass(frozen=True)
class CombineConfig:
    hard_flags: frozenset = HARD_FLAGS
    thresholds: Mapping[str, float] = field(
        default_factory=lambda: dict.fromkeys(VOTING_LAYERS, 0.5))
    uncertainty_bands: Mapping[str, float] = field(
        default_factory=lambda: dict.fromkeys(VOTING_LAYERS, 0.05))
    max_l3_records: int = 100
    l3_mode: str = "audit"
    l2_overrides_l1_at: Optional[float] = 0.9      # None disables this contradiction

    def __post_init__(self):
        if isinstance(self.max_l3_records, bool) or not isinstance(self.max_l3_records, int):
            raise ValueError("max_l3_records must be an integer")
        if self.max_l3_records < 0:
            raise ValueError("max_l3_records must be nonnegative")
        if self.l3_mode not in L3_MODES:
            raise ValueError(f"l3_mode must be one of {L3_MODES}")
        if self.l2_overrides_l1_at is not None and not (
                math.isfinite(self.l2_overrides_l1_at) and 0 <= self.l2_overrides_l1_at <= 1):
            raise ValueError("l2_overrides_l1_at must be in [0,1] or None")
        for name, values in (("thresholds", self.thresholds),
                             ("uncertainty_bands", self.uncertainty_bands)):
            for layer, value in values.items():
                if layer not in VOTING_LAYERS or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"invalid {name}: {layer}={value}")
        if set(self.uncertainty_bands) - set(self.thresholds):
            raise ValueError("each uncertainty band requires a threshold")


def validate_outputs(records, outputs, l3_records=None):
    """Validate full batches, except an explicitly admitted L3 subset."""
    for layer, decisions in outputs.items():
        if layer not in (*VOTING_LAYERS, "L4_recovery"):
            raise ValueError(f"not a screening layer: {layer}")
        expected = l3_records if layer == "L3_llm" and l3_records is not None else records
        if not {r.key for r in expected} <= {r.key for r in records}:
            raise ValueError("L3 contains records outside the run")
        check_contract(expected, decisions, layer)
        for d in decisions:
            if not isinstance(d.flags, list) or not all(isinstance(f, str) for f in d.flags):
                raise ValueError("flags must be a list of strings")


def _near_threshold(d, config):
    if d.score is None or d.layer not in config.uncertainty_bands:
        return False
    distance = abs(float(d.score) - config.thresholds[d.layer])
    band = config.uncertainty_bands[d.layer]
    return distance <= band or math.isclose(distance, band, abs_tol=1e-12)


def _votes(decisions):
    return [d for d in decisions if d.layer in VOTING_LAYERS]


def contradictions(decisions: Sequence[Decision], config: CombineConfig) -> set:
    """Reasons an exclusion would be contradicted; empty set = none."""
    votes = _votes(decisions)
    if not any(d.route == "EXCLUDE" for d in votes):
        return set()
    out = set()
    if any(_near_threshold(d, config) for d in votes):
        out.add("uncertain_score")
    if any(d.layer == "L3_llm" and d.route == "HUMAN" for d in votes):
        out.add("l3_objects")
    l1 = next((d for d in votes if d.layer == "L1_rct"), None)
    l2 = next((d for d in votes if d.layer == "L2_pico"), None)
    if (config.l2_overrides_l1_at is not None and l1 is not None and l1.route == "EXCLUDE"
            and l2 is not None and l2.score is not None and l2.score >= config.l2_overrides_l1_at):
        out.add("l2_relevant_vs_l1_not_rct")
    return out


def disagreement(decisions: Sequence[Decision], config: CombineConfig) -> bool:
    return bool(contradictions(decisions, config))


def _by_record(records, outputs):
    result = {r.key: [] for r in records}
    for decisions in outputs.values():
        for d in decisions:
            result[(d.review_id, d.record_id)].append(d)
    return result


def _overrides(record, decisions, config):
    flags = set()
    if record.abstract is None or not record.abstract.strip():
        flags.add("missing_abstract")
    for d in decisions:
        if d.route == "HUMAN":
            flags.update(set(d.flags) & set(config.hard_flags))
        # Recovery vetoes are binding even if hard_flags is customised, and an L4
        # HUMAN route is an objection whether or not it carries flags.
        if "recovery_flag" in d.flags or (d.layer == "L4_recovery" and (d.flags or d.route == "HUMAN")):
            flags.update(d.flags)
            flags.add("recovery_flag")
    return flags


def _l2_score(decisions):
    l2 = next((d for d in decisions if d.layer == "L2_pico"), None)
    return l2.score if l2 is not None and l2.score is not None else 1.0   # unknown = riskiest


def plan_l3(records, outputs, config=None, *, available=True):
    """Return (admitted records, overflow keys). No side effects, calls no layer.

    audit: would-be exclusions (no override, no contradiction, at least one EXCLUDE
        vote), highest L2 relevance first; overflow is empty (unaudited records keep
        their supported exclusion).
    adjudicate: uncertainty-only contradictions in input order; overflow -> HUMAN.
    """
    config = config or CombineConfig()
    try:
        validate_outputs(records, outputs)
    except Exception:
        return [], set()
    if any("layer_contract" in d.flags for ds in outputs.values() for d in ds):
        return [], set()
    if not available:
        return [], set()
    by = _by_record(records, outputs)
    if config.l3_mode == "audit":
        cands = [r for r in records
                 if not _overrides(r, by[r.key], config)
                 and not contradictions(by[r.key], config)
                 and any(d.route == "EXCLUDE" for d in _votes(by[r.key]))]
        order = {r.key: i for i, r in enumerate(records)}
        cands.sort(key=lambda r: (-_l2_score(by[r.key]), order[r.key]))
        return cands[:config.max_l3_records], set()
    cands = [r for r in records
             if not _overrides(r, by[r.key], config)
             and contradictions(by[r.key], config) == {"uncertain_score"}]
    return (cands[:config.max_l3_records],
            {r.key for r in cands[config.max_l3_records:]})


def combine(records: Sequence[Record], outputs: Mapping[str, Sequence[Decision]],
            config: CombineConfig | None = None, *, l3_records=None,
            budget_overflow=()) -> list:
    """Emit exactly one COMBINE per record; any contract failure vetoes the run.

    Priority: contract, budget overflow (adjudicate mode), override, contradiction,
    supported exclusion, no exclusion evidence.
    """
    config = config or CombineConfig()
    contract_error = ""
    try:
        validate_outputs(records, outputs, l3_records)
        if any("layer_contract" in d.flags for ds in outputs.values() for d in ds):
            contract_error = "upstream layer contract failure"
    except Exception as exc:
        contract_error = str(exc)
    if contract_error:
        return [Decision(r.review_id, r.record_id, "COMBINE", "HUMAN",
                         reason=f"rule=layer_contract: {contract_error}"[:300],
                         flags=["layer_contract"], actor="auto") for r in records]
    by = _by_record(records, outputs)
    overflow = set(budget_overflow)
    l3_keys = [r.key for r in records if any(d.layer == "L3_llm" for d in by[r.key])]
    overflow.update(l3_keys[config.max_l3_records:])
    result = []
    for record in records:
        ds = by[record.key]
        flags = _overrides(record, ds, config)
        votes = _votes(ds)
        l3 = next((d for d in votes if d.layer == "L3_llm"), None)
        why = contradictions(ds, config)
        if (config.l3_mode == "adjudicate" and why == {"uncertain_score"} and l3 is not None
                and l3.route == "EXCLUDE" and not l3.flags and not _near_threshold(l3, config)):
            why = set()
            resolved = True
        else:
            resolved = False
        route, detail = "HUMAN", ""
        if record.key in overflow:
            flags.update(("l3_budget", "disagreement"))
            rule = "l3_budget"
        elif flags:
            rule = "override"
        elif why:
            flags.add("disagreement")
            rule = "contradicted_exclusion"
            detail = " [" + ", ".join(sorted(why)) + "]"
        elif any(d.route == "EXCLUDE" for d in votes):
            route = "EXCLUDE"
            rule = "l3_resolved_exclusion" if resolved else "supported_exclusion"
            if config.l3_mode == "audit" and l3 is None:
                detail = " [not L3-audited]"
        else:
            rule = "no_exclusion_evidence"
        result.append(Decision(record.review_id, record.record_id, "COMBINE", route,
                               reason=(f"rule={rule}{detail}"
                                       + (": " + ", ".join(sorted(flags)) if flags else ""))[:300],
                               flags=sorted(flags), actor="auto"))
    return result

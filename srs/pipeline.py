"""Screen JSONL records with optional local layers and a bounded L3 queue.

python -m srs.pipeline --records R.jsonl --criteria C.jsonl --out decisions.jsonl
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import importlib
import logging
from typing import Mapping

from srs.combine import CombineConfig, combine, plan_l3, validate_outputs
from srs.layers.base import fail_closed, make
from srs.layers.l4_recovery import L4Recovery
from srs.records import Criteria, Decision, Record, read_jsonl, write_jsonl

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig(CombineConfig):
    prior_ma_paths: tuple[str, ...] = ()
    title_jaccard: float = 0.8
    resolve_nct: bool = False
    search_rct_filtered: bool = False      # DEVIATIONS D3: Gate 1 off on RCT-filtered searches
    l2_config: str = ""                    # JSON: Gate 2 members + recall-rule threshold + band
    verbatim_criteria: str = ""            # local criteria_verbatim.jsonl for the L3 quote check
    l1_weights: str = ""                   # RobotSearch rct weights dir (Gate 1 model)
    l1_threshold: float | None = None      # frozen D3 threshold; required with l1_weights


def load_l2_config(path):
    """Gate 2 ensemble spec -> (layer factory, threshold p, band half-width p).

    Spec keys: members (checkpoint dirs), aggregation (default mean_logit),
    threshold_logit (recall-rule threshold on the raw aggregate) and band_floor_logit
    (records with floor <= score < threshold are uncertain: HUMAN, or Gate 3 in
    adjudicate mode). calibration is always "none": the threshold came from held-out recall.
    """
    import json
    import math
    spec = json.loads(open(path, encoding="utf-8").read())
    t, floor = float(spec["threshold_logit"]), float(spec["band_floor_logit"])
    if not (math.isfinite(t) and math.isfinite(floor) and floor <= t):
        raise ValueError("l2 config needs finite band_floor_logit <= threshold_logit")
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))

    def factory():
        from srs.layers.l2_crossenc import L2CrossEncoder
        from srs.models.crossenc import CrossEncoder
        return L2CrossEncoder([CrossEncoder(m) for m in spec["members"]], threshold=sig(t),
                              aggregation=spec.get("aggregation", "mean_logit"), calibration="none")
    return factory, sig(t), sig(t) - sig(floor)


def frozen_thresholds(l1_threshold=None, l2_config=""):
    """Combiner thresholds/bands from the frozen gate values. Gate 1 (D3) was calibrated with
    no uncertainty band, so its band is 0; Gate 2's band is the D4 floor-to-threshold band."""
    base = PipelineConfig()
    th, bands = dict(base.thresholds), dict(base.uncertainty_bands)
    if l1_threshold is not None:
        th["L1_rct"], bands["L1_rct"] = float(l1_threshold), 0.0
    if l2_config:
        _, t_p, band = load_l2_config(l2_config)
        th["L2_pico"], bands["L2_pico"] = t_p, band
    if th == dict(base.thresholds) and bands == dict(base.uncertainty_bands):
        return {}
    return {"thresholds": th, "uncertainty_bands": bands}


def load_l1(config):
    """Gate 1 layer. With --l1-weights the frozen D3 threshold is required (no default).
    Without weights the layer has no model and can never exclude a record with an abstract."""
    mod = importlib.import_module("srs.layers.l1_rct")
    kw = {"search_rct_filtered": True} if getattr(config, "search_rct_filtered", False) else {}
    weights = getattr(config, "l1_weights", "")
    if not weights:
        return mod.L1RCT(**kw)
    t = getattr(config, "l1_threshold", None)
    if t is None:
        raise ValueError("--l1-weights needs --l1-threshold (the frozen D3 value)")
    from srs.layers.robotsearch_port import RobotSearchRCT
    return mod.L1RCT(model=RobotSearchRCT(weights, filter_class="svm_cnn"), threshold=float(t), **kw)


def _default_layers(config=None):
    layers = []
    # Only pass the D3 switch when set: a layer that cannot take it then fails to load,
    # is skipped and the run fails closed (HUMAN), never silently runs Gate 1.
    l1_kw = {"search_rct_filtered": True} if getattr(config, "search_rct_filtered", False) else {}
    l2_path = getattr(config, "l2_config", "")
    vc_path = getattr(config, "verbatim_criteria", "")

    def l1():
        return load_l1(config) if config is not None else importlib.import_module("srs.layers.l1_rct").L1RCT(**l1_kw)

    def l2():
        if not l2_path:
            raise ValueError("no --l2-config given (Gate 2 has no default model)")
        return load_l2_config(l2_path)[0]()

    def l3():
        mod = importlib.import_module("srs.layers.l3_llm")
        return mod.L3LLM(verbatim_criteria=mod.load_verbatim_criteria(vc_path) if vc_path else None)

    # A layer that fails to load is skipped: it casts no vote, so it can never cause an
    # exclusion; only the layers that did load can exclude (each on its own evidence).
    for name, build in (("L1_rct", l1), ("L2_pico", l2), ("L3_llm", l3)):
        try:
            layers.append(build())
        except Exception as exc:
            LOG.warning("Skipping unavailable layer %s: %s", name, exc)
    return layers


def _criteria_by_review(criteria):
    if isinstance(criteria, Criteria):
        criteria = [criteria]
    elif isinstance(criteria, Mapping):
        criteria = list(criteria.values())
    result = {}
    for item in criteria:
        item.validate()
        if item.review_id in result:
            raise ValueError(f"duplicate criteria: {item.review_id}")
        result[item.review_id] = item
    return result


def _run_layer(layer, records, criteria):
    """Separate runtime errors from malformed output; both fail closed."""
    try:
        # Isolate mutable inputs so a model cannot erase a later recovery veto.
        raw = layer.decide(
            [replace(r, pub_types=list(r.pub_types), mesh=list(r.mesh)) for r in records],
            replace(criteria))
    except Exception as exc:
        LOG.warning("%s failed: %s", layer.name, exc)
        return [fail_closed(r, layer.name, str(exc), getattr(layer, "model", ""))
                for r in records]
    try:
        decisions = list(raw)
        validate_outputs(records, {layer.name: decisions})
    except Exception as exc:
        LOG.error("%s broke its contract: %s", layer.name, exc)
        return [make(r, layer.name, "HUMAN", flags=["layer_contract"],
                     reason=f"layer contract: {exc}"[:300],
                     model=getattr(layer, "model", "")) for r in records]
    return decisions


def _run_by_review(layer, records, criteria):
    groups = {}
    for record in records:
        groups.setdefault(record.review_id, []).append(record)
    decisions = []
    for review_id, batch in groups.items():
        decisions.extend(_run_layer(layer, batch, criteria[review_id]))
    return decisions


def screen(records, criteria, layers=None, config=None) -> list[Decision]:
    """Return validated layer logs followed by one final decision per record.

    Criteria may be one Criteria, an iterable, or a mapping by review ID.
    L4 runs on every review batch, including when layers=[]; pass an explicit
    L4Recovery instance to configure recovery without PipelineConfig.
    The L3 allowance is global across all reviews, in record input order.
    """
    config = config or PipelineConfig()
    records = [replace(r) for r in records]
    for record in records:
        record.validate()
    if len({r.key for r in records}) != len(records):
        raise ValueError("duplicate record keys")
    by_review = _criteria_by_review(criteria)
    missing = {r.review_id for r in records} - set(by_review)
    if missing:
        raise ValueError(f"missing criteria for reviews: {sorted(missing)}")
    layers = list(_default_layers(config) if layers is None else layers)
    names = [layer.name for layer in layers]
    allowed = {"L1_rct", "L2_pico", "L3_llm", "L4_recovery"}
    if len(names) != len(set(names)) or set(names) - allowed:
        raise ValueError("layers must have distinct screening-layer names")
    if "L4_recovery" not in names:
        layers.append(L4Recovery(
            getattr(config, "prior_ma_paths", ()),
            title_jaccard=getattr(config, "title_jaccard", 0.8),
            resolve_nct=getattr(config, "resolve_nct", False)))
    outputs = {}
    l3 = next((layer for layer in layers if layer.name == "L3_llm"), None)
    for layer in layers:
        if layer.name != "L3_llm":
            outputs[layer.name] = _run_by_review(layer, records, by_review)
    admitted, overflow = plan_l3(records, outputs, config, available=l3 is not None)
    if l3 is not None and admitted:
        outputs[l3.name] = _run_by_review(l3, admitted, by_review)
    final = combine(records, outputs, config, l3_records=admitted, budget_overflow=overflow)
    return [d for decisions in outputs.values() for d in decisions] + final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--criteria", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--l3-budget", type=int, default=100)
    parser.add_argument("--l3-mode", choices=["audit", "adjudicate"], default="audit")
    parser.add_argument("--prior-ma", action="append", default=[])
    parser.add_argument("--title-jaccard", type=float, default=0.8)
    parser.add_argument("--search-rct-filtered", action="store_true",
                        help="the search already applied an RCT filter: Gate 1 does not run (D3)")
    parser.add_argument("--resolve-nct", action="store_true",
                        help="opt in to ClinicalTrials.gov API v2 lookups")
    parser.add_argument("--l2-config", default="", help="Gate 2 ensemble spec JSON (see load_l2_config)")
    parser.add_argument("--verbatim-criteria", default="", help="local criteria_verbatim.jsonl for L3")
    parser.add_argument("--l1-weights", default="", help="RobotSearch rct weights dir (Gate 1)")
    parser.add_argument("--l1-threshold", type=float, default=None, help="frozen D3 Gate 1 threshold")
    args = parser.parse_args(argv)
    if args.l1_weights and args.l1_threshold is None:
        parser.error("--l1-weights needs --l1-threshold (the frozen D3 value)")
    extra = frozen_thresholds(args.l1_threshold, args.l2_config)
    config = PipelineConfig(max_l3_records=args.l3_budget, l3_mode=args.l3_mode,
                            prior_ma_paths=tuple(args.prior_ma),
                            title_jaccard=args.title_jaccard, resolve_nct=args.resolve_nct,
                            search_rct_filtered=args.search_rct_filtered,
                            l2_config=args.l2_config, verbatim_criteria=args.verbatim_criteria,
                            l1_weights=args.l1_weights, l1_threshold=args.l1_threshold,
                            **extra)
    decisions = screen(list(read_jsonl(args.records, Record)),
                       list(read_jsonl(args.criteria, Criteria)), config=config)
    write_jsonl(args.out, decisions)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())

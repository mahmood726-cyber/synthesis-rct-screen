from copy import deepcopy
from dataclasses import replace

import pytest

from srs.combine import CombineConfig, HARD_FLAGS, combine, plan_l3
from srs.records import Decision, Record


def record(i="1", **kwargs):
    return Record("review", i, abstract="An abstract.", **kwargs)


def decision(r, layer="L1_rct", route="EXCLUDE", **kwargs):
    return Decision(r.review_id, r.record_id, layer, route, **kwargs)


def test_no_votes_and_l4_alone_never_exclude():
    r = record()
    for outputs in ({}, {"L4_recovery": [decision(r, "L4_recovery")]}):
        (final,) = combine([r], outputs)
        assert final.route == "HUMAN"
        assert final.reason == "rule=no_exclusion_evidence"


def test_clean_exclusion_and_purity():
    records = [record()]
    outputs = {"L1_rct": [decision(records[0], score=0.01)]}
    before = deepcopy((records, outputs))
    first = combine(records, outputs)
    assert first == combine(records, outputs)
    assert first[0].route == "EXCLUDE"
    assert first[0].reason == "rule=supported_exclusion [not L3-audited]"
    assert (records, outputs) == before


@pytest.mark.parametrize("flag", sorted(HARD_FLAGS))
def test_each_hard_flag_overrides_even_confident_l3(flag):
    r = record()
    outputs = {
        "L1_rct": [decision(r)],
        "L2_pico": [decision(r, "L2_pico", "HUMAN", flags=[flag])],
        "L3_llm": [decision(r, "L3_llm", score=0.01)],
    }
    final = combine([r], outputs)[0]
    assert final.route == "HUMAN" and flag in final.flags
    assert final.reason.startswith("rule=override")


@pytest.mark.parametrize("abstract", [None, "", "  "])
def test_missing_abstract_overrides_l1(abstract):
    r = replace(record(), abstract=abstract)
    final = combine([r], {"L1_rct": [decision(r)]})[0]
    assert final.route == "HUMAN" and "missing_abstract" in final.flags


def test_custom_hard_flag_remains_binding_after_adjudication():
    r = record()
    outputs = {"L1_rct": [decision(r)],
               "L2_pico": [decision(r, "L2_pico", "HUMAN", flags=["custom"])],
               "L3_llm": [decision(r, "L3_llm", score=0.01)]}
    config = CombineConfig(hard_flags=HARD_FLAGS | {"custom"})
    assert "custom" in combine([r], outputs, config)[0].flags
    assert combine([r], outputs)[0].route == "EXCLUDE"


@pytest.mark.parametrize("route", ["HUMAN", "EXCLUDE"])
def test_l4_flags_always_veto(route):
    r = record()
    outputs = {"L1_rct": [decision(r)],
               "L4_recovery": [decision(r, "L4_recovery", route, flags=["registry_id"])]}
    final = combine([r], outputs, CombineConfig(hard_flags=frozenset()))[0]
    assert final.route == "HUMAN"
    assert {"recovery_flag", "registry_id"} <= set(final.flags)


def test_confident_not_rct_vs_relevant_requires_adjudication():
    r = record()
    outputs = {"L1_rct": [decision(r, score=0.001)],
               "L2_pico": [decision(r, "L2_pico", "HUMAN", score=0.99)]}
    # audit mode never sends a contradicted record to L3: it goes to a human outright
    assert plan_l3([r], outputs) == ([], set())
    final = combine([r], outputs)[0]
    assert final.route == "HUMAN" and final.flags == ["disagreement"]
    assert "l2_relevant_vs_l1_not_rct" in final.reason


@pytest.mark.parametrize("score", [0.45, 0.5, 0.55])
@pytest.mark.parametrize("layer", ["L1_rct", "L2_pico", "L3_llm"])
def test_uncertainty_band_inclusive(score, layer):
    r = record()
    final = combine([r], {layer: [decision(r, layer, score=score)]})[0]
    assert final.route == "HUMAN" and final.flags == ["disagreement"]


def test_configurable_band_and_threshold():
    r = record()
    outputs = {"L1_rct": [decision(r, score=0.19)]}
    config = CombineConfig(thresholds={"L1_rct": 0.2}, uncertainty_bands={"L1_rct": 0.02})
    assert combine([r], outputs, config)[0].route == "HUMAN"
    assert combine([r], outputs)[0].route == "EXCLUDE"


@pytest.mark.parametrize("route,score,expected", [
    ("EXCLUDE", 0.01, "EXCLUDE"), ("EXCLUDE", 0.5, "HUMAN"), ("HUMAN", 0.99, "HUMAN"),
])
def test_l3_adjudication(route, score, expected):
    # adjudicate mode: L3 may resolve an uncertainty-only contradiction
    r = record()
    outputs = {"L1_rct": [decision(r, score=0.5)],
               "L2_pico": [decision(r, "L2_pico", "HUMAN", score=0.7)],
               "L3_llm": [decision(r, "L3_llm", route, score=score)]}
    assert combine([r], outputs, CombineConfig(l3_mode="adjudicate"))[0].route == expected
    # default audit mode: L3 can never resolve a contradiction
    assert combine([r], outputs)[0].route == "HUMAN"


def test_budget_overflow_and_admitted_subset():
    rs = [record(str(i)) for i in range(3)]
    outputs = {"L1_rct": [decision(r, score=0.5) for r in rs]}
    config = CombineConfig(max_l3_records=1, l3_mode="adjudicate")
    admitted, overflow = plan_l3(rs, outputs, config)
    assert admitted == rs[:1] and overflow == {r.key for r in rs[1:]}
    outputs["L3_llm"] = [decision(rs[0], "L3_llm", score=0.01)]
    final = combine(rs, outputs, config, l3_records=admitted, budget_overflow=overflow)
    assert final[0].route == "EXCLUDE"
    assert all(d.route == "HUMAN" and "l3_budget" in d.flags for d in final[1:])


def test_pure_combiner_rejects_precomputed_l3_over_budget():
    rs = [record("1"), record("2")]
    final = combine(rs, {"L3_llm": [decision(r, "L3_llm") for r in rs]},
                    CombineConfig(max_l3_records=0))
    assert all(d.route == "HUMAN" and "l3_budget" in d.flags for d in final)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "wrong_key", "wrong_layer",
                                   "bad_route", "bad_score", "bad_flags", "missing_abstract"])
def test_contract_failure_makes_entire_batch_human(defect):
    rs = [record("1"), record("2")]
    ds = [decision(r, "L2_pico") for r in rs]
    if defect == "missing":
        ds.pop()
    elif defect == "duplicate":
        ds[1] = ds[0]
    elif defect == "wrong_key":
        ds[0].record_id = "unknown"
    elif defect == "wrong_layer":
        ds[0].layer = "L1_rct"
    elif defect == "bad_route":
        ds[0].route = "INCLUDE"
    elif defect == "bad_score":
        ds[0].score = float("nan")
    elif defect == "bad_flags":
        ds[0].flags = "uncertain"
    else:
        rs[0].abstract = None
    final = combine(rs, {"L2_pico": ds})
    assert len(final) == len(rs)
    assert all(d.route == "HUMAN" and d.flags == ["layer_contract"] for d in final)


@pytest.mark.parametrize("kwargs", [
    {"max_l3_records": -1}, {"max_l3_records": True},
    {"uncertainty_bands": {"L1_rct": -0.1}},
    {"thresholds": {"L1_rct": float("nan")}},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CombineConfig(**kwargs)


def test_l1_pass_is_not_a_relevance_vote_so_l2_can_exclude():
    # Regression: L1 HUMAN ("is an RCT, pass on") + L2 confident EXCLUDE must exclude;
    # treating any EXCLUDE/HUMAN mix as disagreement made L2 unable to exclude anything.
    r = record()
    outputs = {"L1_rct": [decision(r, route="HUMAN", score=0.98)],
               "L2_pico": [decision(r, "L2_pico", "EXCLUDE", score=0.02)]}
    assert combine([r], outputs)[0].route == "EXCLUDE"


def test_unflagged_l4_human_is_an_objection():
    # Regression: an L4 HUMAN route with no flags was ignored, letting an exclusion through.
    r = record()
    outputs = {"L2_pico": [decision(r, "L2_pico", "EXCLUDE", score=0.01)],
               "L4_recovery": [decision(r, "L4_recovery", "HUMAN")]}
    final = combine([r], outputs)[0]
    assert final.route == "HUMAN" and "recovery_flag" in final.flags


def test_audit_l3_objection_reverses_exclusion_and_l3_exclude_cannot_resolve():
    r = record()
    base = {"L1_rct": [decision(r, route="HUMAN", score=0.99)],
            "L2_pico": [decision(r, "L2_pico", "EXCLUDE", score=0.2)]}
    obj = combine([r], {**base, "L3_llm": [decision(r, "L3_llm", "HUMAN", score=0.8)]})[0]
    assert obj.route == "HUMAN" and "l3_objects" in obj.reason
    unc = {"L2_pico": [decision(r, "L2_pico", "EXCLUDE", score=0.52)],
           "L3_llm": [decision(r, "L3_llm", "EXCLUDE", score=0.01)]}
    assert combine([r], unc)[0].route == "HUMAN"


def test_audit_plan_picks_highest_l2_scores_and_has_no_overflow():
    rs = [record(str(i)) for i in range(4)]
    scores = [0.1, 0.3, 0.05, 0.2]
    outputs = {"L2_pico": [decision(r, "L2_pico", "EXCLUDE", score=s) for r, s in zip(rs, scores)]}
    admitted, overflow = plan_l3(rs, outputs, CombineConfig(max_l3_records=2))
    assert [r.record_id for r in admitted] == ["1", "3"] and overflow == set()


def test_invalid_l3_mode():
    with pytest.raises(ValueError):
        CombineConfig(l3_mode="vote")

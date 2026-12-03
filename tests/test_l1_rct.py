import pytest

from srs.layers.base import check_contract
from srs.layers.l1_rct import (DEFAULT_THRESHOLD, L1RCT, UnavailableModel, apply_rules,
                               text_signals)
from srs.records import Criteria, Record

RCT = Criteria("r", design="RCT")


class FixedModel:
    """Returns a constant P(RCT) for every record (stands in for the real model)."""
    def __init__(self, p):
        self.p = p
        self.model_id = f"fixed({p})"
        self.calls = 0

    def predict_proba(self, records):
        self.calls += 1
        return [self.p for _ in records]


class BoomModel:
    model_id = "boom"

    def predict_proba(self, records):
        raise RuntimeError("weights not found")


def rec(i, title="", abstract="x", **kw):
    return Record("r", str(i), title=title, abstract=abstract, **kw)


COHORT = ("We analysed 1200 adults from a regional registry. Exposure to statins was "
          "associated with lower mortality after adjustment for age and sex.")


def decide(records, p=0.001, criteria=RCT, **kw):
    layer = L1RCT(model=FixedModel(p), **kw)
    ds = layer.decide(records, criteria)
    check_contract(records, ds, "L1_rct")
    return ds


# ------------------------------------------------------------------ contract

def test_contract_and_layer_name():
    rs = [rec(1, "A cohort", COHORT), rec(2, "x", None), rec(3, "A randomised trial", "Patients were randomised.")]
    ds = decide(rs)
    assert [d.layer for d in ds] == ["L1_rct"] * 3
    assert L1RCT.name == "L1_rct"


def test_empty_input():
    assert L1RCT(model=FixedModel(0.0)).decide([], RCT) == []


def test_clear_non_rct_excluded_when_rules_and_model_agree():
    d = decide([rec(1, "Statins and mortality: a registry cohort", COHORT)], p=0.001)[0]
    assert d.route == "EXCLUDE" and d.flags == [] and d.score == pytest.approx(0.001)


def test_model_alone_cannot_exclude_when_rules_see_trial_words():
    d = decide([rec(1, "Effect of drug X", "Participants received drug X or placebo for 12 weeks.")], p=0.0)[0]
    assert d.route == "HUMAN"


def test_rules_alone_cannot_exclude_when_model_disagrees():
    d = decide([rec(1, "Statins and mortality", COHORT)], p=0.9)[0]
    assert d.route == "HUMAN" and "rules_model_disagree" in d.flags
    d = decide([rec(1, "Statins and mortality", COHORT)], p=0.3)[0]
    assert d.route == "HUMAN" and d.flags == []       # uncertain, not a disagreement


def test_threshold_is_a_parameter():
    r = [rec(1, "Statins and mortality", COHORT)]
    assert decide(r, p=0.2)[0].route == "HUMAN"
    assert decide(r, p=0.2, threshold=0.3)[0].route == "EXCLUDE"
    assert DEFAULT_THRESHOLD <= 0.05
    with pytest.raises(ValueError):
        L1RCT(threshold=1.0)


# ------------------------------------------------------------------ planted keeps

@pytest.mark.parametrize("title,abstract", [
    ("Hand hygiene in schools", "In this cluster-randomised trial, 40 schools were assigned to the programme or usual practice."),
    ("Caffeine and sleep", "A randomised crossover study in 24 healthy volunteers."),
    ("Early mobilisation after surgery", "Patients were allocated at random to early or delayed mobilisation."),
    ("Vitamin D in winter", "Participants were randomly assigned to vitamin D or placebo."),
    ("Exercise for back pain", "We conducted an RCT in primary care."),
    ("Acupuncture for migraine", "Patients were assigned by sealed envelopes to two arms."),
    ("Stepped care", "A stepped-wedge design across 12 practices was used."),
    ("A trial of X (NCT01234567)", "Outcomes are reported."),
])
def test_planted_rcts_are_never_excluded(title, abstract):
    d = decide([rec(1, title, abstract)], p=0.0)[0]   # even a model that says "certainly not"
    assert d.route == "HUMAN", (title, d.reason)


def test_secondary_analysis_and_protocol_are_kept():
    rs = [rec(1, "Secondary analysis of the ABC trial", "A post hoc analysis of a randomized controlled trial."),
          rec(2, "Study protocol for the XYZ study", "This protocol describes a randomised trial of ...")]
    assert [d.route for d in decide(rs, p=0.0)] == ["HUMAN", "HUMAN"]


def test_rct_pubtype_is_kept_even_without_text_signal():
    d = decide([rec(1, "Drug A in heart failure", COHORT, pub_types=["Randomized Controlled Trial"])], p=0.0)[0]
    assert d.route == "HUMAN"


# ------------------------------------------------------------------ negations

@pytest.mark.parametrize("text", [
    "This non-randomised study compared two cohorts.",
    "A nonrandomized comparison of outcomes.",
    "Patients were not randomized; allocation followed preference.",
    "A quasi-randomised design was used.",
    "Participants were not randomly assigned.",
])
def test_negated_randomisation_is_not_rct_evidence(text):
    pos, _, neg = text_signals(text)
    assert neg and not pos, (text, pos)


def test_negated_randomisation_still_never_excluded_on_rules():
    # A negation makes the rule verdict UNSURE, which cannot be excluded.
    r = rec(1, "Outcomes after surgery", "This non-randomised study compared two cohorts of patients.")
    assert apply_rules(r).verdict == "UNSURE"
    assert decide([r], p=0.0)[0].route == "HUMAN"


def test_negation_does_not_hide_a_real_positive():
    pos, _, neg = text_signals("We randomised 200 patients; a non-randomised registry cohort was also followed.")
    assert neg and "randomised" in pos


def test_background_mention_of_trials_is_kept():
    r = rec(1, "Prognosis of disease Y", "No randomised trials have evaluated this. We report a cohort.")
    assert decide([r], p=0.0)[0].route == "HUMAN"


def test_random_sampling_is_not_rct_evidence():
    pos, _, _ = text_signals("A random sample of households was surveyed; a random-effects model was used.")
    assert pos == []


# ------------------------------------------------------------------ missing abstract

def test_missing_abstract_goes_human_and_skips_model():
    m = FixedModel(0.0)
    r = rec(1, "Statins and mortality", None)
    d = L1RCT(model=m).decide([r], RCT)[0]
    assert d.route == "HUMAN" and "missing_abstract" in d.flags and m.calls == 0


def test_missing_abstract_metadata_exclusion_needs_pubtype_and_title():
    rs = [rec(1, "Statin therapy: a systematic review", None, pub_types=["Systematic Review"]),
          rec(2, "Editorial: the future of cardiology", None, pub_types=["Editorial"]),
          rec(3, "Statin therapy in the elderly", None, pub_types=["Review"]),            # title disagrees
          rec(4, "Statin therapy: a systematic review", None),                             # no pub type
          rec(5, "Randomised trials of statins: a systematic review", None, pub_types=["Systematic Review"]),
          rec(6, "Letter: drug X", None, pub_types=["Letter", "Randomized Controlled Trial"])]
    routes = [d.route for d in decide(rs, p=0.0, nonprimary_extension=True)]
    assert routes == ["EXCLUDE", "EXCLUDE", "HUMAN", "HUMAN", "HUMAN", "HUMAN"]


# Requirement (DEVIATIONS D3): by default Gate 1 excludes ONLY what was calibrated --
# abstract present AND rule verdict NOT_RCT AND P(RCT) < t. Anything else goes HUMAN.
def test_default_rule_is_the_calibrated_d3_predicate():
    rs = [rec(1, "Statin therapy: a systematic review", None, pub_types=["Systematic Review"]),
          rec(2, "Statin therapy: a systematic review", "We pooled randomised trials of statins.",
              pub_types=["Systematic Review"]),
          rec(3, "Statin therapy: a systematic review", "Possibly randomised studies were pooled.",
              pub_types=["Systematic Review"]),
          rec(4, "Statins and mortality", COHORT)]
    assert apply_rules(rs[1]).nonprimary and apply_rules(rs[1]).verdict == "RCT"
    routes = [d.route for d in decide(rs, p=0.0)]
    assert routes == ["HUMAN", "HUMAN", "HUMAN", "EXCLUDE"]


def test_nonprimary_extension_is_opt_in_and_widens_exclusion():
    r = rec(2, "Statin therapy: a systematic review", "We pooled randomised trials of statins.",
            pub_types=["Systematic Review"])
    assert decide([r], p=0.0)[0].route == "HUMAN"
    assert decide([r], p=0.0, nonprimary_extension=True)[0].route == "EXCLUDE"


# ------------------------------------------------------------------ design != RCT

@pytest.mark.parametrize("design", ["any", "RCT+quasi"])
def test_disabled_for_non_rct_design(design):
    m = FixedModel(0.0)
    rs = [rec(1, "Statins", COHORT), rec(2, "x", None, pub_types=["Editorial"])]
    ds = L1RCT(model=m).decide(rs, Criteria("r", design=design))
    check_contract(rs, ds, "L1_rct")
    assert all(d.route == "HUMAN" and d.reason == f"L1 disabled for design={design}" for d in ds)
    assert m.calls == 0


# ------------------------------------------------------------------ fail closed

@pytest.mark.parametrize("model", [BoomModel(), UnavailableModel()])
def test_model_error_fails_closed(model):
    rs = [rec(1, "Statins and mortality", COHORT), rec(2, "A randomised trial", "Patients were randomised.")]
    ds = L1RCT(model=model).decide(rs, RCT)
    check_contract(rs, ds, "L1_rct")
    assert [d.route for d in ds] == ["HUMAN", "HUMAN"]
    assert "layer_error" in ds[0].flags
    assert "model_unavailable" in ds[1].flags


def test_default_layer_has_no_model_and_never_excludes_abstracts():
    rs = [rec(1, "Statins and mortality", COHORT)]
    d = L1RCT().decide(rs, RCT)[0]
    assert d.route == "HUMAN" and "layer_error" in d.flags


class BadModel:
    def __init__(self, out):
        self.out = out
        self.model_id = "bad"

    def predict_proba(self, records):
        return self.out


@pytest.mark.parametrize("out", [[], [1.5], [float("nan")], ["abc"]])
def test_malformed_model_output_fails_closed(out):
    rs = [rec(1, "Statins and mortality", COHORT)]
    d = L1RCT(model=BadModel(out)).decide(rs, RCT)[0]
    assert d.route == "HUMAN" and "layer_error" in d.flags


def test_model_none_for_one_record_fails_closed_for_that_record():
    rs = [rec(1, "Statins and mortality", COHORT), rec(2, "Statins and mortality", COHORT)]
    ds = L1RCT(model=BadModel([None, 0.0])).decide(rs, RCT)
    assert ds[0].route == "HUMAN" and "layer_error" in ds[0].flags
    assert ds[1].route == "EXCLUDE"


def test_rule_crash_fails_closed(monkeypatch):
    import srs.layers.l1_rct as m

    def boom(r):
        raise ValueError("bad record")
    monkeypatch.setattr(m, "apply_rules", boom)
    rs = [rec(1, "Statins", COHORT)]
    d = L1RCT(model=FixedModel(0.0)).decide(rs, RCT)[0]
    assert d.route == "HUMAN" and "layer_error" in d.flags


def test_d3_rct_filtered_search_never_excludes():
    from srs.layers.l1_rct import L1RCT
    from srs.records import Criteria, Record

    class Zero:
        def predict_proba(self, recs):
            return [0.0] * len(recs)

    rec = Record(review_id="r", record_id="x", title="Bone density in a cohort", abstract="A cohort of adults.")
    crit = Criteria("r", design="RCT")
    assert L1RCT(model=Zero(), threshold=0.5).decide([rec], crit)[0].route == "EXCLUDE"   # control
    for l1 in (L1RCT(model=Zero(), threshold=0.5, search_rct_filtered=True), L1RCT(model=Zero(), threshold=None)):
        d = l1.decide([rec], crit)[0]
        assert d.route == "HUMAN" and "D3" in d.reason

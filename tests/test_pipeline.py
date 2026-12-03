import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from srs import pipeline
from srs.bench.run import final_routes, main as bench_main
from srs.layers.base import make
from srs.layers.l4_recovery import L4Recovery
from srs.records import Criteria, Decision, Record, read_jsonl, write_jsonl


class FakeLayer:
    model = "fake-v1"

    def __init__(self, name, route="EXCLUDE", *, score=0.01, flags=()):
        self.name, self.route, self.score, self.flags = name, route, score, flags
        self.calls = []

    def decide(self, records, criteria):
        self.calls.append(([r.key for r in records], criteria.review_id))
        return [make(r, self.name, self.route, score=self.score, flags=self.flags,
                     model=self.model) for r in records]


def rec(i="1", review="rev", **kwargs):
    return Record(review, i, abstract="Trial methods and results.", **kwargs)


def finals(decisions):
    return [d for d in decisions if d.layer == "COMBINE"]


def test_planted_included_record_is_recovered():
    rs = [rec(label=1)]
    ds = pipeline.screen(rs, Criteria("rev"), [
        FakeLayer("L1_rct"), FakeLayer("L2_pico", "HUMAN", flags=["uncertain"])])
    assert finals(ds)[0].route == "HUMAN"
    assert "uncertain" in finals(ds)[0].flags
    assert len(ds) == 4


def test_l4_prior_match_reverses_exclusion(tmp_path):
    path = tmp_path / "prior.jsonl"
    path.write_text('{"pmid": "123"}\n', encoding="utf-8")
    ds = pipeline.screen([rec(pmid="123")], Criteria("rev"), [FakeLayer("L1_rct")],
                         pipeline.PipelineConfig(prior_ma_paths=(str(path),)))
    assert "recovery_flag" in finals(ds)[0].flags


def test_no_layers_stays_human_and_no_duplicate_combine():
    rs = [rec("1"), rec("2")]
    ds = pipeline.screen(rs, Criteria("rev"), layers=[])
    assert len(finals(ds)) == 2
    assert all(d.route == "HUMAN" for d in finals(ds))
    assert len([d for d in ds if d.layer == "L4_recovery"]) == 2


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_l3_adjudicate_budget_is_global_across_reviews(budget):
    rs = [rec("1", "b"), rec("1", "a"), rec("2", "b")]
    l3 = FakeLayer("L3_llm")
    cfg = pipeline.PipelineConfig(max_l3_records=budget, l3_mode="adjudicate")
    layers = lambda: [FakeLayer("L1_rct", score=0.5), FakeLayer("L2_pico", "HUMAN", score=0.7)]
    ds = pipeline.screen(rs, [Criteria("a"), Criteria("b")], [l3, *layers()], cfg)
    seen = [key for keys, _ in l3.calls for key in keys]
    assert set(seen) == {r.key for r in rs[:budget]}
    assert len(seen) == budget
    final = finals(ds)
    assert [d.record_id for d in final] == [r.record_id for r in rs]
    assert all(d.route == "EXCLUDE" for d in final[:budget])
    assert all(d.route == "HUMAN" and "l3_budget" in d.flags for d in final[budget:])
    again = pipeline.screen(rs, [Criteria("a"), Criteria("b")], [*layers(), FakeLayer("L3_llm")], cfg)
    assert [d.route for d in finals(again)] == [d.route for d in final]


def test_l3_audit_objection_reverses_budgeted_exclusions():
    rs = [rec("1"), rec("2"), rec("3")]
    l3 = FakeLayer("L3_llm", "HUMAN", score=0.9)
    l2 = FakeLayer("L2_pico", score=0.2)
    ds = pipeline.screen(rs, Criteria("rev"), [FakeLayer("L1_rct", "HUMAN", score=0.99), l2, l3],
                         pipeline.PipelineConfig(max_l3_records=1))
    final = finals(ds)
    assert sum(1 for keys, _ in l3.calls for _k in keys) == 1
    assert [d.route for d in final] == ["HUMAN", "EXCLUDE", "EXCLUDE"]
    assert "not L3-audited" in final[1].reason


def test_absent_l3_and_hard_flagged_cases():
    rs = [rec()]
    l3 = FakeLayer("L3_llm")
    ds = pipeline.screen(rs, Criteria("rev"), [
        FakeLayer("L1_rct"), FakeLayer("L2_pico", "HUMAN", flags=["layer_error"]), l3])
    assert not l3.calls
    assert finals(ds)[0].route == "HUMAN"
    ds = pipeline.screen(rs, Criteria("rev"), [
        FakeLayer("L1_rct"), FakeLayer("L2_pico", "HUMAN", score=0.95)])
    assert finals(ds)[0].flags == ["disagreement"]


@pytest.mark.parametrize("broken_name", ["L1_rct", "L3_llm", "L4_recovery"])
def test_contract_failure_in_one_review_vetoes_entire_run(broken_name):
    class Broken(FakeLayer):
        def decide(self, records, criteria):
            if criteria.review_id == "b":
                return []
            return super().decide(records, criteria)
    layers = [FakeLayer("L1_rct"), FakeLayer("L2_pico", "HUMAN")]
    layers = [layer for layer in layers if layer.name != broken_name]
    layers.append(Broken(broken_name))
    rs = [rec("1", "a"), rec("2", "b")]
    final = finals(pipeline.screen(rs, [Criteria("a"), Criteria("b")], layers))
    assert len(final) == 2
    assert all(d.route == "HUMAN" and "layer_contract" in d.flags for d in final)


def test_invalid_output_is_replaced_with_valid_audit_decisions(tmp_path):
    class Broken(FakeLayer):
        def decide(self, records, criteria):
            return [Decision("rev", "1", self.name, "INCLUDE")]
    ds = pipeline.screen([rec()], Criteria("rev"), [Broken("L1_rct")])
    path = tmp_path / "decisions.jsonl"
    write_jsonl(path, ds)
    assert all(d.route == "HUMAN" for d in finals(list(read_jsonl(path, Decision))))


def test_runtime_exception_is_human_not_exclusion():
    class Broken(FakeLayer):
        def decide(self, records, criteria):
            raise TimeoutError("model timeout")
    ds = pipeline.screen([rec()], Criteria("rev"), [
        FakeLayer("L1_rct"), Broken("L2_pico")])
    assert finals(ds)[0].route == "HUMAN"
    assert "layer_error" in finals(ds)[0].flags


def test_default_import_failures_are_logged_and_fail_closed(monkeypatch, caplog):
    def unavailable(name):
        raise ImportError(name)
    monkeypatch.setattr(pipeline.importlib, "import_module", unavailable)
    ds = pipeline.screen([rec()], Criteria("rev"))
    assert finals(ds)[0].route == "HUMAN"
    assert caplog.text.count("Skipping unavailable layer") == 3


def test_available_default_layer_is_loaded(monkeypatch):
    def imported(name):
        if name.endswith("l1_rct"):
            return SimpleNamespace(L1RCT=lambda: FakeLayer("L1_rct"))
        raise ImportError(name)
    monkeypatch.setattr(pipeline.importlib, "import_module", imported)
    assert finals(pipeline.screen([rec()], Criteria("rev")))[0].route == "EXCLUDE"


def test_missing_abstract_and_mutating_layer_cannot_erase_recovery():
    class Mutating(FakeLayer):
        def decide(self, records, criteria):
            for r in records:
                r.title, r.abstract = "", "invented"
            return super().decide(records, criteria)
    r = Record("rev", "1", title="(NCT01234567)", abstract=None)
    ds = pipeline.screen([r], Criteria("rev"), [Mutating("L1_rct")])
    assert {"missing_abstract", "recovery_flag"} <= set(finals(ds)[0].flags)
    assert r.abstract is None and r.title == "(NCT01234567)"


def test_end_to_end_cli_output_is_scored_by_unchanged_benchmark(tmp_path, monkeypatch):
    rs = [rec("positive", label=1, title="(NCT01234567)"),
          rec("negative", label=0, title="Unrelated observational study")]
    records = tmp_path / "records.jsonl"
    criteria = tmp_path / "criteria.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    report = tmp_path / "report.json"
    write_jsonl(records, rs)
    write_jsonl(criteria, [Criteria("rev")])
    monkeypatch.setattr(pipeline, "_default_layers", lambda config=None: [FakeLayer("L1_rct")])
    assert pipeline.main(["--records", str(records), "--criteria", str(criteria),
                          "--out", str(decisions)]) == 0
    loaded = list(read_jsonl(decisions, Decision))
    assert final_routes(loaded) == {rs[0].key: "HUMAN", rs[1].key: "EXCLUDE"}
    assert bench_main(["--records", str(records), "--decisions", str(decisions),
                       "--out", str(report)]) == 0
    scored = json.loads(report.read_text(encoding="utf-8"))
    assert scored["n_records"] == 2
    assert scored["recall_pooled"]["x"] == 1
    assert scored["specificity_pooled"]["x"] == 1
    assert scored["n_undecided_counted_as_human"] == 0


def test_module_cli_subprocess(tmp_path):
    records, criteria, output = [tmp_path / name for name in ("r.jsonl", "c.jsonl", "d.jsonl")]
    write_jsonl(records, [Record("rev", "1", title="(NCT01234567)")])
    write_jsonl(criteria, [Criteria("rev")])
    result = subprocess.run([sys.executable, "-m", "srs.pipeline", "--records", str(records),
                             "--criteria", str(criteria), "--out", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert finals(list(read_jsonl(output, Decision)))[0].route == "HUMAN"


def test_empty_records_and_invalid_inputs():
    assert pipeline.screen([], Criteria("rev"), []) == []
    with pytest.raises(ValueError, match="duplicate record"):
        pipeline.screen([rec(), rec()], Criteria("rev"), [])
    with pytest.raises(ValueError, match="missing criteria"):
        pipeline.screen([rec()], Criteria("other"), [])


def test_none_output_is_a_contract_failure_for_the_whole_run():
    class Broken(FakeLayer):
        def decide(self, records, criteria):
            return None if criteria.review_id == "b" else super().decide(records, criteria)
    rs = [rec("1", "a"), rec("2", "b")]
    ds = pipeline.screen(rs, [Criteria("a"), Criteria("b")], [Broken("L1_rct")])
    assert all(d.route == "HUMAN" and "layer_contract" in d.flags for d in finals(ds))


def test_d3_flag_reaches_l1_and_gate1_never_excludes():
    from srs.layers.l1_rct import L1RCT

    class Zero:
        def predict_proba(self, recs):
            return [0.0] * len(recs)
    cfg = pipeline.PipelineConfig(search_rct_filtered=True)
    l1 = [l for l in pipeline._default_layers(cfg) if l.name == "L1_rct"][0]
    assert l1.search_rct_filtered is True
    assert not [l for l in pipeline._default_layers(pipeline.PipelineConfig()) if getattr(l, "search_rct_filtered", False)]


def test_l2_config_threshold_band_and_band_routing(tmp_path):
    """Ensemble spec -> L2 threshold/band; a band score goes HUMAN unless Gate 3 adjudicates
    with a clean exclusion; a below-floor score is a supported exclusion."""
    import math
    spec = tmp_path / "l2.json"
    spec.write_text(json.dumps({"members": ["unused"], "threshold_logit": 0.0, "band_floor_logit": -2.0}))
    factory, t_p, band = pipeline.load_l2_config(spec)
    assert t_p == pytest.approx(0.5) and band == pytest.approx(0.5 - 1 / (1 + math.exp(2)))
    base = pipeline.PipelineConfig()
    cfg = pipeline.PipelineConfig(thresholds={**base.thresholds, "L2_pico": t_p},
                                  uncertainty_bands={**base.uncertainty_bands, "L2_pico": band},
                                  l3_mode="adjudicate")
    in_band, below = 0.3, 0.05
    for score, l3_route, want in ((in_band, None, "HUMAN"), (in_band, "EXCLUDE", "EXCLUDE"),
                                  (in_band, "HUMAN", "HUMAN"), (below, None, "EXCLUDE")):
        layers = [FakeLayer("L2_pico", "EXCLUDE", score=score)]
        if l3_route:
            layers.append(FakeLayer("L3_llm", l3_route, score=None))
        assert finals(pipeline.screen([rec()], Criteria("rev"), layers, cfg))[0].route == want, (score, l3_route)


def test_l2_config_rejects_floor_above_threshold(tmp_path):
    spec = tmp_path / "l2.json"
    spec.write_text(json.dumps({"members": [], "threshold_logit": -1.0, "band_floor_logit": 0.0}))
    with pytest.raises(ValueError):
        pipeline.load_l2_config(spec)


def test_no_l2_config_means_no_gate2_layer():
    names = [l.name for l in pipeline._default_layers(pipeline.PipelineConfig())]
    assert "L2_pico" not in names


def test_l1_weights_load_robotsearch_at_frozen_threshold(monkeypatch):
    import srs.layers.robotsearch_port as rp
    seen = {}

    class FakeRS:
        model_id = "fake-rs"

        def __init__(self, path, filter_class):
            seen.update(path=path, filter_class=filter_class)

        def predict_proba(self, records):
            return [0.1 for _ in records]

    monkeypatch.setattr(rp, "RobotSearchRCT", FakeRS)
    cfg = pipeline.PipelineConfig(l1_weights="W", l1_threshold=0.475)
    l1 = next(l for l in pipeline._default_layers(cfg) if l.name == "L1_rct")
    assert seen == {"path": "W", "filter_class": "svm_cnn"}
    assert l1.threshold == 0.475 and not l1.nonprimary_extension
    cohort = Record("r", "1", title="Statins and mortality",
                    abstract="We analysed 1200 adults from a registry; statins were associated with lower mortality.")
    assert l1.decide([cohort], Criteria("r", design="RCT"))[0].route == "EXCLUDE"


def test_l1_weights_without_threshold_refuses():
    with pytest.raises(ValueError):
        pipeline.load_l1(pipeline.PipelineConfig(l1_weights="W"))


def test_frozen_l1_threshold_has_no_combiner_band():
    from srs.combine import contradictions
    extra = pipeline.frozen_thresholds(l1_threshold=0.475)
    cfg = pipeline.PipelineConfig(**extra)
    assert cfg.thresholds["L1_rct"] == 0.475 and cfg.uncertainty_bands["L1_rct"] == 0.0
    r = Record("r", "1", title="t", abstract="a")
    d = make(r, "L1_rct", "EXCLUDE", score=0.46, reason="not RCT")
    assert contradictions([d], cfg) == set()              # calibrated rule: p < t excludes
    assert "uncertain_score" in contradictions([d], pipeline.PipelineConfig())   # old default band
    assert pipeline.frozen_thresholds() == {}

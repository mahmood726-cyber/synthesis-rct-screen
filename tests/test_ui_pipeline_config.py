"""The UI runs the REAL pipeline with the frozen Gate 1 (D3) + Gate 2 (D4) configuration.

No model is loaded: srs.pipeline.load_l1 and the Gate 2 layer factory are monkeypatched with
fakes; L3 is made unavailable. Everything else (frozen_thresholds, screen, combine) is real.
"""
import hashlib
import json
import math
from pathlib import Path

import pytest

import srs.pipeline as pipeline
import srs.ui.runconfig as rc
from srs.layers.base import make
from srs.ui.project import Project

from test_ui import CRIT, RIS

T1 = 0.475


class FakeL1:
    name = "L1_rct"
    model = "FAKE-RobotSearch@test"

    def decide(self, records, criteria):
        out = []
        for r in records:
            if r.abstract and "randomly" not in r.abstract:
                out.append(make(r, self.name, "EXCLUDE", score=0.01, reason="fake not RCT", model=self.model))
            else:
                out.append(make(r, self.name, "HUMAN", score=0.99, reason="fake RCT", model=self.model))
        return out


class FakeL2:
    name = "L2_pico"
    model = "FAKE-ensemble@test"

    def decide(self, records, criteria):
        return [make(r, self.name, "HUMAN", score=0.5, reason="fake relevant", model=self.model)
                for r in records]


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    weights = tmp_path / "rs_weights"
    weights.mkdir()
    (weights / "rct_svm.pck").write_bytes(b"svm")
    (weights / "rct_cnn.h5").write_bytes(b"cnn")
    l2 = tmp_path / "l2_ensemble_d4.json"
    l2.write_text(json.dumps({"members": ["m1", "m2"], "aggregation": "mean_logit",
                              "threshold_logit": -4.65, "band_floor_logit": -5.7218}), encoding="utf-8")
    seen = {}

    def fake_load_l1(config):
        seen["l1_threshold"] = config.l1_threshold
        seen["l1_weights"] = config.l1_weights
        if config.l1_weights and config.l1_threshold is None:
            raise ValueError("--l1-weights needs --l1-threshold")
        return FakeL1()

    real_l2 = pipeline.load_l2_config

    def fake_load_l2(path):
        _, t, band = real_l2(path)
        return FakeL2, t, band

    real_screen = pipeline.screen

    def spy_screen(records, criteria, layers=None, config=None):
        seen["config"] = config
        seen["layers"] = layers
        return real_screen(records, criteria, layers=layers, config=config)

    monkeypatch.setattr(pipeline, "load_l1", fake_load_l1)
    monkeypatch.setattr(pipeline, "load_l2_config", fake_load_l2)
    monkeypatch.setattr(pipeline, "screen", spy_screen)
    monkeypatch.setattr(rc, "build_l3", lambda settings, mod: (_ for _ in ()).throw(RuntimeError("no ollama in tests")))
    settings = rc.PipelineSettings(l1_weights=str(weights), l1_threshold=T1, l2_config=str(l2))
    return {"settings": settings, "seen": seen, "l2": l2, "weights": weights}


def run(tmp_path, settings) -> Project:
    p = Project(tmp_path / "proj", pipeline_settings=settings)
    p.upload("tiny.ris", RIS.encode())
    p.set_criteria(CRIT)
    p.start_run(background=False)
    return p


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def test_frozen_gate1_gate2_reach_the_real_pipeline(tmp_path, frozen):
    p = run(tmp_path, frozen["settings"])
    assert p.state["run"]["status"] == "done", p.state["run"]
    cfg = frozen["seen"]["config"]
    assert cfg.l1_threshold == T1 and cfg.l1_weights == frozen["settings"].l1_weights
    assert cfg.thresholds["L1_rct"] == T1 and cfg.uncertainty_bands["L1_rct"] == 0.0
    assert math.isclose(cfg.thresholds["L2_pico"], sig(-4.65))
    assert math.isclose(cfg.uncertainty_bands["L2_pico"], sig(-4.65) - sig(-5.7218))
    assert cfg.l2_config == frozen["settings"].l2_config
    assert [l.name for l in frozen["seen"]["layers"]] == ["L1_rct", "L2_pico"]
    # the fake gates excluded the two cohort records, the RCT and the no-abstract record go HUMAN
    st = p.status()
    assert {k: s.auto_route for k, s in st.items()} == {"R1": "HUMAN", "R2": "EXCLUDE", "R3": "HUMAN",
                                                        "R4": "EXCLUDE"}


def test_run_records_config_with_sha256(tmp_path, frozen):
    p = run(tmp_path, frozen["settings"])
    pc = p.state["run"]["pipeline_config"]
    assert pc["l2_config"]["sha256"] == hashlib.sha256(frozen["l2"].read_bytes()).hexdigest()
    assert pc["l2_config"]["threshold_logit"] == -4.65 and pc["l2_config"]["band_floor_logit"] == -5.7218
    assert len(pc["l1_weights"]["sha256"]) == 64 and pc["l1_weights"]["n_files"] == 2
    assert pc["l1_threshold"] == T1
    assert pc["combine"]["thresholds"]["L1_rct"] == T1
    assert len(pc["config_sha256"]) == 64
    status = {s["layer"]: s for s in pc["layers"]}
    assert status["L1_rct"]["status"] == "loaded" and status["L2_pico"]["status"] == "loaded"
    assert status["L3_llm"]["status"] == "skipped" and "no ollama" in status["L3_llm"]["reason"]
    # flat thresholds for the AI-use declaration carry the hashes
    th = p.state["run"]["thresholds"]
    assert th["L1_rct threshold"] == T1 and th["config_sha256"] == pc["config_sha256"]
    assert th["l2_config sha256"] == pc["l2_config"]["sha256"]
    # and the page summary exposes it
    assert p.summary()["run"]["pipeline_config"]["config_sha256"] == pc["config_sha256"]


def test_config_shown_before_run(tmp_path, frozen):
    p = Project(tmp_path / "proj", pipeline_settings=frozen["settings"])
    pc = p.summary()["pipeline_config"]
    assert pc["l1_threshold"] == T1
    assert pc["l2_config"]["sha256"] == hashlib.sha256(frozen["l2"].read_bytes()).hexdigest()


@pytest.mark.parametrize("which", ["L1_rct", "L2_pico"])
def test_configured_gate_that_fails_to_load_routes_everything_human(tmp_path, frozen, monkeypatch, which):
    def boom(*a, **k):
        raise OSError("weights file truncated")
    if which == "L1_rct":
        monkeypatch.setattr(pipeline, "load_l1", boom)
    else:
        real = pipeline.load_l2_config
        monkeypatch.setattr(pipeline, "load_l2_config", lambda path: (boom, *real(path)[1:]))
    p = run(tmp_path, frozen["settings"])
    assert p.state["run"]["status"] == "done"
    st = p.status()
    assert all(s.auto_route == "HUMAN" for s in st.values()), {k: s.auto_route for k, s in st.items()}
    assert sorted(q["record_id"] for q in p.queue()) == ["R1", "R2", "R3", "R4"]
    q = next(x for x in p.queue() if x["record_id"] == "R2")
    failed = [l for l in q["layers"] if l["layer"] == which][0]
    assert failed["route"] == "HUMAN" and "failed to load" in failed["reason"] and "truncated" in failed["reason"]
    assert "layer_error" in failed["flags"]
    status = {s["layer"]: s for s in p.state["run"]["pipeline_config"]["layers"]}
    assert status[which]["status"] == "failed" and "truncated" in status[which]["reason"]
    assert any(which in w and "failed to load" in w for w in p.state["run"]["warnings"])


def test_unconfigured_real_run_still_records_thresholds(tmp_path, frozen, monkeypatch):
    p = run(tmp_path, rc.PipelineSettings())
    assert p.state["run"]["status"] == "done", p.state["run"]
    pc = p.state["run"]["pipeline_config"]
    assert pc["l1_weights"] is None and pc["l2_config"] is None
    status = {s["layer"]: s for s in pc["layers"]}
    assert status["L2_pico"]["status"] == "not configured"
    assert p.state["run"]["thresholds"]  # never "NOT RECORDED" for a real run


def test_bad_settings_refused_at_startup(tmp_path, frozen):
    with pytest.raises(ValueError, match="l1-threshold"):
        rc.PipelineSettings(l1_weights=frozen["settings"].l1_weights).validate()
    with pytest.raises(ValueError, match="l1-weights"):
        rc.PipelineSettings(l1_threshold=T1).validate()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"members": [], "threshold_logit": -6, "band_floor_logit": -5}), encoding="utf-8")
    with pytest.raises(ValueError, match="band_floor_logit"):
        Project(tmp_path / "p", pipeline_settings=rc.PipelineSettings(l2_config=str(bad)))
    with pytest.raises(ValueError, match="does not exist"):
        rc.PipelineSettings(l1_weights=str(tmp_path / "nope"), l1_threshold=T1).validate()
    with pytest.raises(ValueError, match="fake"):
        Project(tmp_path / "q", fake_pipeline=True, pipeline_settings=frozen["settings"])


def test_cli_refuses_weights_without_threshold(tmp_path):
    from srs.ui.__main__ import build_parser, settings_from_args
    ap = build_parser()
    with pytest.raises(SystemExit):
        settings_from_args(ap, ap.parse_args(["--project", str(tmp_path), "--l1-weights", "W"]))
    a = ap.parse_args(["--project", str(tmp_path), "--l1-weights", "W", "--l1-threshold", "0.475",
                       "--l2-config", "C.json", "--search-rct-filtered"])
    s = settings_from_args(ap, a)
    assert (s.l1_weights, s.l1_threshold, s.l2_config, s.search_rct_filtered) == ("W", 0.475, "C.json", True)


def test_declaration_lists_config_hash(tmp_path, frozen):
    p = run(tmp_path, frozen["settings"])
    p.finish_prior("Alice", skipped=True)
    for rid in ("R1", "R3"):
        p.adjudicate(rid, "include", "Alice")
    p.signoff("Alice")
    p.export()
    md = (p.dir / "exports" / "ai_use_declaration.md").read_text(encoding="utf-8")
    assert p.state["run"]["pipeline_config"]["config_sha256"] in md
    assert "0.475" in md


def test_page_renders_pipeline_config_with_textcontent():
    html = Path(__file__).resolve().parents[1].joinpath("srs", "ui", "page.html").read_text(encoding="utf-8")
    assert "pipeline_config" in html and "config_sha256" in html
    assert "innerHTML" not in html

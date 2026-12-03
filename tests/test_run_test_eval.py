"""scripts/run_test_eval.py: every refusal path, resume, and the report numbers on a tiny fixture.

No model is loaded: the pipeline is a fake Gate 2 layer run through the real srs.pipeline.screen
(combiner + L4), and git checks run against a throwaway repo under tmp_path.
"""
import hashlib
import json
import shutil
import subprocess

import pytest

from scripts import run_test_eval as rte
from srs import pipeline
from srs.bench import splits
from srs.layers.base import make
from srs.records import Criteria, Record, write_jsonl

TEST = ["p70:T1", "p70:T2", "p70:T3"]
# (review, n includes, n negatives, record ids the fake Gate 2 excludes)
DESIGN = {"p70:T1": (5, 4, {"i5", "n1", "n2", "n3", "u1", "na"}),
          "p70:T2": (20, 2, {"n1", "n2"}),
          "p70:T3": (6, 3, {"n1"})}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo, *args):
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=repo,
                          capture_output=True, text=True, check=True).stdout.strip()


class FakeL2:
    name, model = "L2_pico", "fake-l2"

    def __init__(self, exclude):
        self.exclude = exclude
        self.seen_labels = []

    def decide(self, records, criteria):
        # Same contract as the real Gate 2: a record without an abstract is never excluded.
        self.seen_labels += [r.label for r in records]
        return [make(r, self.name, "EXCLUDE", score=1e-4)
                if r.record_id in self.exclude.get(r.review_id, ()) and r.abstract
                else make(r, self.name, "HUMAN", score=0.9) for r in records]


def fake_factory(exclude=None, calls=None, check=None):
    exclude = {rid: d[2] for rid, d in DESIGN.items()} if exclude is None else exclude
    layer = FakeL2(exclude)

    def factory(config, required):
        if check:
            check()

        def run(records, criteria):
            if calls is not None:
                calls.append(criteria.review_id)
            return pipeline.screen(records, criteria, layers=[layer], config=config)
        run.layer_names = ["L2_pico"]
        return run
    factory.layer = layer
    return factory


@pytest.fixture(scope="module")
def template_repo(tmp_path_factory):
    """One git repo per module (git is slow on this machine): 'main' has one commit; branch
    'other' is an unrelated orphan commit, i.e. a real commit that is NOT an ancestor of HEAD."""
    repo = tmp_path_factory.mktemp("tpl") / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "checkout", "-q", "-b", "main")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "init")
    git(repo, "checkout", "-q", "--orphan", "other")
    git(repo, "commit", "-q", "-m", "unrelated")
    other = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-f", "main")
    return repo, git(repo, "rev-parse", "HEAD"), other


@pytest.fixture
def env(tmp_path, monkeypatch, template_repo):
    repo = tmp_path / "repo"
    shutil.copytree(template_repo[0], repo)
    head, other = template_repo[1], template_repo[2]

    proto = tmp_path / "protocol"
    proto.mkdir()
    (proto / "PROTOCOL_SHA.txt").write_text("abc\n", encoding="utf-8")
    (proto / "THRESHOLDS_SHA.txt").write_text("def\n", encoding="utf-8")
    monkeypatch.setattr(splits, "PROTOCOL", proto)

    data = tmp_path / "data"
    pools = data / "pools"
    pools.mkdir(parents=True)
    manifest, crit, landmarks = {}, [], {}
    for rid, (npos, nneg, _) in DESIGN.items():
        recs = [Record(rid, f"i{k}", title=f"{rid}incl{k}", abstract="a", pmid=f"P-{rid}-i{k}", label=1)
                for k in range(1, npos + 1)]
        recs += [Record(rid, f"n{k}", title=f"{rid}neg{k}", abstract="a", label=0) for k in range(1, nneg + 1)]
        if rid == "p70:T1":
            recs += [Record(rid, "u1", title="unlabelled", abstract="a", label=None),
                     Record(rid, "na", title="noabstract", abstract=None, label=0)]
        f = pools / f"{rid.replace(':', '%3A')}.jsonl"
        write_jsonl(f, recs)
        manifest[rid] = {"rct_filter": True, "sha256": sha(f)}
        crit.append(Criteria(rid, question="q"))
        landmarks[rid] = f"P-{rid}-i5" if rid == "p70:T1" else f"P-{rid}-i1"
    (pools / "manifest.json").write_text(json.dumps({"version": 1, "reviews": manifest}), encoding="utf-8")
    write_jsonl(data / "criteria.jsonl", crit)
    (data / "landmarks.json").write_text(json.dumps(landmarks), encoding="utf-8")
    (data / "splits.json").write_text(json.dumps({
        "test": TEST, "calibration": ["p70:C1"], "train": ["p70:R1"],
        "forced": {"p70:T1": "test", "p70:C1": "calibration"}}), encoding="utf-8")
    src = data / "g2_report.json"
    src.write_text('{"t2": -4.65}', encoding="utf-8")
    cfg = {"members": ["m1", "m2"], "aggregation": "mean_logit", "threshold_logit": -4.65,
           "band_floor_logit": -5.7218, "source": {"file": str(src), "sha256": sha(src), "git": head[:7]}}
    (data / "l2.json").write_text(json.dumps(cfg), encoding="utf-8")

    argv = ["--pools", str(pools), "--split", str(data / "splits.json"), "--criteria", str(data / "criteria.jsonl"),
            "--l2-config", str(data / "l2.json"), "--landmarks", str(data / "landmarks.json"),
            "--out", str(tmp_path / "out"), "--rct-filtered", "--repo", str(repo)]
    return {"other": other, "repo": repo, "data": data, "pools": pools, "argv": argv, "out": tmp_path / "out",
            "cfg": cfg, "head": head, "proto": proto}


def write_cfg(env, cfg):
    (env["data"] / "l2.json").write_text(json.dumps(cfg), encoding="utf-8")


def refused(env, capsys, argv=None):
    calls = []
    code = rte.main(argv or env["argv"], pipeline_factory=fake_factory(calls=calls))
    err = capsys.readouterr().err
    assert code == 2, err
    assert calls == []                                  # nothing was scored
    assert not (env["out"] / "decisions").exists()
    return err


# ---------------- happy path: report numbers ----------------
def test_report_numbers(env, capsys):
    fac = fake_factory()
    assert rte.main(env["argv"], pipeline_factory=fac) == 0
    assert set(fac.layer.seen_labels) == {None}        # labels stripped before screening
    rep = json.loads((env["out"] / "report.json").read_text(encoding="utf-8"))
    s = rep["summary"]
    assert (s["recall_pooled"]["x"], s["recall_pooled"]["n"]) == (30, 31)
    assert 0 < s["recall_pooled"]["clopper_pearson_lower95_one_sided"] < 30 / 31
    assert s["worst_review_recall"] == {"review_id": "p70:T1", "x": 4, "n": 5}
    assert s["reviews_with_a_miss"] == {"x": 1, "n": 3}
    assert s["small_stratum"]["recall"] == {"x": 10, "n": 11}
    assert s["small_stratum"]["reviews_with_a_miss"] == {"x": 1, "n": 2}
    assert (s["landmark_misses"]["x"], s["landmark_misses"]["n"]) == (1, 3)
    assert s["landmark_misses"]["misses"][0]["record_id"] == "i5"
    # T1: n1-n3 excluded, n4 and the no-abstract negative kept (override) -> 3/5; T2 2/2; T3 1/3
    assert (s["specificity_pooled"]["x"], s["specificity_pooled"]["n"]) == (6, 10)
    assert s["worst_review_specificity"] == {"review_id": "p70:T3", "x": 1, "n": 3}
    assert (s["human_review_fraction"]["x"], s["human_review_fraction"]["n"]) == (34, 41)
    assert (s["records_excluded_all"]["x"], s["records_excluded_all"]["n"]) == (8, 42)
    assert (s["null_label_records"]["x"], s["no_abstract_records"]["x"]) == (1, 1)
    assert s["no_abstract_records"]["excluded"] == 0
    assert s["defect_report"] is None
    md = (env["out"] / "report.md").read_text(encoding="utf-8")
    assert "p70:T1: 4/5 (80.00%)" in md and "p70:T3: 1/3 (33.33%)" in md and "30/31" in md
    man = json.loads((env["out"] / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "complete" and man["inputs"]["git_head"] == env["head"]
    assert man["inputs"]["l2_config"]["source_sha256"] == env["cfg"]["source"]["sha256"]
    assert set(man["inputs"]["pools"]["reviews"]) == set(TEST)
    assert all(len(v["sha256"]) == 64 for v in man["inputs"]["pools"]["reviews"].values())


def test_perfect_recall_is_a_defect_report(env):
    assert rte.main(env["argv"], pipeline_factory=fake_factory(exclude={"p70:T2": {"n1"}})) == 0
    s = json.loads((env["out"] / "report.json").read_text(encoding="utf-8"))["summary"]
    assert (s["recall_pooled"]["x"], s["recall_pooled"]["n"]) == (31, 31)
    assert s["defect_report"].startswith("100% recall is a defect report")
    assert "records excluded at all 1/42" in s["defect_report"]
    assert "100% recall is a defect report" in (env["out"] / "report.md").read_text(encoding="utf-8")


def test_manifest_written_before_scoring(env):
    def check():
        man = json.loads((env["out"] / "manifest.json").read_text(encoding="utf-8"))
        assert man["inputs"]["git_head"] == env["head"] and man["status"] == "started"
        assert not (env["out"] / "decisions").exists()
    assert rte.main(env["argv"], pipeline_factory=fake_factory(check=check)) == 0


def test_resume_screens_only_missing_reviews(env):
    assert rte.main(env["argv"], pipeline_factory=fake_factory()) == 0
    first = (env["out"] / "report.json").read_text(encoding="utf-8")
    (env["out"] / "decisions" / "p70%3AT2.jsonl").unlink()
    calls = []
    assert rte.main(env["argv"], pipeline_factory=fake_factory(calls=calls)) == 0
    assert calls == ["p70:T2"]
    assert json.loads(first)["summary"] == json.loads((env["out"] / "report.json").read_text(encoding="utf-8"))["summary"]


def test_resume_refuses_truncated_decisions(env, capsys):
    assert rte.main(env["argv"], pipeline_factory=fake_factory()) == 0
    p = env["out"] / "decisions" / "p70%3AT2.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    p.write_text("".join(lines[:-1]), encoding="utf-8")
    assert rte.main(env["argv"], pipeline_factory=fake_factory()) == 2
    assert "COMBINE decisions cover" in capsys.readouterr().err


def test_resume_refuses_changed_inputs(env, capsys):
    assert rte.main(env["argv"], pipeline_factory=fake_factory()) == 0
    (env["data"] / "landmarks.json").write_text("{}", encoding="utf-8")
    assert rte.main(env["argv"], pipeline_factory=fake_factory()) == 2
    assert "different inputs" in capsys.readouterr().err


# ---------------- refusals ----------------
def test_refuses_source_sha_mismatch(env, capsys):
    (env["data"] / "g2_report.json").write_text('{"t2": -4.60}', encoding="utf-8")
    assert "sha256 mismatch" in refused(env, capsys)


def test_refuses_missing_source_file(env, capsys):
    (env["data"] / "g2_report.json").unlink()
    assert "not on disk" in refused(env, capsys)


def test_refuses_config_without_source(env, capsys):
    cfg = dict(env["cfg"])
    cfg.pop("source")
    write_cfg(env, cfg)
    assert "no 'source' block" in refused(env, capsys)


def test_refuses_unknown_config_git(env, capsys):
    cfg = json.loads(json.dumps(env["cfg"]))
    cfg["source"]["git"] = "deadbeefdeadbeef"
    write_cfg(env, cfg)
    assert "not a commit" in refused(env, capsys)


def test_refuses_config_git_not_ancestor(env, capsys):
    cfg = json.loads(json.dumps(env["cfg"]))
    cfg["source"]["git"] = env["other"]
    write_cfg(env, cfg)
    assert "not an ancestor of HEAD" in refused(env, capsys)


def test_refuses_dirty_tree(env, capsys):
    (env["repo"] / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert "not clean" in refused(env, capsys)


def test_refuses_untracked_file(env, capsys):
    (env["repo"] / "new.py").write_text("", encoding="utf-8")
    assert "not clean" in refused(env, capsys)


def test_refuses_missing_pool(env, capsys):
    (env["pools"] / "p70%3AT3.jsonl").unlink()
    assert "missing 1" in refused(env, capsys)


def test_refuses_extra_pool(env, capsys):
    write_jsonl(env["pools"] / "p70%3AC1.jsonl", [Record("p70:C1", "1", label=0)])
    assert "extra 1" in refused(env, capsys)


def test_refuses_foreign_record_in_pool(env, capsys):
    f = env["pools"] / "p70%3AT3.jsonl"
    f.write_text(f.read_text(encoding="utf-8").replace('"p70:T3"', '"p70:T2"', 1), encoding="utf-8")
    assert "holds a record of review" in refused(env, capsys)


def test_refuses_pool_sha_mismatch(env, capsys):
    f = env["pools"] / "p70%3AT2.jsonl"
    f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert "!= manifest" in refused(env, capsys)


@pytest.mark.parametrize("key,value", [("calibration", ["p70:C1", "p70:T2"]), ("train", ["p70:T1"])])
def test_refuses_test_review_in_other_split(env, capsys, key, value):
    p = env["data"] / "splits.json"
    sp = json.loads(p.read_text(encoding="utf-8"))
    sp[key] = value
    p.write_text(json.dumps(sp), encoding="utf-8")
    assert f"also in split '{key}'" in refused(env, capsys)


def test_refuses_test_review_forced_elsewhere(env, capsys):
    p = env["data"] / "splits.json"
    sp = json.loads(p.read_text(encoding="utf-8"))
    sp["forced"]["p70:T3"] = "calibration"
    p.write_text(json.dumps(sp), encoding="utf-8")
    assert "forced to another split" in refused(env, capsys)


@pytest.mark.parametrize("name", ["PROTOCOL_SHA.txt", "THRESHOLDS_SHA.txt"])
def test_refuses_unfrozen_protocol(env, capsys, name):
    (env["proto"] / name).unlink()
    assert name in refused(env, capsys)


def test_refuses_missing_criteria(env, capsys):
    write_jsonl(env["data"] / "criteria.jsonl", [Criteria("p70:T1", question="q")])
    assert "no criteria for 2" in refused(env, capsys)


def test_unfiltered_requires_l1(env, capsys):
    argv = [a if a != "--rct-filtered" else "--unfiltered" for a in env["argv"]]
    assert "--l1-weights and --l1-threshold" in refused(env, capsys, argv)


def test_unfiltered_refuses_rct_filtered_pools(env, capsys):
    argv = [a if a != "--rct-filtered" else "--unfiltered" for a in env["argv"]]
    argv += ["--l1-weights", "w", "--l1-threshold", "0.475"]
    assert "contradicts --unfiltered" in refused(env, capsys, argv)


def test_unfiltered_refuses_without_pool_manifest(env, capsys):
    (env["pools"] / "manifest.json").unlink()
    argv = [a if a != "--rct-filtered" else "--unfiltered" for a in env["argv"]]
    argv += ["--l1-weights", "w", "--l1-threshold", "0.475"]
    assert "manifest.json" in refused(env, capsys, argv)


def test_rct_filtered_refuses_unfiltered_pools(env, capsys):
    p = env["pools"] / "manifest.json"
    man = json.loads(p.read_text(encoding="utf-8"))
    man["reviews"]["p70:T2"]["rct_filter"] = False
    p.write_text(json.dumps(man), encoding="utf-8")
    assert "contradicts --rct-filtered" in refused(env, capsys)


def test_default_factory_refuses_skipped_layer(env, capsys, monkeypatch):
    class L1:
        name = "L1_rct"
    monkeypatch.setattr(pipeline, "_default_layers", lambda config: [L1()])
    assert rte.main(env["argv"]) == 2
    assert "required layers failed to load: ['L2_pico']" in capsys.readouterr().err
    assert not (env["out"] / "decisions").exists()


def test_required_layers_follow_d3():
    assert rte.required_layers(True) == {"L2_pico"}
    assert rte.required_layers(False) == {"L1_rct", "L2_pico"}


def test_build_config_uses_frozen_thresholds(env):
    a = rte.parse(env["argv"][:-3] + ["--unfiltered", "--l1-weights", "w", "--l1-threshold", "0.475"])
    cfg = rte.build_config(a)
    assert cfg.thresholds["L1_rct"] == 0.475 and cfg.uncertainty_bands["L1_rct"] == 0.0
    assert abs(cfg.thresholds["L2_pico"] - 1 / (1 + 2.718281828459045 ** 4.65)) < 1e-9
    assert not cfg.search_rct_filtered
    filt = rte.build_config(rte.parse(env["argv"] + ["--l1-weights", "w", "--l1-threshold", "0.475"]))
    assert filt.search_rct_filtered and filt.l1_weights == "" and filt.thresholds["L1_rct"] != 0.475

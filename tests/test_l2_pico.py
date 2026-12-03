import random

import numpy as np
import pytest

from srs.bench.leakage import SynergyIndex, filter_records, keys, norm_doi
from srs.layers.base import check_contract
from srs.layers.l2_pico import EmbedPairFeatures, L2Pico, PicoModel, TfidfPairFeatures
from srs.layers.l2_train import group_by_review, train_select
from srs.records import Criteria, Record

TOPICS = {
    "asthma": ("asthma inhaled corticosteroid children wheeze", "diabetes insulin glucose adults"),
    "stroke": ("stroke thrombolysis alteplase thrombectomy", "fracture hip surgery elderly"),
    "malaria": ("malaria artemisinin parasitaemia fever", "depression antidepressant sertraline mood"),
    "sepsis": ("sepsis antibiotics vasopressor septic shock", "acne isotretinoin skin lesions"),
    "hiv": ("hiv antiretroviral viral load cd4", "glaucoma intraocular pressure timolol"),
    "copd": ("copd bronchodilator tiotropium exacerbation", "migraine triptan headache aura"),
}
FILL = "randomised trial patients outcome follow up compared control group study".split()


def synth(review: str, n_pos=6, n_neg=24, seed=0):
    rng = random.Random(f"{review}{seed}")
    on, off = TOPICS[review]
    crit = Criteria(review_id=f"t:{review}{seed}", question=f"effect of {on} in a trial",
                    population=on.split()[0], other="randomised controlled trials only")
    recs = []
    for i in range(n_pos + n_neg):
        pos = i < n_pos
        words = (on if pos else off).split()
        ab = " ".join(rng.choice(words + FILL) for _ in range(40))
        recs.append(Record(crit.review_id, str(i), title=" ".join(rng.sample(words, 3)), abstract=ab,
                           label=1 if pos else 0))
    return crit, recs


def tiny_model(C=1.0):
    return PicoModel(TfidfPairFeatures(max_features=500, min_df=1), C=C)


@pytest.fixture(scope="module")
def trained():
    crit, train, val = {}, [], []
    for i, t in enumerate(TOPICS):
        for seed in range(3):
            c, rs = synth(t, seed=seed)
            crit[c.review_id] = c
            (val if (i + seed) % 4 == 0 else train).extend(rs)
    m, rep = train_select(tiny_model, [0.1, 1.0], crit, group_by_review(train), group_by_review(val),
                          log=lambda *_: None)
    return m, rep, crit


def test_tiny_training_end_to_end(trained, tmp_path):
    m, rep, _ = trained
    ev = rep["by_C"][rep["selected_C"]]
    assert ev["recall_pooled"]["x"] / ev["recall_pooled"]["n"] >= 0.99
    # trivially separable synthetic data: the head must have learned something
    assert ev["specificity_pooled"]["value"] > 0.8
    sha = m.save(tmp_path / "m.joblib")
    m2 = PicoModel.load(tmp_path / "m.joblib")
    c, rs = synth("asthma", seed=9)
    assert np.allclose(m.score(c, rs), m2.score(c, rs)) and len(sha) == 64


def test_generalises_to_unseen_review(trained):
    m, _, _ = trained
    c, rs = synth("hiv", seed=42)
    s = m.score(c, rs)
    pos = s[[r.label == 1 for r in rs]]
    neg = s[[r.label == 0 for r in rs]]
    assert pos.min() > np.median(neg)


def test_contract_and_routing(trained):
    m, _, _ = trained
    c, rs = synth("malaria", seed=7)
    layer = L2Pico(m, threshold=0.5)
    ds = layer.decide(rs, c)
    check_contract(rs, ds, "L2_pico")
    assert {d.route for d in ds} <= {"EXCLUDE", "HUMAN"}
    assert all(d.layer == "L2_pico" and 0 <= d.score <= 1 for d in ds)
    assert any(d.route == "EXCLUDE" for d in ds)


def test_missing_abstract_goes_human(trained):
    m, _, _ = trained
    c, rs = synth("stroke", seed=5)
    rs[-1].abstract = None                 # a clear negative, but no abstract
    ds = L2Pico(m, threshold=0.999999).decide(rs, c)
    check_contract(rs, ds, "L2_pico")
    d = ds[-1]
    assert d.route == "HUMAN" and "missing_abstract" in d.flags


def test_uncalibrated_threshold_routes_all_human(trained):
    m, _, _ = trained
    c, rs = synth("copd", seed=1)
    ds = L2Pico(m, threshold=None).decide(rs, c)
    assert all(d.route == "HUMAN" and "uncalibrated" in d.flags for d in ds)


class Boom:
    version = "boom"

    def score(self, c, recs):
        raise RuntimeError("model exploded")


class BadShape:
    version = "bad"

    def score(self, c, recs):
        return np.zeros(len(recs) + 1)


class NaNScore:
    version = "nan"

    def score(self, c, recs):
        return np.full(len(recs), np.nan)


@pytest.mark.parametrize("model", [Boom(), BadShape(), NaNScore()])
def test_fail_closed(model):
    c, rs = synth("sepsis")
    ds = L2Pico(model, threshold=0.5).decide(rs, c)
    check_contract(rs, ds, "L2_pico")
    assert all(d.route == "HUMAN" and "layer_error" in d.flags for d in ds)


def test_wrong_review_fails_closed(trained):
    m, _, _ = trained
    c, rs = synth("hiv")
    other, _ = synth("copd")
    ds = L2Pico(m, threshold=0.5).decide(rs, other)
    assert all(d.route == "HUMAN" and "layer_error" in d.flags for d in ds)


def test_bad_threshold_rejected(trained):
    with pytest.raises(ValueError):
        L2Pico(trained[0], threshold=1.5)


def test_small_batch_flagged(trained):
    m, _, _ = trained
    c, rs = synth("asthma", seed=3)
    ds = L2Pico(m, threshold=0.5).decide(rs[:2], c)
    assert all("small_batch" in d.flags for d in ds)


def test_synergy_records_refused_in_training():
    with pytest.raises(ValueError, match="SYNERGY"):
        group_by_review([Record("synergy:X", "1", title="t", abstract="a", label=1)])


def test_embed_features_shape_and_pickle_drops_encoder():
    def enc(xs):
        v = np.array([[len(x) % 7 + 1.0, x.count("a") + 1.0, 1.0] for x in xs], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    f = EmbedPairFeatures(model_name="dummy", encoder=enc)
    c, rs = synth("asthma")
    X = f.transform(c, rs)
    assert X.shape == (len(rs), 4 * 3 + 3 * 3 + 1)
    import pickle
    assert pickle.loads(pickle.dumps(f))._encoder is None


# ---- leakage filter ----

def test_leakage_keys_and_filter():
    syn = [Record("synergy:A", "1", title="A long enough title about statins in the elderly population",
                  doi="https://doi.org/10.1/ABC", label=1),
           Record("synergy:B", "2", title="short", pmid="123", label=0),
           Record("synergy:C", "3", title="Calibration review record with a distinctive long title here",
                  openalex_id="https://openalex.org/W99", label=0)]
    idx = SynergyIndex(syn, calibration=["C"], test=["A", "B"])
    assert norm_doi("doi:10.1/abc") == "10.1/abc"
    assert "title:short" not in [k for r in syn for k in keys(r)]
    tr = [
        Record("chan:R1", "a", title="x", doi="10.1/abc", label=1),            # DOI hit on an included test record
        Record("chan:R1", "b", title="unrelated record title that is long enough to key", label=0),
        Record("chan:R2", "c", title="y", pmid="123", label=0),                 # PMID hit, test review
        Record("chan:R2", "d", title="z", openalex_id="W99", label=0),          # OpenAlex hit, calibration only
        Record("chan:R3", "e", title="A LONG enough title about statins, in the elderly population!", label=0),
        Record("chan:R4", "f", title="clean", label=1),
    ]
    kept, rep = filter_records(tr, idx)
    assert [r.record_id for r in kept] == ["f"]
    assert rep["dropped_reviews"] == 1 and rep["dropped_review_level_records"] == 2
    assert rep["dropped_record_level"] == 3
    assert rep["record_level_by_key"] == {"pmid": 1, "oa": 1, "title": 1}
    assert rep["dropped_record_level_matching_calibration_only"] == 1
    kept2, _ = filter_records(tr, idx, test_only=True)
    assert "d" in [r.record_id for r in kept2]

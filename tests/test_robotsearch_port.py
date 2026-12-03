"""Tests for the numpy port of RobotSearch.

The synthetic-CNN test needs h5py (skipped where it is not installed). The real-weights
test runs only when SRS_ROBOTSEARCH_DIR points at upstream robotsearch/data/rct.
"""
import json
import math
import os

import pytest

np = pytest.importorskip("numpy")


def _write_fake_cnn(path, emb, convs, w, b):
    h5py = pytest.importorskip("h5py")
    L = 6
    layers = [{"name": "input", "class_name": "InputLayer", "config": {}, "inbound_nodes": []},
              {"name": "emb", "class_name": "Embedding", "config": {}, "inbound_nodes": [[["input", 0, 0, {}]]]}]
    flats = []
    for i, (K, _) in enumerate(convs):
        layers += [
            {"name": f"c{i}", "class_name": "Conv1D", "config": {"activation": "relu", "padding": "valid"},
             "inbound_nodes": [[["emb", 0, 0, {}]]]},
            {"name": f"p{i}", "class_name": "MaxPooling1D", "config": {"pool_size": [L - K.shape[0] + 1]},
             "inbound_nodes": [[[f"c{i}", 0, 0, {}]]]},
            {"name": f"f{i}", "class_name": "Flatten", "config": {}, "inbound_nodes": [[[f"p{i}", 0, 0, {}]]]}]
        flats.append(f"f{i}")
    # Concatenate lists the flatten layers in a deliberately non-sorted order
    order = [flats[2], flats[0], flats[1]]
    layers += [{"name": "cat", "class_name": "Concatenate", "config": {},
                "inbound_nodes": [[[n, 0, 0, {}] for n in order]]},
               {"name": "d", "class_name": "Dense", "config": {"activation": "linear"},
                "inbound_nodes": [[["cat", 0, 0, {}]]]},
               {"name": "output", "class_name": "Activation", "config": {"activation": "sigmoid"},
                "inbound_nodes": [[["d", 0, 0, {}]]]}]
    with h5py.File(path, "w") as f:
        f.attrs["model_config"] = json.dumps({"class_name": "Model", "config": {"layers": layers}})
        mw = f.create_group("model_weights")
        mw.create_group("emb").create_group("emb_1")["embeddings:0"] = emb
        for i, (K, bias) in enumerate(convs):
            g = mw.create_group(f"c{i}").create_group(f"c{i}_7")
            g["kernel:0"], g["bias:0"] = K, bias
        g = mw.create_group("d").create_group("d")
        g["kernel:0"], g["bias:0"] = w, b
    return order


def test_numpy_cnn_matches_naive_reference(tmp_path):
    from srs.layers.robotsearch_port import _NumpyCNN
    rng = np.random.default_rng(0)
    V, E, F = 9, 4, 3
    emb = rng.normal(size=(V, E)).astype(np.float32)
    convs = [(rng.normal(size=(k, E, F)).astype(np.float32), rng.normal(size=F).astype(np.float32))
             for k in (1, 2, 3)]
    w = rng.normal(size=(3 * F, 1)).astype(np.float32)
    b = np.array([0.1], dtype=np.float32)
    order = _write_fake_cnn(tmp_path / "cnn0.h5", emb, convs, w, b)
    X = rng.integers(0, V, size=(2, 6))
    got = _NumpyCNN(str(tmp_path / "cnn0.h5")).predict(X)

    idx = {"f0": 0, "f1": 1, "f2": 2}
    for n in range(2):
        feats = []
        for flat in order:
            K, bias = convs[idx[flat]]
            k = K.shape[0]
            best = [-math.inf] * F
            for t in range(6 - k + 1):
                for o in range(F):
                    s = float(bias[o]) + sum(float(emb[X[n, t + j], e]) * float(K[j, e, o])
                                             for j in range(k) for e in range(E))
                    best[o] = max(best[o], max(s, 0.0))
            feats += best
        logit = sum(fv * float(w[i, 0]) for i, fv in enumerate(feats)) + float(b[0])
        assert got[n] == pytest.approx(1 / (1 + math.exp(-logit)), rel=1e-5)


@pytest.mark.skipif(not os.environ.get("SRS_ROBOTSEARCH_DIR"), reason="SRS_ROBOTSEARCH_DIR not set")
def test_real_weights_rank_rct_above_cohort():
    from srs.layers.robotsearch_port import RobotSearchRCT
    from srs.records import Record
    m = RobotSearchRCT(os.environ["SRS_ROBOTSEARCH_DIR"], filter_class="svm_cnn")
    rct = Record("t", "1", title="Drug A versus placebo: a randomised controlled trial",
                 abstract="We randomly assigned 400 patients to drug A or placebo in a double-blind trial.")
    coh = Record("t", "2", title="Statin use and mortality: a cohort study",
                 abstract="We followed 12,000 registry patients; statin use was associated with lower mortality.")
    p_rct, p_coh = m.predict_proba([rct, coh])
    assert 0.0 <= p_coh < 0.5 < p_rct <= 1.0

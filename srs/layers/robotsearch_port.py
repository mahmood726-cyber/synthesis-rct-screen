# SPDX-License-Identifier: GPL-3.0-only
# Re-implements RobotSearch (github.com/ijmarshall/robotsearch, GPL-3.0); this file is
# GPL-3.0, unlike the rest of the repository (MIT). See LICENSE.
"""RobotSearch RCT classifier (Marshall et al. 2018), re-implemented without Keras/TensorFlow.

The upstream package (github.com/ijmarshall/robotsearch, commit baea95d8, 2020-05-14)
pins tensorflow==1.5.0 / Keras 2.0.6 / scikit-learn 0.19.1 / Python 3.6, none of
which install on Python 3.12/3.13 (pip: "No matching distribution found for
tensorflow==1.5.0"). Its *weights* are framework-neutral, so this module loads
them directly and reproduces the inference path:

  SVM : HashingVectorizer(stop_words='english') on title and title+abstract,
        2**20 features each, hstacked; linear decision function from
        rct_svm_weights.npz (a pickled scipy CSR matrix -> allow_pickle).
  CNN : 10 Kim-style CNNs (embedding 200d -> Conv1D k=1,3,5 x150 relu -> global
        max pool -> dense(1) -> sigmoid), weights read from cnn*.h5 with h5py and
        run as a numpy forward pass (dropout is inactive at inference).
  Combination and standardisation constants: rct_model_calibration.json.

Equivalence with the original is checked against upstream's own
data/rct/pubmed_expected.json (scores produced by the original stack); see
scripts/validate_robotsearch_port.py. Weights are NOT in this repo; point
`data_dir` at the upstream `robotsearch/data/rct` folder (or a copy under
$SRS_DATA/models/robotsearch/rct).

predict_proba returns sigmoid(z - t), where z is RobotSearch's standardised score
for `filter_class` and t is RobotSearch's own "sensitive" threshold for that
class. It is monotone in z with 0.5 at the upstream sensitive cut-off; it is NOT
a calibrated probability. Calibrate the L1 threshold on calibration data only.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
from typing import Optional, Sequence

UPSTREAM = "robotsearch@baea95d8"


def _sigmoid(x):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-x))


def _wgroup(mw, name):
    """Keras stores layer weights at model_weights/<layer>/<layer[_n]>/; take the one subgroup."""
    g = mw[name]
    keys = list(g.keys())
    if len(keys) != 1:
        raise RuntimeError(f"layer {name}: expected one weight subgroup, found {keys}")
    return g[keys[0]]


class _NumpyCNN:
    """Forward pass of one RobotSearch CNN from its Keras 2.1.5 .h5 file."""

    def __init__(self, path: str):
        import h5py
        import numpy as np
        with h5py.File(path, "r") as f:
            cfg = f.attrs["model_config"]
            cfg = json.loads(cfg.decode() if isinstance(cfg, bytes) else cfg)
            layers = cfg["config"]["layers"]
            kinds = [lyr["class_name"] for lyr in layers]
            if kinds.count("Conv1D") != 3 or kinds.count("Embedding") != 1 or kinds[-1] != "Activation":
                raise RuntimeError(f"{os.path.basename(path)}: unexpected architecture {kinds}")
            if layers[-1]["config"]["activation"] != "sigmoid":
                raise RuntimeError(f"{os.path.basename(path)}: output is not sigmoid")
            # concatenation order = order of the Concatenate layer's inbound flatten layers
            mw = f["model_weights"]
            convs = [lyr for lyr in layers if lyr["class_name"] == "Conv1D"]
            pools = {lyr["inbound_nodes"][0][0][0]: lyr["name"] for lyr in layers
                     if lyr["class_name"] == "MaxPooling1D"}
            flats = {lyr["inbound_nodes"][0][0][0]: lyr["name"] for lyr in layers
                     if lyr["class_name"] == "Flatten"}
            concat = [lyr for lyr in layers if lyr["class_name"] == "Concatenate"][0]
            concat_order = [n[0] for n in concat["inbound_nodes"][0]]
            conv_by_flat = {flats[pools[c["name"]]]: c for c in convs}
            self.convs = []
            for flat_name in concat_order:
                c = conv_by_flat[flat_name]
                if c["config"]["activation"] != "relu" or c["config"]["padding"] != "valid":
                    raise RuntimeError(f"{os.path.basename(path)}: unexpected conv config")
                g = _wgroup(mw, c["name"])
                self.convs.append((np.asarray(g["kernel:0"], dtype=np.float32),
                                   np.asarray(g["bias:0"], dtype=np.float32)))
            emb_cfg = [lyr for lyr in layers if lyr["class_name"] == "Embedding"][0]
            in_len = emb_cfg["config"].get("input_length")
            if in_len:   # the port assumes each MaxPooling1D is a GLOBAL max over time
                pool_cfg = {lyr["name"]: lyr["config"] for lyr in layers if lyr["class_name"] == "MaxPooling1D"}
                for c in convs:
                    k = c["config"]["kernel_size"][0]
                    if pool_cfg[pools[c["name"]]]["pool_size"][0] != in_len - k + 1:
                        raise RuntimeError(f"{os.path.basename(path)}: pooling is not global")
            emb = emb_cfg["name"]
            self.emb = np.asarray(_wgroup(mw, emb)["embeddings:0"], dtype=np.float32)
            dense = [lyr for lyr in layers if lyr["class_name"] == "Dense"]
            if len(dense) != 1 or dense[0]["config"]["activation"] != "linear":
                raise RuntimeError(f"{os.path.basename(path)}: unexpected dense layers")
            d = dense[0]["name"]
            gd = _wgroup(mw, d)
            self.w = np.asarray(gd["kernel:0"], dtype=np.float32)
            self.b = np.asarray(gd["bias:0"], dtype=np.float32)

    def predict(self, X):
        import numpy as np
        E = self.emb[X]                                     # (N, L, 200)
        L = E.shape[1]
        feats = []
        for K, bias in self.convs:                          # K: (k, 200, F)
            k = K.shape[0]
            out = np.zeros((E.shape[0], L - k + 1, K.shape[2]), dtype=np.float32)
            for j in range(k):
                out += E[:, j:L - k + 1 + j, :] @ K[j]
            out += bias
            np.maximum(out, 0, out=out)
            feats.append(out.max(axis=1))
        h = np.concatenate(feats, axis=1)
        return _sigmoid((h @ self.w + self.b)[:, 0].astype(np.float64))


class RobotSearchRCT:
    """`RCTModel` adapter around the ported RobotSearch classifier."""

    def __init__(self, data_dir: str, filter_class: str = "svm_cnn", use_ptyp: bool = False,
                 batch: int = 32):
        if filter_class not in ("svm", "cnn", "svm_cnn"):
            raise ValueError(f"unknown filter_class {filter_class!r}")
        import numpy as np
        from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
        self.data_dir = data_dir
        self.filter_class = filter_class
        self.use_ptyp = use_ptyp
        self.batch = batch
        with open(os.path.join(data_dir, "rct_model_calibration.json"), encoding="utf-8") as fh:
            self.constants = json.load(fh)
        cls = filter_class + ("_ptyp" if use_ptyp else "")
        self.cutoff = float(self.constants["thresholds"][cls]["sensitive"])
        if "svm" in filter_class:
            with np.load(os.path.join(data_dir, "rct_svm_weights.npz"), encoding="latin1",
                         allow_pickle=True) as raw:   # upstream file: pickled scipy CSR
                self.coef = np.asarray(raw["coef"].item().todense()).ravel()
                self.intercept = float(np.asarray(raw["intercept"]).ravel()[0])
            self.hv = HashingVectorizer(binary=False, ngram_range=(1, 1), stop_words="english")
        if "cnn" in filter_class:
            files = sorted(glob.glob(os.path.join(data_dir, "cnn*.h5")))
            if len(files) != 10:
                raise RuntimeError(f"expected 10 CNN weight files in {data_dir}, found {len(files)}")
            self.cnns = [_NumpyCNN(p) for p in files]
            with open(os.path.join(data_dir, "cnn_vocab_map.pck"), "rb") as fh:
                self.vocab = pickle.load(fh, encoding="latin1")
            self.analyzer = CountVectorizer(stop_words="english").build_analyzer()
        self.model_id = f"{UPSTREAM} numpy-port {cls} sensitive-cut={self.cutoff:.4f}"

    # -- upstream-equivalent pieces -------------------------------------------------
    def _cnn_ids(self, docs, maxlen=400):
        import numpy as np
        X = np.zeros((len(docs), maxlen), dtype=np.int64)
        for i, t in enumerate(docs):
            ids = [1] + [self.vocab.get(w, 2) for w in self.analyzer(t)]
            ids = ids[-maxlen:]                              # keras pad_sequences: truncating='pre'
            X[i, maxlen - len(ids):] = ids                   # padding='pre'
        return X

    def raw_scores(self, items: Sequence[dict]) -> list[float]:
        """Standardised RobotSearch score z per item ({'title','abstract','ptyp'?})."""
        import numpy as np
        from scipy.sparse import hstack
        sc = self.constants["scales"]
        ti = [it.get("title") or "" for it in items]
        ab = ["{}\n\n{}".format(it.get("title") or "", it.get("abstract") or "") for it in items]
        parts, weights = [], []
        if "svm" in self.filter_class:
            X = hstack([self.hv.transform(ab), self.hv.transform(ti)]).tocsr()
            s = X.dot(self.coef) + self.intercept
            parts.append((s - sc["svm"]["mean"]) / sc["svm"]["std"])
            weights.append(sc["svm"]["weight"])
        if "cnn" in self.filter_class:
            cnn = []
            for clf in self.cnns:
                p = np.concatenate([clf.predict(self._cnn_ids(ab[i:i + self.batch]))
                                    for i in range(0, len(ab), self.batch)])
                cnn.append((p - sc["cnn"]["mean"]) / sc["cnn"]["std"])
            if self.filter_class == "cnn":
                parts.append(np.mean(cnn, axis=0))
                weights.append(1.0)
            else:
                parts.extend(cnn)
                weights.extend([sc["cnn"]["weight"]] * len(cnn))
        z = np.average(np.vstack(parts), axis=0, weights=weights)
        if self.use_ptyp:
            m = np.array([(-1 if it.get("ptyp") is None else
                           int(any(t in it["ptyp"] for t in
                                   ("randomized controlled trial", "Randomized Controlled Trial", "D016449"))))
                          for it in items], dtype=float)
            pt = (m - sc["ptyp"]["mean"]) / sc["ptyp"]["std"]
            pt[m == -1] = 0.0
            z = z + pt
        return [float(v) for v in z]

    # -- RCTModel --------------------------------------------------------------------
    def predict_proba(self, records) -> list[Optional[float]]:
        items = [{"title": r.title or "", "abstract": r.abstract or "",
                  "ptyp": list(r.pub_types) if r.pub_types else None} for r in records]
        z = self.raw_scores(items) if items else []
        return [float(_sigmoid(v - self.cutoff)) for v in z]

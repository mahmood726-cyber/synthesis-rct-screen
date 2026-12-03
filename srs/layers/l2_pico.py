"""L2: PICO eligibility classifier.

Scores a (review criteria, record) PAIR, so one model serves reviews it has never
seen. CPU only. Two featurisers share one logistic-regression head:

  TfidfPairFeatures  - per-field cosine similarity (criteria field vs record
                       title+abstract), the same similarities z-scored and ranked
                       within the review batch, the record's tf-idf vector
                       restricted to criteria terms ("overlap"), and the record's
                       own tf-idf vector (abstract-only prior, e.g. design words).
  EmbedPairFeatures  - frozen sentence embeddings u (criteria) and v (record):
                       [u, v, u*v, |u-v|] + cosine + its within-batch z and rank.

Within-batch features make a record's score depend on the other records of the
same review passed in the same call. decide() must therefore be called with the
whole candidate set of one review (that is how the pipeline calls it); a batch
of fewer than MIN_BATCH records gets z = 0, rank = 0.5 and the flag "small_batch".

Score = LR probability that the record passes title/abstract screening (the
training label; see scripts/ingest_chan.py). Routing: score < threshold ->
EXCLUDE, else HUMAN. The threshold is a constructor argument chosen on
calibration data only; threshold=None routes everything to HUMAN ("uncalibrated").
Model artefacts live under the data dir (srs.config), never in git.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy import sparse

from srs.layers.base import fail_closed, make
from srs.records import Criteria, Decision, Record

NAME = "L2_pico"
FIELDS = ("question", "population", "intervention", "comparator", "outcomes", "other")
MIN_BATCH = 5


def criteria_texts(c: Criteria) -> dict:
    t = {f: (getattr(c, f) or "").strip() for f in FIELDS}
    t["all"] = " \n".join(v for v in t.values() if v)
    return t


def record_text(r: Record) -> str:
    return f"{r.title or ''}. {r.abstract or ''}".strip()


def _batch_stats(s: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise within-batch z-score and percentile rank of an (n, k) array."""
    if n < MIN_BATCH:
        return np.zeros_like(s), np.full_like(s, 0.5)
    mu, sd = s.mean(axis=0, keepdims=True), s.std(axis=0, keepdims=True)
    z = np.where(sd > 1e-9, (s - mu) / np.maximum(sd, 1e-9), 0.0)
    order = s.argsort(axis=0, kind="stable").argsort(axis=0, kind="stable")
    rank = order / max(n - 1, 1)
    return z, rank


class TfidfPairFeatures:
    kind = "tfidf"

    def __init__(self, max_features: int = 50000, min_df: int = 5, use_overlap: bool = True,
                 use_record_terms: bool = True):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(max_features=max_features, min_df=min_df, sublinear_tf=True,
                                   stop_words="english", dtype=np.float32, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
        self.use_overlap = use_overlap
        self.use_record_terms = use_record_terms

    def fit(self, texts) -> "TfidfPairFeatures":
        self.vec.fit(texts)
        return self

    def dense_names(self) -> list:
        base = [f"cos_{f}" for f in FIELDS + ("all",)] + ["cos_all_title"]
        return base + [f"z_{b}" for b in base] + [f"rank_{b}" for b in base] + ["has_abstract", "log_len"]

    def transform(self, c: Criteria, recs: list[Record]):
        ct = criteria_texts(c)
        C = self.vec.transform([ct[f] for f in FIELDS + ("all",)])           # (7, V), l2-normalised
        R = self.vec.transform([record_text(r) for r in recs])                # (n, V)
        T = self.vec.transform([r.title or "" for r in recs])
        sims = np.hstack([(R @ C.T).toarray(), (T @ C[-1].T).toarray()]).astype(np.float64)
        z, rank = _batch_stats(sims, len(recs))
        extra = np.array([[r.abstract is not None, math.log1p(len(record_text(r)))] for r in recs], dtype=np.float64)
        blocks = [sparse.csr_matrix(np.hstack([sims, z, rank, extra]))]
        if self.use_overlap:
            mask = (C[-1].toarray().ravel() > 0).astype(np.float32)
            blocks.append((R @ sparse.diags(mask)).tocsr())
        if self.use_record_terms:
            blocks.append(R)
        return sparse.hstack(blocks, format="csr", dtype=np.float32)


class EmbedPairFeatures:
    """encoder: callable(list[str]) -> (n, d) L2-normalised float array."""
    kind = "embed"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 encoder: Optional[Callable] = None, max_seq_length: int = 256):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self._encoder = encoder

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_encoder"] = None                    # never pickle the network; reload by name
        return d

    def encoder(self) -> Callable:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(self.model_name, device="cpu")
            m.max_seq_length = getattr(self, "max_seq_length", 256)
            self._encoder = lambda xs: m.encode(list(xs), batch_size=64, normalize_embeddings=True,
                                                convert_to_numpy=True, show_progress_bar=False)
        return self._encoder

    def fit(self, texts) -> "EmbedPairFeatures":
        return self

    def transform(self, c: Criteria, recs: list[Record], rec_emb: Optional[np.ndarray] = None,
                  crit_emb: Optional[np.ndarray] = None):
        ct = criteria_texts(c)
        enc = self.encoder() if (rec_emb is None or crit_emb is None) else None
        if crit_emb is None:
            crit_emb = enc([ct["all"], ct["question"] or ct["all"], ct["other"] or ct["all"]])
        V = enc([record_text(r) for r in recs]) if rec_emb is None else rec_emb
        V = np.asarray(V, dtype=np.float32)
        U = np.asarray(crit_emb, dtype=np.float32)
        u = np.broadcast_to(U[0], V.shape)
        sims = (V @ U.T).astype(np.float64)                                      # (n, 3)
        z, rank = _batch_stats(sims, len(recs))
        extra = np.array([[r.abstract is not None] for r in recs], dtype=np.float32)
        return np.hstack([u, V, u * V, np.abs(u - V), sims, z, rank, extra]).astype(np.float32)


class PicoModel:
    """Featuriser + logistic regression. Serialised with joblib into the data dir."""

    def __init__(self, features, C: float = 1.0, max_iter: int = 1000):
        from sklearn.linear_model import LogisticRegression
        self.features = features
        self.clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        self.meta: dict = {}

    @property
    def version(self) -> str:
        return self.meta.get("version", f"{self.features.kind}-untrained")

    def fit_matrix(self, X, y) -> "PicoModel":
        if isinstance(X, np.ndarray):
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler().fit(X)
            X = self.scaler.transform(X)
        self.clf.fit(X, np.asarray(y))
        return self

    def proba_matrix(self, X) -> np.ndarray:
        if isinstance(X, np.ndarray) and getattr(self, "scaler", None) is not None:
            X = self.scaler.transform(X)
        return self.clf.predict_proba(X)[:, 1]

    def score(self, c: Criteria, recs: list[Record], **kw) -> np.ndarray:
        return self.proba_matrix(self.features.transform(c, recs, **kw))

    def save(self, path: Path) -> str:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def load(path: Path) -> "PicoModel":
        import joblib
        m = joblib.load(path)
        if not isinstance(m, PicoModel):
            raise TypeError(f"{path} is not a PicoModel")
        return m


class L2Pico:
    name = NAME

    def __init__(self, model: PicoModel, threshold: Optional[float], protocol_sha: str = ""):
        if threshold is not None and not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold out of [0,1]: {threshold!r}")
        self.m = model
        self.threshold = threshold
        self.protocol_sha = protocol_sha
        self.model = f"L2_pico/{model.version}"

    def decide(self, records: list[Record], criteria: Criteria) -> list[Decision]:
        if not records:
            return []
        try:
            for r in records:
                if r.review_id != criteria.review_id:
                    raise ValueError(f"record {r.record_id} is from {r.review_id}, criteria from {criteria.review_id}")
            scores = np.asarray(self.m.score(criteria, records), dtype=float)
            if scores.shape != (len(records),):
                raise ValueError(f"model returned shape {scores.shape} for {len(records)} records")
        except Exception as e:                      # any failure: everything to HUMAN
            return [fail_closed(r, NAME, f"{type(e).__name__}: {e}", model=self.model) for r in records]
        small = len(records) < MIN_BATCH
        out = []
        for r, s in zip(records, scores):
            flags = ["small_batch"] if small else []
            if not math.isfinite(s) or not (0.0 <= s <= 1.0):
                out.append(fail_closed(r, NAME, f"non-finite score {s!r}", model=self.model))
                continue
            if r.abstract is None:
                out.append(make(r, NAME, "HUMAN", score=s, reason="missing abstract",
                                flags=flags + ["missing_abstract"], model=self.model, protocol_sha=self.protocol_sha))
                continue
            if self.threshold is None:
                out.append(make(r, NAME, "HUMAN", score=s, reason="no calibrated threshold",
                                flags=flags + ["uncalibrated"], model=self.model, protocol_sha=self.protocol_sha))
                continue
            route = "EXCLUDE" if s < self.threshold else "HUMAN"
            out.append(make(r, NAME, route, score=s, reason=f"p={s:.4f} vs t={self.threshold:.4f}",
                            flags=flags, model=self.model, protocol_sha=self.protocol_sha))
        return out

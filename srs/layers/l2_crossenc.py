"""Gate 2: calibrated CPU cross-encoders, with fail-closed routing."""
from __future__ import annotations

import math

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from srs.layers.base import fail_closed, make
from srs.records import Criteria, Record


def probabilities(values, n: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("expected one finite probability in [0,1] per record")
    return values


def _log_odds(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


class L2CrossEncoder:
    name = "L2_pico"

    def __init__(self, models, threshold: float | None, *, aggregation: str = "mean",
                 calibration: str = "isotonic", calibration_data=None):
        self.models = tuple(models) if isinstance(models, (list, tuple)) else (models,)
        if not 1 <= len(self.models) <= 3:
            raise ValueError("provide one model or an ensemble of two or three")
        if aggregation not in ("mean", "max", "mean_logit"):
            raise ValueError("aggregation must be mean, max or mean_logit")
        if calibration not in ("isotonic", "platt", "none"):
            raise ValueError("calibration must be isotonic, platt or none")
        # "none": the threshold was chosen on held-out recall of the RAW aggregate
        # (scripts/ensemble_val.py), so no calibrator is fitted or needed.
        if threshold is not None and (isinstance(threshold, bool) or
                                      not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("threshold must be in [0,1] or None")
        self.threshold = threshold
        self.aggregation = aggregation
        self.calibration = calibration
        self.calibrator = None
        self.calibration_reviews = ()
        self.model = (f"crossenc:{aggregation}:{calibration}:" +
                      "|".join(str(getattr(m, "version", type(m).__name__)) for m in self.models))
        if calibration_data is not None:
            pairs, labels = calibration_data
            self.fit_calibration(pairs, labels)

    def _raw(self, criteria, records):
        criteria.validate()
        for record in records:
            record.validate()
            if record.review_id != criteria.review_id:
                raise ValueError("record and criteria review_id differ")
        scores = np.stack([probabilities(m.score(criteria, records), len(records)) for m in self.models])
        if self.aggregation == "mean_logit":
            p = np.clip(scores, 1e-10, 1 - 1e-10)
            return 1.0 / (1.0 + np.exp(-(np.log(p) - np.log1p(-p)).mean(axis=0)))
        return scores.mean(axis=0) if self.aggregation == "mean" else scores.max(axis=0)

    def fit_calibration(self, pairs: list[tuple[Criteria, Record]], labels,
                        *, training_review_ids=()) -> "L2CrossEncoder":
        """Fit AFTER aggregation on caller-supplied held-out calibration pairs.

        The caller owns data provenance and split assignment. If training review
        IDs are supplied, overlap is rejected before any model is scored.
        """
        if self.calibration == "none":
            raise ValueError("calibration='none' takes a recall-rule threshold; nothing to fit")
        self.calibrator = None  # A failed refit must never retain a stale fit.
        self.calibration_reviews = ()
        y = np.asarray(labels)
        if not pairs or y.shape != (len(pairs),) or y.dtype.kind not in "ifu" or not np.isin(y, [0, 1]).all():
            raise ValueError("calibration needs binary labels aligned to nonempty pairs")
        if set(y.tolist()) != {0, 1}:
            raise ValueError("calibration needs both classes")
        reviews = {c.review_id for c, _ in pairs}
        if reviews & set(training_review_ids):
            raise ValueError("calibration reviews overlap training reviews")
        groups = {}
        for i, (criteria, record) in enumerate(pairs):
            if record.abstract is None or not record.abstract.strip():
                raise ValueError("missing_abstract in calibration data")
            group = groups.setdefault(criteria.review_id, (criteria, [], []))
            if group[0] != criteria:
                raise ValueError("inconsistent criteria within a calibration review")
            group[1].append(record)
            group[2].append(i)
        raw = np.empty(len(pairs))
        for criteria, records, indices in groups.values():
            raw[indices] = self._raw(criteria, records)
        if self.calibration == "isotonic":
            fitted = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
        else:
            fitted = LogisticRegression(C=1e6, solver="lbfgs", random_state=0,
                                        max_iter=1000).fit(_log_odds(raw), y)
        self.calibrator = fitted
        self.calibration_reviews = tuple(sorted(reviews))
        return self

    def score(self, criteria: Criteria, records: list[Record]) -> np.ndarray:
        if self.calibrator is None and self.calibration != "none":
            raise ValueError("uncalibrated: fit on held-out calibration data first")
        if not records:
            return np.empty(0)
        raw = self._raw(criteria, records)
        if self.calibration == "none":
            return probabilities(raw, len(records))
        values = (self.calibrator.predict(raw) if self.calibration == "isotonic"
                  else self.calibrator.predict_proba(_log_odds(raw))[:, 1])
        return probabilities(values, len(records))

    def decide(self, records: list[Record], criteria: Criteria):
        # Missing abstracts are resolved individually even if another record fails.
        decisions, present, positions = [None] * len(records), [], []
        for i, record in enumerate(records):
            if record.abstract is None or (isinstance(record.abstract, str) and not record.abstract.strip()):
                decisions[i] = make(record, self.name, "HUMAN", flags=["missing_abstract"],
                                    reason="abstract unavailable", model=self.model)
            else:
                present.append(record)
                positions.append(i)
        if present:
            try:
                scores = self.score(criteria, present)
                for i, record, score in zip(positions, present, scores):
                    exclude = self.threshold is not None and score < self.threshold
                    decisions[i] = make(record, self.name, "EXCLUDE" if exclude else "HUMAN",
                                        score=score, model=self.model,
                                        flags=["uncalibrated_threshold"] if self.threshold is None else [],
                                        reason="below calibrated threshold" if exclude else "human review")
            except Exception as exc:
                for i, record in zip(positions, present):
                    decisions[i] = fail_closed(record, self.name, str(exc), model=self.model)
        return decisions

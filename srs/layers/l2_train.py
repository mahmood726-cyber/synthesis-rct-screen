"""Training / validation helpers for L2 (used by scripts/train_l2.py and the tests).

Rules enforced here: train on the train split only, choose hyperparameters on
the validation split only, never read SYNERGY.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Iterable, Optional

import numpy as np
from scipy import sparse

from srs.bench.metrics import confusion_by_review, routes_from_scores, summarise, threshold_for_recall
from srs.layers.l2_pico import PicoModel, record_text
from srs.records import Criteria, Record


def group_by_review(records: Iterable[Record]) -> dict:
    out = defaultdict(list)
    for r in records:
        if r.review_id.startswith("synergy:"):
            raise ValueError("SYNERGY records must never enter L2 training or validation")
        out[r.review_id].append(r)
    return dict(out)


def sample_reviews(by_review: dict, max_reviews: int, seed: int = 20261201) -> dict:
    if not max_reviews or len(by_review) <= max_reviews:
        return by_review
    keys = sorted(by_review)
    random.Random(seed).shuffle(keys)
    return {k: by_review[k] for k in sorted(keys[:max_reviews])}


def build_matrix(model: PicoModel, crit: dict, by_review: dict, emb: Optional[dict] = None):
    """Rows for every review that has criteria. Returns X, y, keys, skipped_review_ids."""
    blocks, y, keys, skipped = [], [], [], []
    for rid in sorted(by_review):
        c = crit.get(rid)
        if c is None:
            skipped.append(rid)
            continue
        recs = by_review[rid]
        kw = {}
        if emb is not None:
            ce, re_ = emb[rid]
            kw = {"crit_emb": ce, "rec_emb": re_}
        blocks.append(model.features.transform(c, recs, **kw))
        y.extend(int(r.label) for r in recs)
        keys.extend(r.key for r in recs)
    if not blocks:
        raise ValueError("no review had criteria; nothing to train on")
    X = sparse.vstack(blocks, format="csr") if sparse.issparse(blocks[0]) else np.vstack(blocks)
    return X, np.asarray(y), keys, skipped


def evaluate(scores: dict, labels: dict, missing_abstract: set, target: float = 0.99) -> dict:
    """Global threshold reaching `target` pooled recall, then protocol-style summary."""
    pos = [s for k, s in scores.items() if labels.get(k) == 1 and k not in missing_abstract]
    t = threshold_for_recall(pos, target)
    if t is None:
        raise ValueError("no positives in evaluation set")
    routes = routes_from_scores(scores, t, missing_abstract)
    s = summarise(confusion_by_review(labels, routes))
    s.pop("reviews", None)
    s["threshold"] = t
    s["target_recall"] = target
    return s


def fit_vectorizer_texts(by_review: dict, crit: dict, max_docs: int = 200000, seed: int = 20261201) -> list:
    texts = [record_text(r) for rs in by_review.values() for r in rs]
    if len(texts) > max_docs:
        texts = random.Random(seed).sample(texts, max_docs)
    texts += [" ".join([c.question, c.other, c.population, c.intervention, c.outcomes]) for c in crit.values()]
    return texts


def train_select(make_model: Callable[[float], PicoModel], Cs: list, crit: dict, train: dict, val: dict,
                 target: float = 0.99, emb_train=None, emb_val=None, final_val: Optional[dict] = None,
                 log=print) -> tuple[PicoModel, dict]:
    """Fit features on TRAIN, fit one LR per C on TRAIN, pick C on VALIDATION.

    Selection criterion: median per-review specificity at the threshold giving
    `target` pooled recall on validation (ties -> pooled specificity).
    """
    base = make_model(Cs[0])
    base.features.fit(fit_vectorizer_texts(train, crit))
    Xtr, ytr, _, sk_tr = build_matrix(base, crit, train, emb_train)
    Xva, yva, kva, sk_va = build_matrix(base, crit, val, emb_val)
    labels = dict(zip(kva, (int(v) for v in yva)))
    val_recs = {r.key: r for rs in val.values() for r in rs}
    missing = {k for k in kva if val_recs[k].abstract is None}
    results = {}
    best = None
    for C in Cs:
        m = make_model(C)
        m.features = base.features
        m.fit_matrix(Xtr, ytr)
        p = m.proba_matrix(Xva)
        scores = dict(zip(kva, (float(x) for x in p)))
        ev = evaluate(scores, labels, missing, target)
        if final_val is not None:
            fl = {k: final_val.get(k, 0) for k in kva}
            ev["vs_final_inclusion_at_same_threshold"] = _at_threshold(scores, fl, missing, ev["threshold"])
        brier = float(np.mean((p - yva) ** 2))
        ev["brier"] = brier
        results[C] = ev
        spec_med = ev["per_review"]["specificity"].get("median", -1)
        log(f"C={C}: threshold={ev['threshold']:.4g} recall={ev['recall_pooled']['x']}/{ev['recall_pooled']['n']} "
            f"spec_median={spec_med:.4f} spec_pooled={ev['specificity_pooled']['value']:.4f} brier={brier:.4f}")
        keyv = (spec_med, ev["specificity_pooled"]["value"] or 0)
        if best is None or keyv > best[0]:
            best = (keyv, C, m)
    _, C, m = best
    m.meta.update({"C": C, "n_train_rows": int(len(ytr)), "n_train_pos": int(ytr.sum()),
                   "n_train_reviews": len(train) - len(sk_tr), "skipped_train_reviews_no_criteria": len(sk_tr),
                   "n_val_rows": int(len(yva)), "n_val_reviews": len(val) - len(sk_va),
                   "skipped_val_reviews_no_criteria": len(sk_va), "validation": results[C]})
    return m, {"selected_C": C, "by_C": results}


def _at_threshold(scores, labels, missing, t):
    routes = routes_from_scores(scores, t, missing)
    s = summarise(confusion_by_review(labels, routes))
    return {k: s[k] for k in ("recall_pooled", "specificity_pooled", "per_review", "n_included")}

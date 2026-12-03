"""Screening metrics. Fail-closed: a record with no decision counts as HUMAN."""
from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Confusion:
    review_id: str
    tp: int = 0   # included, routed HUMAN
    fn: int = 0   # included, routed EXCLUDE  (a miss)
    tn: int = 0   # not included, routed EXCLUDE
    fp: int = 0   # not included, routed HUMAN
    undecided: int = 0  # records with no decision (already counted as HUMAN)

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.tn + self.fp

    @property
    def n_pos(self) -> int:
        return self.tp + self.fn

    @property
    def n_neg(self) -> int:
        return self.tn + self.fp

    def recall(self):
        return self.tp / self.n_pos if self.n_pos else None

    def specificity(self):
        return self.tn / self.n_neg if self.n_neg else None

    def manual_fraction(self):
        return (self.tp + self.fp) / self.n if self.n else None

    def wss(self):
        r = self.recall()
        if r is None or not self.n:
            return None
        return (self.tn + self.fn) / self.n - (1.0 - r)


def confusion_by_review(labels: dict, routes: dict) -> dict:
    """labels: {(review_id, record_id): 0/1}; routes: {(review_id, record_id): 'EXCLUDE'|'HUMAN'}.

    Every labelled record is scored. A missing or unrecognised route is HUMAN.
    Routes for unlabelled keys are ignored but counted in the returned extras.
    """
    out: dict = {}
    for key, y in labels.items():
        rid = key[0]
        c = out.setdefault(rid, Confusion(rid))
        route = routes.get(key)
        if route not in ("EXCLUDE", "HUMAN"):
            c.undecided += 1
            route = "HUMAN"
        if y == 1:
            if route == "HUMAN":
                c.tp += 1
            else:
                c.fn += 1
        elif y == 0:
            if route == "EXCLUDE":
                c.tn += 1
            else:
                c.fp += 1
        else:
            raise ValueError(f"label must be 0/1 for {key}, got {y!r}")
    return out


def clopper_pearson_lower(x: int, n: int, alpha: float = 0.05) -> float | None:
    """Exact one-sided (1-alpha) lower bound for a binomial proportion x/n."""
    if n <= 0:
        return None
    if x == 0:
        return 0.0
    if x == n:
        return alpha ** (1.0 / n)
    # bisection on the binomial upper tail: P(X >= x | p) = alpha
    lo, hi = 0.0, x / n
    for _ in range(200):
        mid = (lo + hi) / 2
        if _binom_sf(x, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def _binom_sf(x: int, n: int, p: float) -> float:
    """P(X >= x) for Binomial(n, p), computed on the log scale."""
    if p <= 0:
        return 0.0 if x > 0 else 1.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
             for k in range(x, n + 1)]
    m = max(terms)
    return math.exp(m) * sum(math.exp(t - m) for t in terms)


def cluster_bootstrap_recall(conf: dict, n_boot: int = 2000, seed: int = 20261201):
    """95% percentile CI for pooled recall, resampling reviews with replacement."""
    revs = [c for c in conf.values() if c.n_pos > 0]
    if not revs:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        s = [revs[rng.randrange(len(revs))] for _ in revs]
        pos = sum(c.n_pos for c in s)
        stats.append(sum(c.tp for c in s) / pos)
    stats.sort()
    return (stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))])


def _summ(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    return {"n": len(vals), "median": statistics.median(vals), "q1": q[0], "q3": q[2],
            "min": min(vals), "max": max(vals)}


def summarise(conf: dict, seed: int = 20261201) -> dict:
    tp = sum(c.tp for c in conf.values())
    pos = sum(c.n_pos for c in conf.values())
    tn = sum(c.tn for c in conf.values())
    neg = sum(c.n_neg for c in conf.values())
    human = sum(c.tp + c.fp for c in conf.values())
    n = sum(c.n for c in conf.values())
    return {
        "n_reviews": len(conf),
        "n_records": n,
        "n_included": pos,
        "n_undecided_counted_as_human": sum(c.undecided for c in conf.values()),
        "recall_pooled": {"x": tp, "n": pos, "value": tp / pos if pos else None,
                          "lower95_one_sided": clopper_pearson_lower(tp, pos)},
        "recall_cluster_ci95": cluster_bootstrap_recall(conf, seed=seed),
        "specificity_pooled": {"x": tn, "n": neg, "value": tn / neg if neg else None},
        "manual_fraction_pooled": {"x": human, "n": n, "value": human / n if n else None},
        "per_review": {
            "recall": _summ([c.recall() for c in conf.values()]),
            "specificity": _summ([c.specificity() for c in conf.values()]),
            "manual_fraction": _summ([c.manual_fraction() for c in conf.values()]),
            "wss": _summ([c.wss() for c in conf.values()]),
        },
        "reviews": {rid: {"tp": c.tp, "fn": c.fn, "tn": c.tn, "fp": c.fp, "undecided": c.undecided}
                    for rid, c in sorted(conf.items())},
        "flags": _defect_flags(conf),
        "worst_case": worst_case(conf),
    }


def _defect_flags(conf: dict) -> list:
    """Any 100% is a defect report, not a headline."""
    flags = []
    for rid, c in conf.items():
        if c.n_neg and c.tn == c.n_neg:
            flags.append(f"{rid}: specificity is 100% ({c.tn}/{c.n_neg}); investigate")
        if c.n_pos == 0:
            flags.append(f"{rid}: no included records; recall undefined")
    return flags


def threshold_for_recall(scores_pos: list, target: float) -> float | None:
    """Highest threshold t such that the fraction of positive scores >= t is >= target.

    Records with score >= t go to HUMAN. Returns None when there are no positives.
    """
    if not scores_pos:
        return None
    s = sorted(scores_pos, reverse=True)
    k = math.ceil(target * len(s))        # number of positives that must be kept
    k = max(1, min(k, len(s)))
    return s[k - 1]


def routes_from_scores(scores: dict, threshold: float, missing_abstract: set | None = None) -> dict:
    """score >= threshold -> HUMAN; None/NaN score -> HUMAN; flagged keys -> HUMAN."""
    missing_abstract = missing_abstract or set()
    out = {}
    for k, s in scores.items():
        if s is None or (isinstance(s, float) and math.isnan(s)) or k in missing_abstract:
            out[k] = "HUMAN"
        else:
            out[k] = "HUMAN" if s >= threshold else "EXCLUDE"
    return out


def zero_miss_n_required(recall_bound: float, alpha: float = 0.05) -> int:
    return math.ceil(math.log(alpha) / math.log(recall_bound))


# ---- protocol v0.2 reporting (AMENDMENT_v0.2.md section 1) ----
def worst_case(conf: dict, small_lo: int = 5, small_hi: int = 15) -> dict:
    """Worst-case per-review recall overall and in the small-review stratum."""
    def worst(cs):
        cs = [c for c in cs if c.n_pos > 0]
        if not cs:
            return None
        c = min(cs, key=lambda c: (c.recall(), -c.n_pos, c.review_id))
        return {"review_id": c.review_id, "recall": c.recall(), "tp": c.tp, "n_included": c.n_pos,
                "misses": c.fn}
    small = [c for c in conf.values() if small_lo <= c.n_pos <= small_hi]
    sm_tp, sm_pos = sum(c.tp for c in small), sum(c.n_pos for c in small)
    return {"worst_review": worst(conf.values()),
            "small_stratum": {"n_reviews": len(small), "recall_pooled": {"x": sm_tp, "n": sm_pos},
                              "worst_review": worst(small),
                              "n_reviews_with_any_miss": sum(1 for c in small if c.fn)}}


def landmark_misses(landmarks: dict, routes: dict) -> list:
    """landmarks: {review_id: (review_id, record_id)}; any landmark not routed HUMAN is a miss.
    A landmark with no decision counts as HUMAN (fail-closed), consistent with confusion_by_review."""
    return sorted(rid for rid, key in landmarks.items() if routes.get(key, "HUMAN") == "EXCLUDE")

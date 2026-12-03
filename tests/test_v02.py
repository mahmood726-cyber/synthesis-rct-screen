import random

from srs.bench import metrics as m
from srs.bench import splits as s


def corpus(n=400, seed=1):
    rng = random.Random(seed)
    rev = {}
    for i in range(n):
        k = rng.choice([3, 6, 9, 12, 20, 40])
        rev[f"p70:CD{i:06d}"] = {f"{i}-{j}" for j in range(k)}
    # shared trials create multi-review components
    for i in range(0, 60, 3):
        rev[f"p70:CD{i:06d}"].add(f"shared-{i}")
        rev[f"p70:CD{i + 1:06d}"].add(f"shared-{i}")
    return rev


def split_of(sp):
    return {r: k for k in ("test", "calibration", "train") for r in sp[k]}


def test_no_trial_in_two_splits_and_full_coverage():
    rev = corpus()
    sp = s.p70_split(rev)
    where = split_of(sp)
    assert set(where) == set(rev)                       # every review assigned exactly once
    owner = {}
    for r, pm in rev.items():
        for p in pm:
            owner.setdefault(p, set()).add(where[r])
    assert all(len(v) == 1 for v in owner.values())


def test_quotas_and_determinism():
    rev = corpus()
    a, b = s.p70_split(rev), s.p70_split(dict(reversed(list(rev.items()))))
    assert a == b
    assert len(a["test"]) >= s.P70_TEST_MIN and a["n_small_test"] >= s.P70_TEST_SMALL_MIN
    assert len(a["calibration"]) >= s.P70_CAL_TARGET
    assert len(a["test"]) <= s.P70_TEST_MIN * s.P70_OVERSHOOT


def test_synergy_overlap_forces_same_split():
    rev = corpus()
    rev["p70:CD999998"] = {"syn-test-pmid", "x1", "x2"}
    rev["p70:CD999999"] = {"syn-cal-pmid", "y1", "y2"}
    sp = s.p70_split(rev, {"syn-test-pmid": "test", "syn-cal-pmid": "calibration"})
    where = split_of(sp)
    assert where["p70:CD999998"] == "test" and where["p70:CD999999"] == "calibration"
    assert sp["forced"]["p70:CD999998"] == "test"


def test_worst_case_and_small_stratum():
    labels, routes = {}, {}
    for rid, n_pos, misses in [("big", 40, 0), ("small", 9, 1), ("mid", 20, 1)]:
        for i in range(n_pos):
            labels[(rid, str(i))] = 1
            routes[(rid, str(i))] = "EXCLUDE" if i < misses else "HUMAN"
    conf = m.confusion_by_review(labels, routes)
    wc = m.worst_case(conf)
    assert wc["worst_review"]["review_id"] == "small" and wc["worst_review"]["misses"] == 1
    assert abs(wc["worst_review"]["recall"] - 8 / 9) < 1e-12
    assert wc["small_stratum"]["n_reviews"] == 1 and wc["small_stratum"]["n_reviews_with_any_miss"] == 1
    assert "worst_case" in m.summarise(conf)


def test_landmark_miss_and_missing_decision_is_human():
    lm = {"r1": ("r1", "a"), "r2": ("r2", "b"), "r3": ("r3", "c")}
    assert m.landmark_misses(lm, {("r1", "a"): "EXCLUDE", ("r2", "b"): "HUMAN"}) == ["r1"]

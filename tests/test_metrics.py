import math

import pytest

from srs.bench import metrics as m
from srs.bench.run import final_routes
from srs.records import Decision


def test_missing_route_is_human_not_exclude():
    labels = {("r", "a"): 1, ("r", "b"): 0, ("r", "c"): 0}
    conf = m.confusion_by_review(labels, {("r", "b"): "EXCLUDE"})
    c = conf["r"]
    assert (c.tp, c.fn, c.tn, c.fp, c.undecided) == (1, 0, 1, 1, 2)


def test_garbage_route_is_human():
    conf = m.confusion_by_review({("r", "a"): 1}, {("r", "a"): "exclude"})
    assert conf["r"].fn == 0 and conf["r"].tp == 1


def test_metrics_values():
    labels = {("r", str(i)): (1 if i < 10 else 0) for i in range(100)}
    routes = {k: ("HUMAN" if int(k[1]) < 9 or int(k[1]) >= 95 else "EXCLUDE") for k in labels}
    c = m.confusion_by_review(labels, routes)["r"]
    assert c.recall() == 0.9 and c.specificity() == 85 / 90
    assert math.isclose(c.manual_fraction(), 14 / 100)
    assert math.isclose(c.wss(), (85 + 1) / 100 - 0.1)


def test_clopper_pearson_zero_miss_matches_closed_form():
    assert math.isclose(m.clopper_pearson_lower(1497, 1497), 0.05 ** (1 / 1497))
    assert m.clopper_pearson_lower(1497, 1497) >= 0.998
    assert m.clopper_pearson_lower(1495, 1495) < 0.998
    assert m.zero_miss_n_required(0.998) == 1497


def test_clopper_pearson_known_value():
    # Reference: scipy.stats.beta.ppf(0.05, 95, 6) = 0.8977466223567255 (exact CP lower bound)
    assert abs(m.clopper_pearson_lower(95, 100) - 0.8977466223567255) < 1e-9
    # scipy.stats.beta.ppf(0.05, 7, 4) = 0.39337578389458766
    assert abs(m.clopper_pearson_lower(7, 10) - 0.39337578389458766) < 1e-9


def test_threshold_for_recall_keeps_target():
    pos = [0.9, 0.8, 0.7, 0.6, 0.1]
    t = m.threshold_for_recall(pos, 0.8)
    assert sum(s >= t for s in pos) / len(pos) >= 0.8
    assert t == 0.6
    assert m.threshold_for_recall(pos, 1.0) == 0.1


def test_routes_from_scores_fail_closed():
    r = m.routes_from_scores({("r", "a"): None, ("r", "b"): float("nan"), ("r", "c"): 0.0,
                              ("r", "d"): 0.0}, 0.5, missing_abstract={("r", "d")})
    assert r == {("r", "a"): "HUMAN", ("r", "b"): "HUMAN", ("r", "c"): "EXCLUDE", ("r", "d"): "HUMAN"}


def test_hundred_percent_specificity_is_flagged():
    conf = m.confusion_by_review({("r", "a"): 1, ("r", "b"): 0}, {("r", "a"): "HUMAN", ("r", "b"): "EXCLUDE"})
    assert any("100%" in f for f in m.summarise(conf)["flags"])


def test_final_route_conjunction_and_flags():
    D = lambda layer, route, flags=(): Decision("r", "a", layer, route, flags=list(flags))
    assert final_routes([D("L1_rct", "EXCLUDE"), D("L2_pico", "EXCLUDE")])[("r", "a")] == "EXCLUDE"
    assert final_routes([D("L1_rct", "EXCLUDE"), D("L2_pico", "HUMAN")])[("r", "a")] == "HUMAN"
    assert final_routes([D("L1_rct", "EXCLUDE", ["missing_abstract"])])[("r", "a")] == "HUMAN"
    assert final_routes([D("L1_rct", "HUMAN"), D("COMBINE", "EXCLUDE")])[("r", "a")] == "EXCLUDE"


def test_cluster_bootstrap_deterministic():
    labels = {(f"r{j}", str(i)): (1 if i < 5 else 0) for j in range(5) for i in range(20)}
    routes = {k: "HUMAN" if not (k[0] == "r0" and k[1] == "0") else "EXCLUDE" for k in labels}
    conf = m.confusion_by_review(labels, routes)
    a, b = m.cluster_bootstrap_recall(conf), m.cluster_bootstrap_recall(conf)
    assert a == b and a[0] <= 24 / 25 <= a[1]


def test_bad_label_raises():
    with pytest.raises(ValueError):
        m.confusion_by_review({("r", "a"): 2}, {})

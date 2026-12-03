from scripts.gate2_p70_calibrate import choose, evaluate, sample_review
from srs.records import Record


def row(rid, i, label, logit, pmid=None):
    return {"review_id": rid, "record_id": str(i), "pmid": pmid, "label": label,
            "logit": logit, "n_neg_population": 10}


def planted():
    # review a: 20 includes at logit 1..20 (one at -3.0); review b: 5 includes >= 0, one landmark at -1.0
    rows = [row("a", i, 1, float(i)) for i in range(1, 20)] + [row("a", 99, 1, -3.0)]
    rows += [row("b", i, 1, 2.0) for i in range(4)] + [row("b", 9, 1, -1.0, pmid="L")]
    rows += [row("a", 100 + i, 0, -5.0 + i * 0.1) for i in range(50)]
    rows += [row("b", 200, 1, None)]          # no abstract: always kept, never a miss
    return rows


def test_rule_respects_worst_review_and_landmark():
    rows = planted()
    # pooled recall 0.995 with 26 includes forbids any miss, so t2 <= -3.0
    assert choose(rows, {"b": "L"}) == -3.0
    e = evaluate(rows, -3.0, {"b": "L"})
    assert e["recall"] == [26, 26] and e["landmark_misses"] == []
    e2 = evaluate(rows, -0.5, {"b": "L"})
    assert e2["landmark_misses"] == ["b"] and e2["worst_review"] == ["b", 5, 6]


def test_no_abstract_include_never_missed():
    assert evaluate(planted(), 100.0, {})["recall"][0] == 1


def test_sample_is_seeded_and_capped():
    recs = [Record("r", f"n{i}", label=0) for i in range(300)] + [Record("r", "p", label=1)]
    p1, n1, pop = sample_review(recs, 3)
    p2, n2, _ = sample_review(list(reversed(recs)), 3)
    assert len(p1) == 1 and len(n1) == 100 and pop == 300
    assert [r.record_id for r in n1] == [r.record_id for r in n2]   # order-independent

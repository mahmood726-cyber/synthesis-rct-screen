import json

from scripts.val_specificity import summarise


def test_counts_and_direction():
    rows = [("a", 1, 0.9), ("a", 1, 0.1), ("a", 0, 0.05), ("a", 0, 0.8),
            ("b", 1, 0.7), ("b", 0, 0.01), ("b", 0, 0.02)]
    out = summarise(rows, 0.5)
    assert out["recall"] == [2, 3]                 # a's 0.1 positive is excluded (a miss)
    assert out["spec_pooled"] == [3, 4]            # only a's 0.8 negative is kept
    assert out["reviews_with_miss"] == [1, 2]
    assert out["worst_review"] == {"review_id": "a", "retained": 1, "n_positive": 2}
    json.dumps(out)                                 # the tiny-biobert run died on int64 here


def test_score_equal_to_threshold_is_kept():
    out = summarise([("a", 1, 0.5), ("a", 0, 0.5)], 0.5)
    assert out["recall"] == [1, 1] and out["spec_pooled"] == [0, 1]

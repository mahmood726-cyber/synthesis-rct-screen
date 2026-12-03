"""Validation specificity of a trained cross-encoder at its own recall-calibrated threshold.

The training report records recall only; this rescoring adds the negatives. Writes
<model_dir>/val_specificity.json (counts as n of N) and <model_dir>/val_scores.jsonl
(per-pair scores, so later thresholds or ensembles need no rescoring).

  python scripts/val_specificity.py --model <dir with final/ and training_report.json> \
      --pairs <pairs.jsonl> --split <split.json>
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_crossenc import read_pairs, split_pairs  # noqa: E402


def summarise(rows, t):
    """rows: (review_id, label, score). Exclude iff score < t. Plain ints only (JSON-safe)."""
    neg = defaultdict(lambda: [0, 0])
    pos = defaultdict(lambda: [0, 0])
    for rid, label, sc in rows:
        if label == 1:
            pos[rid][0] += 1
            pos[rid][1] += int(sc >= t)
        elif label == 0:
            neg[rid][0] += 1
            neg[rid][1] += int(sc < t)
    tn, nn = sum(v[1] for v in neg.values()), sum(v[0] for v in neg.values())
    tp, npos = sum(v[1] for v in pos.values()), sum(v[0] for v in pos.values())
    spec = sorted(v[1] / v[0] for v in neg.values() if v[0])
    q = statistics.quantiles(spec, n=4) if len(spec) >= 2 else [None, None, None]
    small = [v for v in pos.values() if 5 <= v[0] <= 15]
    worst = min(((r, v) for r, v in pos.items()), key=lambda x: (x[1][1] / x[1][0], -x[1][0]))
    return {"threshold": float(t), "recall": [int(tp), int(npos)],
            "reviews_with_miss": [sum(v[1] < v[0] for v in pos.values()), len(pos)],
            "small_stratum_recall": [sum(v[1] for v in small), sum(v[0] for v in small)],
            "worst_review": {"review_id": worst[0], "retained": worst[1][1], "n_positive": worst[1][0]},
            "spec_pooled": [int(tn), int(nn)], "spec_review_median": statistics.median(spec) if spec else None,
            "spec_review_iqr": [q[0], q[2]], "n_reviews_with_negatives": len(spec)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args(argv)
    from srs.models.crossenc import CrossEncoder
    t = json.loads((a.model / "training_report.json").read_text(encoding="utf-8"))["validation"]["threshold"]
    _, val, _ = split_pairs(read_pairs(a.pairs), a.split)
    enc = CrossEncoder(str(a.model / "final"), local_files_only=True, batch_size=a.batch_size, num_threads=a.threads)
    scores = enc.predict_pairs([(p.criteria, p.record) for p in val])
    with open(a.model / "val_scores.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for p, sc in zip(val, scores):
            fh.write(json.dumps({"review_id": p.review_id, "record_id": p.record.record_id,
                                 "label": p.label, "score": float(sc)}) + "\n")
    out = summarise([(p.review_id, p.label, float(sc)) for p, sc in zip(val, scores)], t)
    (a.model / "val_specificity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

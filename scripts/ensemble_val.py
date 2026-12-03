"""Gate 2 ensemble + Gate 3 borderline-band analysis on the shared validation scores.

Rules (fixed before the second member's scores were seen):
  * ensemble score = mean of member logits (logit of each member's P(relevant));
  * ensemble threshold = largest t with pooled validation recall >= target (same rule as
    each member's training report);
  * comparator "union": keep iff ANY member keeps at its own training-report threshold;
  * Gate 3 band: records with t_low <= score < t go to Gate 3 (default KEEP; exclusion only on
    verbatim abstract + rule quotes) instead of being auto-excluded. For each band floor we
    report the UPPER BOUND of recall (every band record kept) and the band size (Gate 3 load).

Every rate is printed as n of N; worst-case per-review recall and the small-review stratum
(5-15 includes) are reported next to every pooled figure.

  python scripts/ensemble_val.py --member DIR [--member DIR ...] --out ensemble_val.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def logit(p: float) -> float:
    p = min(max(p, 1e-10), 1 - 1e-10)
    return math.log(p / (1 - p))


def load_member(d: Path):
    t = json.loads((d / "training_report.json").read_text(encoding="utf-8"))["validation"]["threshold"]
    rows = {}
    for line in (d / "val_scores.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[(r["review_id"], r["record_id"])] = (r["label"], r["score"])
    return t, rows


def evaluate(items, keep):
    """items: (key, label); keep: key -> bool. Returns n-of-N recall/specificity + worst/small."""
    pos, neg = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for key, label in items:
        k = keep[key]
        if label == 1:
            pos[key[0]][0] += 1
            pos[key[0]][1] += k
        elif label == 0:
            neg[key[0]][0] += 1
            neg[key[0]][1] += not k
    tp, npos = sum(v[1] for v in pos.values()), sum(v[0] for v in pos.values())
    tn, nneg = sum(v[1] for v in neg.values()), sum(v[0] for v in neg.values())
    worst = min(pos.items(), key=lambda kv: (kv[1][1] / kv[1][0], -kv[1][0]))
    small = [v for v in pos.values() if 5 <= v[0] <= 15]
    spec = [v[1] / v[0] for v in neg.values() if v[0]]
    return {"recall": [tp, npos], "spec": [tn, nneg],
            "spec_review_median": statistics.median(spec) if spec else None,
            "reviews_with_miss": [sum(v[1] < v[0] for v in pos.values()), len(pos)],
            "worst_review": [worst[0], worst[1][1], worst[1][0]],
            "small_recall": [sum(v[1] for v in small), sum(v[0] for v in small)],
            "small_reviews_with_miss": [sum(v[1] < v[0] for v in small), len(small)]}


def recall_threshold(scored, target):
    """Largest t such that keeping score >= t retains >= target of positives."""
    pos = sorted((s for s, lab in scored if lab == 1), reverse=True)
    need = math.ceil(target * len(pos))
    return pos[need - 1]


def fmt(name, e):
    r, s = e["recall"], e["spec"]
    return (f"{name}: recall {r[0]}/{r[1]}; spec {s[0]}/{s[1]} = {s[0]/s[1]:.1%} (review median "
            f"{e['spec_review_median']:.1%}); reviews w/ miss {e['reviews_with_miss'][0]}/{e['reviews_with_miss'][1]}; "
            f"worst {e['worst_review'][0]} {e['worst_review'][1]}/{e['worst_review'][2]}; small "
            f"{e['small_recall'][0]}/{e['small_recall'][1]} ({e['small_reviews_with_miss'][0]}/"
            f"{e['small_reviews_with_miss'][1]} small reviews with a miss)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--member", action="append", required=True, type=Path)
    ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--band-floors", default="0.995,0.998,0.999,1.0",
                    help="band floor = threshold giving this pooled recall (1.0 = keep every positive)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    members = {d.parent.name if d.name == "final" else d.name: load_member(d) for d in a.member}
    keys = set.intersection(*(set(rows) for _, rows in members.values()))
    if any(len(rows) != len(keys) for _, rows in members.values()):
        print("REFUSED: members were scored on different validation pairs", file=sys.stderr)
        return 2
    labels = {k: next(iter(members.values()))[1][k][0] for k in keys}
    items = sorted(labels.items())
    out = {"n_pairs": len(keys), "members": {}, "rules": __doc__.split("Every rate")[0].strip()}
    for name, (t, rows) in members.items():
        out["members"][name] = evaluate(items, {k: rows[k][1] >= t for k in keys})
        print(fmt(name, out["members"][name]))
    ens = {k: statistics.fmean(logit(rows[k][1]) for _, rows in members.values()) for k in keys}
    scored = [(ens[k], labels[k]) for k in keys]
    t_e = recall_threshold(scored, a.target)
    out["ensemble"] = {"threshold_logit": t_e, **evaluate(items, {k: ens[k] >= t_e for k in keys})}
    print(fmt("ensemble(mean logit)", out["ensemble"]))
    out["union"] = evaluate(items, {k: any(rows[k][1] >= t for t, rows in members.values()) for k in keys})
    print(fmt("union(any member keeps)", out["union"]))
    out["gate3_band"] = []
    for f in (float(x) for x in a.band_floors.split(",")):
        t_low = recall_threshold(scored, f)
        band = [k for k in keys if t_low <= ens[k] < t_e]
        e = evaluate(items, {k: ens[k] >= t_low for k in keys})
        row = {"floor_recall_target": f, "t_low_logit": t_low, "band_records": [len(band), len(keys)],
               "band_positives": sum(labels[k] == 1 for k in band), "upper_bound_if_gate3_keeps_all": e}
        out["gate3_band"].append(row)
        print(f"  Gate 3 band floor@{f}: {len(band)}/{len(keys)} records to Gate 3 "
              f"({row['band_positives']} of them includes) -> " + fmt("upper bound", e))
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

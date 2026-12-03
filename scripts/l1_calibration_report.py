"""L1 (Gate 1) calibration report on SYNERGY calibration reviews. CALIBRATION ONLY.

  python scripts/l1_calibration_report.py --scores l1_calibration_scores.jsonl --synergy <dir> --out report.json

L1 excludes a record only when: abstract present AND rule verdict NOT_RCT AND P(RCT) < t.
For RCT-only reviews every included record is an RCT by design, so an excluded include is a
real Gate 1 miss. Non-RCT reviews are reported separately as a sanity check.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srs.bench.metrics import clopper_pearson_lower  # noqa: E402
from srs.bench.splits import load_synergy_split  # noqa: E402
from srs.records import Record, read_jsonl  # noqa: E402

GRID = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--synergy", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cal = set(load_synergy_split()["calibration"])
    design = {r["review"]: r["design_class"] for r in csv.DictReader(
        open(ROOT / "protocol" / "synergy_review_designs.csv", encoding="utf-8"))}
    scores = {}
    for line in open(a.scores, encoding="utf-8"):
        s = json.loads(line)
        scores[(s["review_id"], s["record_id"])] = s
    recs = {}
    for name in sorted(cal):
        for r in read_jsonl(Path(a.synergy) / f"{name}.jsonl", Record):
            recs[r.key] = r
    missing = [k for k in recs if k not in scores]
    if missing:
        print(f"REFUSED: {len(missing)} calibration records have no L1 score", file=sys.stderr)
        return 2
    report = {"split": "calibration", "n_records": len(recs), "rule": "exclude iff abstract AND NOT_RCT AND p<t",
              "models": {}}
    for model in ("p_svm", "p_svm_cnn"):
        per_t = {}
        for t in GRID:
            rows = {}
            for k, r in recs.items():
                s = scores[k]
                excl = s["has_abstract"] and s["rule_verdict"] == "NOT_RCT" and s[model] is not None and s[model] < t
                name = k[0].split(":", 1)[1]
                d = rows.setdefault(name, {"design": design[name], "n": 0, "inc": 0, "inc_excluded": 0,
                                           "excluded": 0, "misses": []})
                d["n"] += 1
                d["excluded"] += excl
                if r.label == 1:
                    d["inc"] += 1
                    if excl:
                        d["inc_excluded"] += 1
                        d["misses"].append({"record_id": r.record_id, "title": r.title[:160],
                                            "p": round(s[model], 4)})
            rct = [d for d in rows.values() if d["design"] == "RCT"]
            tp = sum(d["inc"] - d["inc_excluded"] for d in rct)
            pos = sum(d["inc"] for d in rct)
            per_t[str(t)] = {
                "rct_reviews": {"recall": {"x": tp, "n": pos, "lower95": clopper_pearson_lower(tp, pos)},
                                "excluded_fraction": {"x": sum(d["excluded"] for d in rct),
                                                      "n": sum(d["n"] for d in rct)}},
                "per_review": rows}
        report["models"][model] = per_t
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for model, per_t in report["models"].items():
        for t, v in per_t.items():
            r, e = v["rct_reviews"]["recall"], v["rct_reviews"]["excluded_fraction"]
            print(f"{model} t={t}: RCT-review recall {r['x']}/{r['n']} (lb {r['lower95']:.4f}); "
                  f"L1 excludes {e['x']}/{e['n']} = {e['x'] / e['n']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

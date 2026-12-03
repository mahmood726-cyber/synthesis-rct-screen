"""L4 recovery veto: cost vs rescues at the frozen D4 Gate 2 threshold (development measurement).

For each Pairwise70 calibration review, L4 runs on the FULL pool (its secondary-report check is
within-pool). Joined to the D4 scored sample, it reports, for sampled records Gate 2+3 could remove
(logit < t2): how many L4 forces back to HUMAN, by flag (cost, n of N sampled negatives), and how
many includes below t2 it flags (rescues, n of N). No NCT resolution (offline).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gate1_calibrate import cal_reviews, pool_file  # noqa: E402
from srs.layers.l4_recovery import L4Recovery  # noqa: E402
from srs.records import Criteria, Record, read_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--d4-report", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t2 = json.loads(Path(a.d4_report).read_text(encoding="utf-8"))["t2_logit"]
    rows = [json.loads(l) for l in open(a.scores, encoding="utf-8")]
    below = {(r["review_id"], r["record_id"]): r["label"] for r in rows
             if r["logit"] is not None and r["logit"] < t2}
    l4 = L4Recovery()
    crit = Criteria(review_id="x", question="")
    flags = {}
    for rid in cal_reviews(a.split):
        recs = list(read_jsonl(pool_file(Path(a.pools), rid), Record))
        for r, d in zip(recs, l4.decide(recs, crit)):
            if (rid, r.record_id) in below:
                flags[(rid, r.record_id)] = [f for f in d.flags if f != "recovery_flag"]
        print(rid, len(recs), flush=True)
    neg = [k for k, lab in below.items() if lab == 0]
    pos = [k for k, lab in below.items() if lab == 1]
    out = {"t2_logit": t2,
           "negatives_below_t2_forced_human": [sum(bool(flags[k]) for k in neg), len(neg)],
           "negatives_flag_counts": dict(Counter(f for k in neg for f in flags[k])),
           "includes_below_t2_flagged": [sum(bool(flags[k]) for k in pos), len(pos)],
           "includes_below_t2": [{"key": list(k), "flags": flags[k]} for k in pos]}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Gate 3 (L3 quote-checker) on the Gate 2 borderline band of the shared validation set.

Development run, NOT a protocol result. Band = records with t_low <= ensemble score < t, where
t keeps `--target` pooled recall and t_low keeps `--floor` (scripts/ensemble_val.py rules).
Sample (fixed before any Gate 3 output): EVERY positive in the band + `--n-neg` negatives drawn
with `--seed`. Gate 3 can only EXCLUDE on verified verbatim quotes; anything else is KEEP (HUMAN).

Reports, as n of N: band positives kept by Gate 3; band negatives excluded by Gate 3 (with the
sampling fraction, so the full-band projection is explicit); every flag; and per-review results
for small reviews (5-15 includes). Criteria given to the model are the public title-derived
criteria (no Cochrane text), passed as its "verbatim" text, which is weaker than the verbatim
selection criteria Gate 3 sees on Pairwise70 -- the result is a development signal only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ensemble_val import load_member, logit, recall_threshold  # noqa: E402
from srs.records import Criteria, Record  # noqa: E402


def criteria_text(c: Criteria) -> str:
    parts = [("Question", c.question), ("Population", c.population), ("Intervention", c.intervention),
             ("Comparator", c.comparator), ("Outcomes", c.outcomes), ("Study design", c.design)]
    return "\n".join(f"{k}: {v}" for k, v in parts if v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--member", action="append", required=True, type=Path)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--floor", type=float, default=0.998)
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true", help="print the sample, call no model")
    a = ap.parse_args(argv)
    members = [load_member(d) for d in a.member]
    keys = set.intersection(*(set(rows) for _, rows in members))
    ens = {k: sum(logit(rows[k][1]) for _, rows in members) / len(members) for k in keys}
    labels = {k: members[0][1][k][0] for k in keys}
    scored = [(ens[k], labels[k]) for k in keys]
    t, t_low = recall_threshold(scored, a.target), recall_threshold(scored, a.floor)
    band = sorted(k for k in keys if t_low <= ens[k] < t)
    pos = [k for k in band if labels[k] == 1]
    neg_all = [k for k in band if labels[k] == 0]
    neg = sorted(random.Random(a.seed).sample(neg_all, min(a.n_neg, len(neg_all))))
    sample = set(pos) | set(neg)
    print(f"band {len(band)}/{len(keys)} records: {len(pos)} positives (all sampled), "
          f"{len(neg)}/{len(neg_all)} negatives sampled (seed {a.seed})", flush=True)
    recs, crit = {}, {}
    for line in open(a.pairs, encoding="utf-8"):
        p = json.loads(line)
        k = (p["review_id"], p["record"]["record_id"])
        if k in sample:
            recs[k] = Record(**p["record"])
            crit[p["review_id"]] = Criteria(**p["criteria"])
    if len(recs) != len(sample):
        print(f"REFUSED: {len(sample) - len(recs)} sampled records missing from pairs", file=sys.stderr)
        return 2
    if a.dry_run:
        return 0
    from srs.layers.l3_llm import L3LLM
    l3 = L3LLM(verbatim_criteria={rid: criteria_text(c) for rid, c in crit.items()},
               cache_dir=Path(os.environ.get("SRS_L3_CACHE") or Path(os.environ["SRS_DATA"]) / "cache" / "l3_dev"))
    rows = []
    for i, k in enumerate(sorted(sample)):
        d = l3.decide([recs[k]], crit[k[0]])[0]
        rows.append({"review_id": k[0], "record_id": k[1], "label": labels[k], "ens_logit": ens[k],
                     "route": d.route, "flags": list(d.flags), "reason": d.reason})
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(sample)} done", flush=True)
    pk = [r for r in rows if r["label"] == 1]
    nk = [r for r in rows if r["label"] == 0]
    out = {"model": l3.model, "t_logit": t, "t_low_logit": t_low, "band": [len(band), len(keys)],
           "positives_kept": [sum(r["route"] != "EXCLUDE" for r in pk), len(pk)],
           "negatives_excluded": [sum(r["route"] == "EXCLUDE" for r in nk), len(nk)],
           "negatives_sampling": [len(neg), len(neg_all)],
           "flags": dict(Counter(f for r in rows for f in r["flags"])), "rows": rows}
    per = defaultdict(lambda: [0, 0])
    for k in keys:
        if labels[k] == 1:
            per[k[0]][0] += 1
    small = {rid for rid, v in per.items() if 5 <= v[0] <= 15}
    out["small_review_band_positives"] = {rid: [sum(r["route"] != "EXCLUDE" for r in pk if r["review_id"] == rid),
                                                sum(r["review_id"] == rid for r in pk)]
                                          for rid in sorted(small) if any(r["review_id"] == rid for r in pk)}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

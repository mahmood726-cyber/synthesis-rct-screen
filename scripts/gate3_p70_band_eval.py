"""Gate 3 (L3 quote-checker) on the D4 Gate 2 band, Pairwise70 calibration, verbatim criteria.

Pre-declared in reports/dev_results.md at 47fa7bd (before D4 output existed):
  band   : f2 <= ensemble logit < t2 on the D4 scored sample (g2_p70_cal_scores.jsonl)
  sample : every band include + up to 150 band negatives, seed 20261204,
           random.Random(seed).sample over sorted (review_id, record_id) keys
  input  : criteria_verbatim.jsonl (local only), qwen3:4b via OLLAMA_HOST
  report : includes kept (per review, small stratum), negatives excluded n of N sampled with
           the band projection, every flag, every exclusion of an include quoted.
Resumable: rows already in --out-rows are skipped. Gate 3 only EXCLUDES on verified verbatim quotes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gate1_calibrate import pool_file  # noqa: E402
from srs.records import Criteria, Record, read_jsonl  # noqa: E402

SEED, N_NEG = 20261204, 150


def select(rows, t2, f2, seed=SEED, n_neg=N_NEG):
    band = [r for r in rows if r["logit"] is not None and f2 <= r["logit"] < t2]
    pos = sorted((r["review_id"], r["record_id"]) for r in band if r["label"] == 1)
    neg_all = sorted((r["review_id"], r["record_id"]) for r in band if r["label"] == 0)
    neg = sorted(random.Random(seed).sample(neg_all, min(n_neg, len(neg_all))))
    return pos, neg, neg_all


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--d4-report", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--verbatim", required=True)
    ap.add_argument("--out-rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    d4 = json.loads(Path(a.d4_report).read_text(encoding="utf-8"))
    if d4.get("status") != "chosen" or d4.get("exclude_seen"):
        print("REFUSED: needs the all-reviews D4 report with a chosen threshold", file=sys.stderr)
        return 2
    t2, f2 = d4["t2_logit"], d4["f2_logit"]
    rows = [json.loads(l) for l in open(a.scores, encoding="utf-8")]
    logits = {(r["review_id"], r["record_id"]): r["logit"] for r in rows}
    pos, neg, neg_all = select(rows, t2, f2)
    sample = pos + neg
    print(f"band t2={t2} f2={f2}: {len(pos)} includes (all), {len(neg)}/{len(neg_all)} negatives "
          f"(seed {SEED})", flush=True)
    from srs.layers.l3_llm import L3LLM, load_verbatim_criteria
    verb = load_verbatim_criteria(a.verbatim)
    missing = sorted({k[0] for k in sample} - set(verb))
    if missing:
        print(f"REFUSED: no verbatim criteria for {missing}", file=sys.stderr)
        return 2
    crit = {c.review_id: c for c in read_jsonl(a.criteria, Criteria)}
    recs = {}
    for rid in sorted({k[0] for k in sample}):
        for r in read_jsonl(pool_file(Path(a.pools), rid), Record):
            if (rid, r.record_id) in set(sample):
                recs[(rid, r.record_id)] = r
    if len(recs) != len(sample):
        print(f"REFUSED: {len(sample) - len(recs)} sampled records missing from pools", file=sys.stderr)
        return 2
    if a.dry_run:
        print(json.dumps({"includes": pos, "n_neg": len(neg)}))
        return 0
    done = {}
    if Path(a.out_rows).exists():
        for l in open(a.out_rows, encoding="utf-8"):
            d = json.loads(l)
            done[(d["review_id"], d["record_id"])] = d
    l3 = L3LLM(verbatim_criteria=verb, cache_dir=Path(os.environ.get("SRS_L3_CACHE") or Path(os.environ["SRS_DATA"]) / "cache" / "l3_p70"))
    with open(a.out_rows, "a", encoding="utf-8") as fh:
        for i, k in enumerate(sample):
            if k in done:
                continue
            d = l3.decide([recs[k]], crit[k[0]])[0]
            row = {"review_id": k[0], "record_id": k[1], "label": recs[k].label, "ens_logit": logits[k],
                   "route": d.route, "flags": list(d.flags), "reason": d.reason}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done[k] = row
            print(f"{i + 1}/{len(sample)} {k[0]} label={row['label']} route={row['route']}", flush=True)
    res = [done[k] for k in sample]
    pk = [r for r in res if r["label"] == 1]
    nk = [r for r in res if r["label"] == 0]
    n_excl = sum(r["route"] == "EXCLUDE" for r in nk)
    out = {"t2_logit": t2, "f2_logit": f2, "model": l3.model,
           "includes_kept": [sum(r["route"] != "EXCLUDE" for r in pk), len(pk)],
           "includes_per_review": {rid: [sum(r["route"] != "EXCLUDE" for r in pk if r["review_id"] == rid),
                                         sum(r["review_id"] == rid for r in pk)]
                                   for rid in sorted({r["review_id"] for r in pk})},
           "negatives_excluded": [n_excl, len(nk)],
           "band_negatives": len(neg_all),
           "band_projection_excluded": round(n_excl / len(nk) * len(neg_all)) if nk else None,
           "flags": dict(Counter(f for r in res for f in r["flags"])),
           "routes": dict(Counter(r["route"] for r in res)),
           "include_exclusions": [r for r in pk if r["route"] == "EXCLUDE"],
           "negative_exclusion_reasons": [r["reason"] for r in nk if r["route"] == "EXCLUDE"]}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "negative_exclusion_reasons"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

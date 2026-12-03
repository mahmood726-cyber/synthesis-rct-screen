"""DEVIATIONS.md D4: recalibrate the Gate 2 ensemble threshold on Pairwise70 calibration pools.

  score : every labelled include + a seeded sample of <= N_NEG labelled non-includes per
          calibration review, scored by the frozen mean-logit ensemble. Resumable: reviews
          already in --scores are skipped. Records without an abstract are NOT scored: Gate 2
          routes them HUMAN, so they are counted as kept and can never be a Gate 2 miss.
  report: apply the D4 rule (fixed in DEVIATIONS.md before any scoring) and write t2/f2.

  python scripts/gate2_p70_calibrate.py score  --l2-config l2_ensemble.json --pools <p70_cal>/pools \
      --split protocol/splits_p70.json --scores g2_p70_cal_scores.jsonl
  python scripts/gate2_p70_calibrate.py report --pools ... --split ... --scores ... \
      --landmarks <p70>/landmarks.json --out g2_p70_cal_report.json [--exclude-seen]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gate1_calibrate import cal_reviews, pool_file  # noqa: E402
from srs.records import Criteria, Record, read_jsonl  # noqa: E402

SEED = 20261203
N_NEG = 100
GRID = [round(-8.0 + 0.05 * i, 2) for i in range(241)]          # -8.00 .. +4.00
RECALL_TARGET, WORST_REVIEW_MIN, FLOOR_MARGIN = 0.995, 0.95, 0.50
SEEN = {"p70:" + i for i in ("CD008858", "CD009609", "CD015520", "CD015524", "CD015584",
                             "CD015462", "CD015003", "CD003477")}


def has_abstract(r: Record) -> bool:
    return isinstance(r.abstract, str) and bool(r.abstract.strip())


def sample_review(records, index):
    """All labelled includes + seeded sample of labelled non-includes (D4)."""
    pos = [r for r in records if r.label == 1]
    neg = sorted((r for r in records if r.label == 0), key=lambda r: r.record_id)
    k = min(N_NEG, len(neg))
    return pos, random.Random(SEED + index).sample(neg, k), len(neg)


def score(a) -> int:
    if not (a.l2_config and a.criteria):
        print("REFUSED: score needs --l2-config and --criteria", file=sys.stderr)
        return 2
    from srs.pipeline import load_l2_config
    layer = load_l2_config(a.l2_config)[0]()
    crit = {c.review_id: c for c in read_jsonl(a.criteria, Criteria)}
    done = set()
    if Path(a.scores).exists():
        done = {json.loads(l)["review_id"] for l in open(a.scores, encoding="utf-8")}
    reviews = cal_reviews(a.split)
    with open(a.scores, "a", encoding="utf-8") as out:
        for i, rid in enumerate(reviews):
            if rid in done:
                continue
            pos, neg, n_neg = sample_review(list(read_jsonl(pool_file(Path(a.pools), rid), Record)), i)
            batch = [r for r in pos + neg if has_abstract(r)]
            scores = layer.score(crit[rid], batch) if batch else []
            sc = {r.record_id: float(s) for r, s in zip(batch, scores)}
            for r in pos + neg:
                p = sc.get(r.record_id)
                out.write(json.dumps({"review_id": rid, "record_id": r.record_id, "pmid": r.pmid,
                                      "label": r.label, "n_neg_population": n_neg,
                                      "logit": None if p is None else math.log(max(p, 1e-12) / max(1 - p, 1e-12))})
                          + "\n")
            out.flush()
            print(f"{i + 1}/{len(reviews)} {rid}: {len(pos)} pos, {len(neg)}/{n_neg} neg", flush=True)
    return 0


def evaluate(rows, t, landmarks):
    """rows: scored dicts. logit None (no abstract) = kept. Returns n-of-N metrics at t."""
    per = {}
    for r in rows:
        d = per.setdefault(r["review_id"], {"pos": 0, "kept": 0, "neg": 0, "excl": 0, "neg_pop": r["n_neg_population"]})
        kept = r["logit"] is None or r["logit"] >= t
        if r["label"] == 1:
            d["pos"] += 1
            d["kept"] += kept
        else:
            d["neg"] += 1
            d["excl"] += not kept
    lm_miss = sorted(r["review_id"] for r in rows if r["label"] == 1 and r["logit"] is not None
                     and r["logit"] < t and landmarks.get(r["review_id"]) and landmarks[r["review_id"]] == r["pmid"])
    with_pos = {k: v for k, v in per.items() if v["pos"]}
    worst = min(with_pos.items(), key=lambda kv: (kv[1]["kept"] / kv[1]["pos"], -kv[1]["pos"]))
    small = [v for v in with_pos.values() if 5 <= v["pos"] <= 15]
    tp, npos = sum(v["kept"] for v in per.values()), sum(v["pos"] for v in per.values())
    return {"recall": [tp, npos], "worst_review": [worst[0], worst[1]["kept"], worst[1]["pos"]],
            "worst_review_recall": worst[1]["kept"] / worst[1]["pos"],
            "reviews_with_miss": [sum(v["kept"] < v["pos"] for v in with_pos.values()), len(with_pos)],
            "small_recall": [sum(v["kept"] for v in small), sum(v["pos"] for v in small)],
            "small_reviews_with_miss": [sum(v["kept"] < v["pos"] for v in small), len(small)],
            "spec_sampled": [sum(v["excl"] for v in per.values()), sum(v["neg"] for v in per.values())],
            "landmark_misses": lm_miss}


def choose(rows, landmarks):
    chosen = None
    for t in GRID:
        e = evaluate(rows, t, landmarks)
        tp, n = e["recall"]
        if n and tp / n >= RECALL_TARGET and e["worst_review_recall"] >= WORST_REVIEW_MIN and not e["landmark_misses"]:
            chosen = t
    return chosen


def report(a) -> int:
    rows = [json.loads(l) for l in open(a.scores, encoding="utf-8")]
    reviews = set(cal_reviews(a.split))
    got = {r["review_id"] for r in rows}
    if got != reviews:
        print(f"REFUSED: scores cover {len(got)} of {len(reviews)} calibration reviews", file=sys.stderr)
        return 2
    if a.exclude_seen:
        rows = [r for r in rows if r["review_id"] not in SEEN]
    lm = json.loads(Path(a.landmarks).read_text(encoding="utf-8")) if a.landmarks else {}
    t2 = choose(rows, lm)
    out = {"rule": "D4", "exclude_seen": a.exclude_seen, "n_reviews": len({r["review_id"] for r in rows}),
           "seed": SEED, "n_neg_per_review": N_NEG, "t2_logit": t2}
    if t2 is None:
        out["status"] = "no threshold qualifies: Gate 2 keeps the Chan threshold"
    else:
        pos_logits = [r["logit"] for r in rows if r["label"] == 1 and r["logit"] is not None]
        f2 = round(min(t2, min(pos_logits)) - FLOOR_MARGIN, 4)
        out.update({"f2_logit": f2, "at_t2": evaluate(rows, t2, lm), "at_f2": evaluate(rows, f2, lm),
                    "status": "chosen"})
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--l2-config")
    ap.add_argument("--criteria")
    ap.add_argument("--pools", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--landmarks")
    ap.add_argument("--out")
    ap.add_argument("--exclude-seen", action="store_true")
    a = ap.parse_args(argv)
    return score(a) if a.cmd == "score" else report(a)


if __name__ == "__main__":
    sys.exit(main())

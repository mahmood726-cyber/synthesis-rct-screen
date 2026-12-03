"""Gate 1 (L1 RCT filter) calibration on Pairwise70 CALIBRATION reviews only.

  python scripts/gate1_calibrate.py score  --pools <p70>/pools --split protocol/splits_p70.json \
         --weights <robotsearch/data/rct> --out l1_p70_cal_scores.jsonl
  python scripts/gate1_calibrate.py report --pools <p70>/pools --split protocol/splits_p70.json \
         --scores l1_p70_cal_scores.jsonl --landmarks <p70>/landmarks.json --out gate1_p70_cal.json

L1 excludes a record iff: abstract present AND rule verdict NOT_RCT AND P(RCT) < t.
Positives are Pairwise70 pooled trials. They are NOT RCTs by construction (DEVIATIONS D3):
with --designs, reviews whose criteria admit non-randomised designs are out of Gate 1 scope.
Threshold rule v2 (DEVIATIONS D3, fixed before any unfiltered-pool score existed):
  Gate 1 applies only to searches WITHOUT an RCT filter; RCT-filtered pools -> not applicable.
  The LARGEST t on the grid satisfying ALL of:
    pooled recall >= 0.995; every in-scope review's recall >= 0.95 (so a review with < 20
    includes may lose none); zero landmark misses; records removed >= 5% of in-scope records.
  No t qualifies -> chosen_threshold null = Gate 1 OFF (exclude nothing).
Refuses any split other than "calibration".
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srs.bench.metrics import clopper_pearson_lower  # noqa: E402
from srs.layers.l1_rct import apply_rules  # noqa: E402
from srs.records import Record, read_jsonl  # noqa: E402

GRID = [round(0.30 + 0.025 * i, 3) for i in range(17)]          # 0.30 .. 0.70
RECALL_TARGET = 0.995
WORST_REVIEW_MIN = 0.95
MIN_REMOVED_FRACTION = 0.05


def pool_file(pools: Path, rid: str) -> Path:
    for name in (f"{rid}.jsonl", f"{rid.replace(':', '%3A')}.jsonl"):
        if (pools / name).exists():
            return pools / name
    raise FileNotFoundError(f"no pool for {rid}")


def cal_reviews(split_path) -> list:
    sp = json.loads(Path(split_path).read_text(encoding="utf-8"))
    return sorted(sp["calibration"])


def score(a) -> int:
    from srs.layers.robotsearch_port import RobotSearchRCT
    model = RobotSearchRCT(a.weights, filter_class="svm_cnn")
    n = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for rid in cal_reviews(a.split):
            recs = [replace(r, label=None) for r in read_jsonl(pool_file(Path(a.pools), rid), Record)]
            for i in range(0, len(recs), 500):
                chunk = recs[i:i + 500]
                probs = model.predict_proba(chunk)
                for r, p in zip(chunk, probs):
                    fh.write(json.dumps({"review_id": r.review_id, "record_id": r.record_id,
                                         "has_abstract": r.abstract is not None,
                                         "rule_verdict": apply_rules(r).verdict, "p_svm_cnn": p}) + "\n")
                n += len(chunk)
            print(f"{rid}: {len(recs)} scored (total {n})", flush=True)
    return 0


def report(a) -> int:
    sc = {}
    for line in open(a.scores, encoding="utf-8"):
        s = json.loads(line)
        sc[(s["review_id"], s["record_id"])] = s
    lm = json.loads(Path(a.landmarks).read_text(encoding="utf-8")) if a.landmarks else {}
    recs = {}
    scope, out_of_scope = cal_reviews(a.split), []
    if a.designs:
        # DEVIATIONS.md D3: Gate 1 is scored only on reviews whose criteria do not admit
        # non-randomised designs (classified from criteria text alone, never from L1 scores).
        from srs.p70.design import IN_GATE1_SCOPE
        des = json.loads(Path(a.designs).read_text(encoding="utf-8"))["reviews"]
        unclassified = [r for r in scope if r not in des]
        if unclassified:
            print(f"REFUSED: {len(unclassified)} calibration reviews have no design class", file=sys.stderr)
            return 2
        out_of_scope = [r for r in scope if des[r]["design"] not in IN_GATE1_SCOPE]
        scope = [r for r in scope if des[r]["design"] in IN_GATE1_SCOPE]
    for rid in scope:
        for r in read_jsonl(pool_file(Path(a.pools), rid), Record):
            recs[r.key] = r
    man = json.loads((Path(a.pools) / "manifest.json").read_text(encoding="utf-8"))["reviews"]
    # A pool built before rct_filter was recorded used the RCT-filtered query.
    filtered = any(man.get(rid, {}).get("rct_filter", True) for rid in scope)
    missing = [k for k in recs if k not in sc]
    if missing:
        print(f"REFUSED: {len(missing)} calibration records lack an L1 score", file=sys.stderr)
        return 2
    out = {"split": "calibration", "n_reviews": len({k[0] for k in recs}), "n_records": len(recs),
           "n_positive": sum(1 for r in recs.values() if r.label == 1),
           "n_label_null_excluded_from_recall": sum(1 for r in recs.values() if r.label is None),
           "rule": "exclude iff abstract AND NOT_RCT AND p<t",
           "threshold_rule": (f"v2 (D3): largest t with pooled recall >= {RECALL_TARGET}, every review recall >= "
                              f"{WORST_REVIEW_MIN}, 0 landmark misses, removed >= {MIN_REMOVED_FRACTION:.0%} of records; "
                              "RCT-filtered pools -> not applicable"),
           "pools_rct_filtered": filtered,
           "design_scope": {"designs_file": a.designs, "out_of_scope_reviews": out_of_scope},
           "grid": {}}
    chosen = None
    for t in GRID:
        per, tp, pos, excl, lm_miss = {}, 0, 0, 0, []
        for k, r in recs.items():
            s = sc[k]
            x = s["has_abstract"] and s["rule_verdict"] == "NOT_RCT" and s["p_svm_cnn"] is not None and s["p_svm_cnn"] < t
            excl += x
            d = per.setdefault(k[0], {"pos": 0, "miss": 0, "n": 0, "excl": 0})
            d["n"] += 1
            d["excl"] += x
            if r.label == 1:
                pos += 1
                d["pos"] += 1
                d["miss"] += x
                tp += not x
                if x and lm.get(k[0]) and lm[k[0]] == r.pmid:
                    lm_miss.append(k[0])
        worst = min((d for d in per.items() if d[1]["pos"]), key=lambda kv: (kv[1]["pos"] - kv[1]["miss"]) / kv[1]["pos"])
        row = {"recall": {"x": tp, "n": pos, "lower95": clopper_pearson_lower(tp, pos)},
               "excluded": {"x": excl, "n": len(recs)},
               "worst_review": {"review_id": worst[0], "misses": worst[1]["miss"], "n_included": worst[1]["pos"]},
               "reviews_with_any_miss": sum(1 for d in per.values() if d["miss"]),
               "landmark_misses": sorted(lm_miss)}
        out["grid"][str(t)] = row
        worst_rec = min((d["pos"] - d["miss"]) / d["pos"] for d in per.values() if d["pos"])
        row["worst_review_recall"] = worst_rec
        row["qualifies"] = bool(pos and tp / pos >= RECALL_TARGET and worst_rec >= WORST_REVIEW_MIN and not lm_miss
                                and excl >= MIN_REMOVED_FRACTION * len(recs))
        if row["qualifies"] and not filtered:
            chosen = t
        print(f"t={t}: recall {tp}/{pos} (lb {row['recall']['lower95']:.4f}) excluded {excl}/{len(recs)} "
              f"worst {worst[0]} {worst[1]['miss']}/{worst[1]['pos']} landmark_misses {len(lm_miss)}")
    out["chosen_threshold"] = chosen
    out["gate1_status"] = ("not_applicable: pools are RCT-filtered (D3)" if filtered else
                           "off: no threshold satisfies rule v2" if chosen is None else "on")
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("CHOSEN", chosen, "|", out["gate1_status"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--pools", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--scores")
    ap.add_argument("--landmarks")
    ap.add_argument("--designs", help="protocol/p70_review_designs.json (D3 scope)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return score(a) if a.cmd == "score" else report(a)


if __name__ == "__main__":
    sys.exit(main())

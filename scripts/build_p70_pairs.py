"""DEVIATIONS D5: build Gate 2 fine-tuning pairs from Pairwise70 TRAIN-split pools.

  python scripts/build_p70_pairs.py --pools <p70_train>/pools --criteria <p70>/criteria.jsonl \
      --links <p70>/links.jsonl --split protocol/splits_p70.json \
      --cal-pools <p70_cal>/pools --out <SRS_DATA>/processed/pairs_p70

Rules fixed in DEVIATIONS D5 (declared at c37a420, before this file existed):
  per review: every include with an abstract (<= MAX_POS, seeded sample), and
  max(MIN_NEG, NEG_RATIO * n_pos) non-includes with an abstract (seeded sample);
  reviews with 0 includes-with-abstract are dropped; VAL_REVIEWS train reviews (seeded)
  are held out as training validation (loss monitoring only, never a threshold).
  Leakage: drop any record whose PMID is linked (any confidence) to a calibration or test
  review, or appears in any calibration pool.
Criteria are the title-derived `criteria.jsonl` only; refuses Cochrane text markers.
Refuses if any non-train review is present in the pools it is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gate1_calibrate import pool_file  # noqa: E402
from srs.records import Criteria, Record, read_jsonl  # noqa: E402

SEED, MAX_POS, NEG_RATIO, MIN_NEG, VAL_REVIEWS = 20261205, 40, 3, 20, 30
FORBIDDEN_MARKERS = ("Selection criteria:", "Background:", "OBJECTIVES", "SELECTION CRITERIA")


def has_abstract(r: Record) -> bool:
    return isinstance(r.abstract, str) and bool(r.abstract.strip())


def leak_pmids(links_path, split, cal_pools: Path | None) -> set:
    held = set(split["calibration"]) | set(split["test"])
    out = set()
    with open(links_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row["review_id"] in held and row.get("pmid"):
                    out.add(str(row["pmid"]))
    if cal_pools is not None:
        for rid in split["calibration"]:
            with open(pool_file(cal_pools, rid), encoding="utf-8") as fh:
                for line in fh:
                    p = json.loads(line).get("pmid")
                    if p:
                        out.add(str(p))
    return out


def review_pairs(records, index, leak):
    """Returns (pos, neg, dropped_leak) for one review, deterministic per (SEED, index)."""
    rng = random.Random(SEED + index)
    clean = [r for r in records if not (r.pmid and str(r.pmid) in leak)]
    dropped = len(records) - len(clean)
    pos = sorted((r for r in clean if r.label == 1 and has_abstract(r)), key=lambda r: r.record_id)
    neg = sorted((r for r in clean if r.label == 0 and has_abstract(r)), key=lambda r: r.record_id)
    if len(pos) > MAX_POS:
        pos = sorted(rng.sample(pos, MAX_POS), key=lambda r: r.record_id)
    k = min(len(neg), max(MIN_NEG, NEG_RATIO * len(pos)))
    neg = sorted(rng.sample(neg, k), key=lambda r: r.record_id)
    return pos, neg, dropped


def build(pools: Path, criteria_path, links_path, split, cal_pools, out: Path) -> dict:
    train = sorted(split["train"])
    other = set(split["calibration"]) | set(split["test"])
    if other & set(train):
        raise SystemExit("REFUSED: train overlaps calibration/test")
    crit = {c.review_id: c for c in read_jsonl(criteria_path, Criteria)}
    leak = leak_pmids(links_path, split, cal_pools)
    present = []
    for rid in train:
        try:
            pool_file(pools, rid)
            present.append(rid)
        except FileNotFoundError:
            pass
    for f in pools.glob("*.jsonl"):
        rid = f.stem.replace("%3A", ":")
        if rid in other:
            raise SystemExit(f"REFUSED: non-train review {rid} in --pools")
    counts = {"train_reviews": len(train), "pools_present": len(present), "leak_pmids": len(leak),
              "dropped_leak": 0, "dropped_no_include": [], "pos": 0, "neg": 0}
    kept = []
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i, rid in enumerate(train):
            if rid not in present:
                continue
            c = crit[rid]
            blob = json.dumps(asdict(c))
            if any(m in blob for m in FORBIDDEN_MARKERS):
                raise SystemExit(f"REFUSED: Cochrane text marker in criteria for {rid}")
            pos, neg, dropped = review_pairs(list(read_jsonl(pool_file(pools, rid), Record)), i, leak)
            counts["dropped_leak"] += dropped
            if not pos or not neg:
                counts["dropped_no_include"].append(rid)
                continue
            kept.append(rid)
            for r in pos + neg:
                fh.write(json.dumps({"review_id": rid, "criteria": asdict(c), "record": asdict(r),
                                     "label": int(r.label)}) + "\n")
            counts["pos"] += len(pos)
            counts["neg"] += len(neg)
    val = sorted(random.Random(SEED).sample(kept, min(VAL_REVIEWS, len(kept) // 5)))
    sp = {"train": sorted(set(kept) - set(val)), "validation": val,
          "calibration": sorted(split["calibration"]), "test": sorted(split["test"])}
    (out / "split.json").write_text(json.dumps(sp, indent=1), encoding="utf-8")
    sha = hashlib.sha256((out / "pairs.jsonl").read_bytes()).hexdigest()
    manifest = {"rule": "DEVIATIONS D5", "seed": SEED, "max_pos": MAX_POS, "neg_ratio": NEG_RATIO,
                "min_neg": MIN_NEG, "val_reviews": len(val), "counts": counts,
                "reviews_kept": len(kept), "pairs_sha256": sha}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--links", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cal-pools", type=Path, required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    m = build(a.pools, a.criteria, a.links, split, a.cal_pools, a.out)
    print(json.dumps({k: v for k, v in m.items() if k != "counts"} | {"counts": {k: (len(v) if isinstance(v, list) else v) for k, v in m["counts"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

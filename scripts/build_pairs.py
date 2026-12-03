"""Build cross-encoder training pairs from canonical JSONL (e.g. the Chan corpus).

  python scripts/build_pairs.py --records-train R_train.jsonl --records-val R_val.jsonl \
      --criteria criteria.jsonl --out-dir DIR --train-reviews 1500 --val-reviews 200 --seed 20261201

Review-level, reproducible sampling (sha256 of seed + review_id orders reviews):
  * per review: all positives up to --max-pos, and at most --neg-ratio x that many negatives
  * records without an abstract are skipped (counted)
Writes pairs.jsonl, split.json and manifest.json (every count, so nothing is dropped silently).
LOCAL ONLY when the criteria contain Cochrane text (Chan criteria do): never upload these pairs
to a cloud service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.records import Criteria, Record, read_jsonl  # noqa: E402


def _rank(seed: int, rid: str) -> str:
    return hashlib.sha256(f"{seed}:{rid}".encode()).hexdigest()


def sample(records_path, n_reviews, crit, args, counts, tag):
    by = defaultdict(list)
    for r in read_jsonl(records_path, Record):
        by[r.review_id].append(r)
    revs = sorted((rid for rid in by if rid in crit), key=lambda rid: _rank(args.seed, rid))
    counts[f"{tag}_reviews_available"] = len(by)
    counts[f"{tag}_reviews_without_criteria"] = sum(1 for rid in by if rid not in crit)
    chosen, pairs = [], []
    for rid in revs:
        if len(chosen) >= n_reviews:
            break
        rs = [r for r in by[rid] if r.abstract is not None]
        counts[f"{tag}_skipped_no_abstract"] += len(by[rid]) - len(rs)
        pos = [r for r in rs if r.label == 1]
        neg = [r for r in rs if r.label == 0]
        if not pos or (tag == "train" and not neg):
            counts[f"{tag}_reviews_skipped_one_class"] += 1
            continue
        rng = random.Random(_rank(args.seed, rid))
        if tag == "train":
            rng.shuffle(pos)
            pos = pos[:args.max_pos]
            rng.shuffle(neg)
            neg = neg[:int(args.neg_ratio * len(pos))]
        chosen.append(rid)
        for r in pos + neg:
            pairs.append({"review_id": rid, "criteria": asdict(crit[rid]), "record": asdict(r), "label": r.label})
        counts[f"{tag}_pos"] += len(pos)
        counts[f"{tag}_neg"] += len(neg)
    counts[f"{tag}_reviews"] = len(chosen)
    return chosen, pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records-train", required=True)
    ap.add_argument("--records-val", required=True)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-reviews", type=int, default=1500)
    ap.add_argument("--val-reviews", type=int, default=200)
    ap.add_argument("--max-pos", type=int, default=20)
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args(argv)
    crit = {c.review_id: c for c in read_jsonl(a.criteria, Criteria)}
    counts = defaultdict(int)
    tr, tr_pairs = sample(a.records_train, a.train_reviews, crit, a, counts, "train")
    va, va_pairs = sample(a.records_val, a.val_reviews, crit, a, counts, "val")
    if set(tr) & set(va):
        print("REFUSED: a review appears in both train and validation", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for p in tr_pairs + va_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    (out / "split.json").write_text(json.dumps({"train": tr, "validation": va}, indent=1), encoding="utf-8")
    man = {"args": vars(a), "counts": dict(counts), "n_pairs": len(tr_pairs) + len(va_pairs)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

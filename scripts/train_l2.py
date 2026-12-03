"""Train L2 (PICO pair classifier) on the train split, select C on validation.

  python scripts/train_l2.py --corpus <SRS_DATA>/processed/chan --kind tfidf \
      --out <SRS_DATA>/models/l2 [--max-train-reviews 3000] [--Cs 0.1 1 10]

Uses records_<split>.clean.jsonl (leakage-filtered); refuses unfiltered files
unless --allow-unfiltered. Never reads SYNERGY. Writes <out>/l2_<kind>.joblib and
<out>/l2_<kind>_report.json (validation metrics, n of N, model sha256).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.layers.l2_pico import EmbedPairFeatures, PicoModel, TfidfPairFeatures, criteria_texts, record_text  # noqa: E402
from srs.layers.l2_train import group_by_review, train_select  # noqa: E402
from srs.records import Criteria, Record, read_jsonl  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(path: Path, max_reviews: int, seed: int) -> dict:
    ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            ids.add(json.loads(line)["review_id"])
    ids = sorted(ids)
    if max_reviews and len(ids) > max_reviews:
        random.Random(seed).shuffle(ids)
        ids = ids[:max_reviews]
    keep = set(ids)
    return group_by_review(r for r in read_jsonl(path, Record) if r.review_id in keep)


def embed_all(feat: EmbedPairFeatures, crit: dict, by_review: dict) -> dict:
    enc = feat.encoder()
    out = {}
    rids = [r for r in sorted(by_review) if r in crit]
    texts, spans = [], []
    for rid in rids:
        s = len(texts)
        texts.extend(record_text(r) for r in by_review[rid])
        spans.append((rid, s, len(texts)))
    t0 = time.time()
    V = np.zeros((len(texts), 0), dtype=np.float32)
    chunks = []
    for i in range(0, len(texts), 20000):
        chunks.append(enc(texts[i:i + 20000]).astype(np.float32))
        log(f"embedded {min(i + 20000, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)")
    V = np.vstack(chunks) if chunks else V
    ct = [criteria_texts(crit[rid]) for rid in rids]
    U = enc([x for c in ct for x in (c["all"], c["question"] or c["all"], c["other"] or c["all"])]).astype(np.float32)
    for j, (rid, s, e) in enumerate(spans):
        out[rid] = (U[3 * j:3 * j + 3], V[s:e])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--kind", choices=("tfidf", "embed"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--Cs", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--max-train-reviews", type=int, default=0)
    ap.add_argument("--max-val-reviews", type=int, default=0)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--allow-unfiltered", action="store_true")
    a = ap.parse_args(argv)
    corpus, out = Path(a.corpus), Path(a.out)
    files = {}
    for s in ("train", "validation"):
        p = corpus / f"records_{s}.clean.jsonl"
        if not p.exists():
            if not a.allow_unfiltered:
                raise SystemExit(f"{p} missing: run scripts/filter_leakage.py first")
            p = corpus / f"records_{s}.jsonl"
        files[s] = p
    crit = {c.review_id: c for c in read_jsonl(corpus / "criteria.jsonl", Criteria)}
    log("criteria", len(crit))
    train = load(files["train"], a.max_train_reviews, a.seed)
    val = load(files["validation"], a.max_val_reviews, a.seed)
    log("train reviews", len(train), "records", sum(map(len, train.values())),
        "| val reviews", len(val), "records", sum(map(len, val.values())))
    final_val = {}
    st = corpus / "stages.jsonl"
    if st.exists():
        with open(st, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                if o["review_id"] in val:
                    final_val[(o["review_id"], o["record_id"])] = o["final_included"]
    emb_tr = emb_va = None
    if a.kind == "tfidf":
        make = lambda C: PicoModel(TfidfPairFeatures(max_features=a.max_features), C=C)  # noqa: E731
    else:
        feat = EmbedPairFeatures(model_name=a.embed_model, max_seq_length=a.max_seq_length)
        make = lambda C: PicoModel(feat, C=C)  # noqa: E731
        emb_tr = embed_all(feat, crit, train)
        emb_va = embed_all(feat, crit, val)
    t0 = time.time()
    m, rep = train_select(make, a.Cs, crit, train, val, emb_train=emb_tr, emb_val=emb_va,
                          final_val=final_val or None, log=log)
    m.meta["version"] = f"{a.kind}-{time.strftime('%Y%m%d')}-C{rep['selected_C']:g}"
    m.meta.update({"kind": a.kind, "train_file": str(files["train"]), "val_file": str(files["validation"]),
                   "max_train_reviews": a.max_train_reviews, "max_val_reviews": a.max_val_reviews,
                   "max_seq_length": a.max_seq_length if a.kind == "embed" else None, "embed_model": a.embed_model if a.kind == "embed" else None,
                   "label": "passed title/abstract screening (Chan 1.0 or 0.5)", "seed": a.seed,
                   "fit_seconds": round(time.time() - t0)})
    sha = m.save(out / f"l2_{a.kind}.joblib")
    report = {"model_sha256": sha, "meta": m.meta, "selection": rep}
    (out / f"l2_{a.kind}_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log("saved", out / f"l2_{a.kind}.joblib", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())

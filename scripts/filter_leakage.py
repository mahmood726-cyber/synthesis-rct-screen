"""Drop training-corpus records that leak SYNERGY (see srs/bench/leakage.py).

  python scripts/filter_leakage.py --synergy <SRS_DATA>/processed/synergy \
      --corpus <SRS_DATA>/processed/chan [--stages <corpus>/stages.jsonl]

Reads records_{train,validation,internal_test}.jsonl in --corpus, writes
records_<split>.clean.jsonl next to them and leakage_report.json. Streams
(two passes per file) so a 500k-record corpus fits in a few GB.
Fails closed: no SYNERGY files -> exit 2, nothing written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.bench.leakage import SynergyIndex  # noqa: E402
from srs.bench.splits import synergy_split  # noqa: E402
from srs.records import Record, read_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synergy", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--stages", default=None)
    a = ap.parse_args(argv)
    files = sorted(p for p in Path(a.synergy).glob("*.jsonl"))
    if not files:
        print(f"no SYNERGY jsonl in {a.synergy}; refusing to write an unfiltered corpus", file=sys.stderr)
        return 2
    names = [p.stem for p in files]
    sp = synergy_split(names)

    def syn():
        for p in files:
            yield from read_jsonl(p, Record)
    idx = SynergyIndex(syn(), sp["calibration"], sp["test"])
    corpus = Path(a.corpus)
    final = {}
    stages = Path(a.stages) if a.stages else corpus / "stages.jsonl"
    if stages.exists():
        with open(stages, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                if o.get("final_included") == 1:
                    final[(o["review_id"], o["record_id"])] = 1
    report = {"synergy_reviews": len(names), "synergy_records": idx.n_records,
              "synergy_calibration": sp["calibration"], "synergy_test_n": len(sp["test"]),
              "final_inclusion_source": str(stages) if stages.exists() else "Record.label",
              "match_keys": "doi, pmid, openalex, normalised title (>=30 chars)",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "splits": {}}
    for split in ("train", "validation", "internal_test"):
        src = corpus / f"records_{split}.jsonl"
        if not src.exists():
            continue
        drop_reviews: dict[str, set] = {}
        for r in read_jsonl(src, Record):
            inc = 1 if r.key in final else (r.label if not final else 0)
            if inc == 1:
                ov = idx.included_overlap(r)
                if ov:
                    drop_reviews.setdefault(r.review_id, set()).update(ov)
        rep, kinds = Counter(), Counter()
        examples = []
        tmp = corpus / f"records_{split}.clean.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as out:
            for r in read_jsonl(src, Record):
                rep["seen"] += 1
                if r.review_id in drop_reviews:
                    rep["dropped_review_level_records"] += 1
                    continue
                kind, hit = idx.match(r)
                if hit:
                    rep["dropped_record_level"] += 1
                    rep["matching_test" if hit & idx.test else "matching_calibration_only"] += 1
                    kinds[kind] += 1
                    if len(examples) < 10:
                        examples.append({"record": r.key, "title": r.title[:120], "synergy": sorted(hit)})
                    continue
                out.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
                rep["kept"] += 1
        tmp.replace(corpus / f"records_{split}.clean.jsonl")
        report["splits"][split] = {**rep, "dropped_reviews": len(drop_reviews),
                                   "record_level_by_key": dict(kinds),
                                   "dropped_review_ids": {k: sorted(v) for k, v in sorted(drop_reviews.items())},
                                   "examples": examples}
        print(split, dict(rep), "reviews dropped", len(drop_reviews), flush=True)
    (corpus / "leakage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

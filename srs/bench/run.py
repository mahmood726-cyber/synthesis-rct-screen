"""Benchmark runner.

  python -m srs.bench.run --records R.jsonl --decisions D.jsonl --split test --out report.json

Scores the FINAL route per record: the last COMBINE or HUMAN decision if present,
else the conjunction rule (EXCLUDE only if every logged layer said EXCLUDE and
none raised a flag). Records without decisions count as HUMAN.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from srs.bench import metrics, splits
from srs.records import Decision, Record, read_jsonl


def final_routes(decisions) -> dict:
    by_key: dict = {}
    for d in decisions:
        by_key.setdefault((d.review_id, d.record_id), []).append(d)
    routes = {}
    for k, ds in by_key.items():
        final = [d for d in ds if d.layer in ("COMBINE", "HUMAN")]
        if final:
            routes[k] = final[-1].route
        else:
            ok = all(d.route == "EXCLUDE" and not d.flags for d in ds)
            routes[k] = "EXCLUDE" if ok else "HUMAN"
    return routes


def protocol_sha() -> str:
    p = splits.PROTOCOL / "PROTOCOL_SHA.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else "UNRECORDED"


def repo_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[2], check=True).stdout.strip()
    except Exception:
        return "UNKNOWN"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--split", choices=["calibration", "test", "all"], default="all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    records = list(read_jsonl(a.records, Record))
    keep = None
    if a.split != "all":
        sp = splits.load_synergy_split()
        keep = {f"synergy:{n}" for n in sp[a.split]}
    labels = {r.key: r.label for r in records
              if r.label is not None and (keep is None or r.review_id in keep)}
    if not labels:
        print("no labelled records in scope", file=sys.stderr)
        return 2
    unlabelled = sum(1 for r in records if r.label is None)
    routes = final_routes(read_jsonl(a.decisions, Decision))
    conf = metrics.confusion_by_review(labels, routes)
    rep = metrics.summarise(conf)
    rep["meta"] = {"split": a.split, "protocol_sha": protocol_sha(), "code_sha": repo_head(),
                   "records_file": str(a.records), "decisions_file": str(a.decisions),
                   "unlabelled_records_skipped": unlabelled}
    if a.split == "test" and rep["meta"]["protocol_sha"] == "UNRECORDED":
        print("REFUSED: test-split scoring requires protocol/PROTOCOL_SHA.txt", file=sys.stderr)
        return 3
    Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    r = rep["recall_pooled"]
    print(f"reviews={rep['n_reviews']} records={rep['n_records']} recall={r['x']}/{r['n']} "
          f"spec={rep['specificity_pooled']['x']}/{rep['specificity_pooled']['n']} "
          f"manual={rep['manual_fraction_pooled']['x']}/{rep['manual_fraction_pooled']['n']} "
          f"undecided={rep['n_undecided_counted_as_human']}")
    for f in rep["flags"]:
        print("FLAG", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())

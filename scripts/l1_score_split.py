"""Score one SYNERGY split with L1 (rules + RobotSearch port). Writes scores, never labels.

  python scripts/l1_score_split.py --synergy <dir> --weights <robotsearch/data/rct> --split calibration --out scores.jsonl

Refuses --split test unless protocol/THRESHOLDS_SHA.txt exists (thresholds frozen first).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srs.bench.splits import load_synergy_split  # noqa: E402
from srs.layers.l1_rct import apply_rules  # noqa: E402
from srs.layers.robotsearch_port import RobotSearchRCT  # noqa: E402
from srs.records import Record, read_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synergy", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", choices=["calibration", "test"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=500)
    a = ap.parse_args(argv)
    if a.split == "test" and not (ROOT / "protocol" / "THRESHOLDS_SHA.txt").exists():
        print("REFUSED: freeze thresholds (protocol/THRESHOLDS_SHA.txt) before scoring test reviews",
              file=sys.stderr)
        return 3
    names = load_synergy_split()[a.split]
    models = {fc: RobotSearchRCT(a.weights, filter_class=fc) for fc in ("svm", "svm_cnn")}
    t0, n = time.time(), 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for name in names:
            recs = [replace(r, label=None) for r in read_jsonl(Path(a.synergy) / f"{name}.jsonl", Record)]
            for i in range(0, len(recs), a.batch):
                chunk = recs[i:i + a.batch]
                probs = {fc: m.predict_proba(chunk) for fc, m in models.items()}
                for j, r in enumerate(chunk):
                    rr = apply_rules(r)
                    fh.write(json.dumps({"review_id": r.review_id, "record_id": r.record_id,
                                         "has_abstract": r.abstract is not None,
                                         "rule_verdict": getattr(rr, "verdict", str(rr)),
                                         "p_svm": probs["svm"][j], "p_svm_cnn": probs["svm_cnn"][j],
                                         "model": "robotsearch-numpy-port"}) + "\n")
                n += len(chunk)
                print(f"{name} {i + len(chunk)}/{len(recs)} total={n} t={time.time() - t0:.0f}s", flush=True)
    print("DONE", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())

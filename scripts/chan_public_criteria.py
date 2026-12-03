"""Title-only criteria for the Chan corpus: safe to send to cloud training (no Cochrane text).

  python scripts/chan_public_criteria.py --raw <SRS_DATA>/raw/chan --out <SRS_DATA>/processed/chan/criteria_public.jsonl

The ingested criteria.jsonl embeds Cochrane objectives, background and selection criteria,
which must never leave local machines. This writes, per review, srs.records.Criteria
paraphrased deterministically from the review TITLE only (srs.p70.link.criteria_from_title),
the same derivation used for Pairwise70. Prints counts only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.p70.link import criteria_from_title  # noqa: E402
from srs.records import Criteria  # noqa: E402

FILES = ["20240827_dev_set.csv", "20240827_val_set.csv", "20240827_random_test_set.csv",
         "20240827_heart_test_set.csv", "20240827_HIV_test_set.csv"]


def review_key(url: str):
    m = re.search(r"(CD\d{6}|MR\d{6})", url or "")
    return f"chan:{m.group(1)}" if m else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    csv.field_size_limit(10 ** 8)
    titles, no_key = {}, 0
    for name in FILES:
        with open(Path(a.raw) / name, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rid = review_key(row.get("Review_URL"))
                if rid is None:
                    no_key += 1
                    continue
                if rid not in titles and (row.get("Review_Title") or "").strip():
                    titles[rid] = (row["Review_Title"].strip(), row.get("Review_URL", ""))
    n = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        for rid in sorted(titles):
            title, url = titles[rid]
            c = criteria_from_title(rid, url, title, [])
            c["source"] = f"{url}; title-derived paraphrase v1 (no Cochrane text)"
            Criteria(**c).validate()
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"reviews": n, "rows_without_review_key": no_key}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Convert the Chan et al. (2025) Cochrane screening dataset to canonical JSONL.

Source (CC BY 4.0):
  Chan GCK, He E, Leung J, Verspoor K. A comprehensive systematic review dataset
  is a rich resource for training and evaluation of AI systems for title and
  abstract screening. Res Synth Methods 2025;16(2):308-322. doi:10.1017/rsm.2025.1
  Data: Mendeley Data doi:10.17632/7sgmg89zb6.1, file 20240827_Systematic_Review_Data.zip
  (466,689,365 bytes, sha256 1eed13c9a18cbefd36a5ea4ad2d761f4c77a99980a09e007e02a88c7bc09e14d)

The zip holds five CSVs (dev / val / random_test / heart_test / HIV_test) with columns
  '', Review_URL, Review_Title, Background, Objective, Selection_criteria,
  Title, Abstract_clean, label
where label is 1.0 = included in the review, 0.5 = excluded at full text,
0.0 = excluded at title/abstract stage (the article's definitions; it notes the
Cochrane study lists only approximate real screening stages).

LABEL MEANING (Record.label): 1 = passed title/abstract screening
(label 1.0 or 0.5), 0 = excluded at title/abstract (0.0). The finer stage is
kept in stages.jsonl {review_id, record_id, stage, final_included}.

The authors' own five-way split is NOT used: all files are pooled and re-split
by review with srs.bench.splits.corpus_split("chan", <CD number>) as the
protocol requires. The original file is kept in stages.jsonl ("orig_split").

Outputs under --out:
  records_train.jsonl, records_validation.jsonl, records_internal_test.jsonl
  criteria.jsonl, stages.jsonl, manifest.json

Run on a local GPU-less machine (streams; memory is bounded by the de-duplication key set):
  python scripts/ingest_chan.py --raw <SRS_DATA>/raw/chan --out <SRS_DATA>/processed/chan
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.bench.splits import corpus_split  # noqa: E402
from srs.records import Criteria, Record  # noqa: E402

FILES = {
    "dev": "20240827_dev_set.csv",
    "val": "20240827_val_set.csv",
    "random_test": "20240827_random_test_set.csv",
    "heart_test": "20240827_heart_test_set.csv",
    "hiv_test": "20240827_HIV_test_set.csv",
}
STAGE = {"1.0": "included", "0.5": "ft_excluded", "0.0": "ta_excluded"}
_CD = re.compile(r"14651858\.([A-Z]{2}\d{6})(?:\.pub(\d+))?", re.I)   # CD (reviews), MR (methodology)


def review_key(url: str) -> tuple[str, int]:
    """CD number (version-free, so two versions of one review never straddle splits) and pub no."""
    m = _CD.search(url or "")
    if not m:
        raise ValueError(f"no Cochrane CD number in {url!r}")
    return m.group(1).upper(), int(m.group(2) or 1)


def design_of(selection_criteria: str) -> str:
    s = (selection_criteria or "").lower()
    if "quasi" in s:
        return "RCT+quasi"
    if "randomi" in s and not re.search(r"non-?randomi|cohort|case-control|observational|before-and-after|"
                                         r"interrupted time series|controlled before", s):
        return "RCT"
    return "any"


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="rows per file (smoke test only)")
    a = ap.parse_args(argv)
    csv.field_size_limit(2 ** 31 - 1)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = ("train", "validation", "internal_test")
    fh = {s: open(out / f"records_{s}.jsonl.tmp", "w", encoding="utf-8", newline="\n") for s in splits}
    fst = open(out / "stages.jsonl.tmp", "w", encoding="utf-8", newline="\n")
    criteria: dict[str, Criteria] = {}
    crit_versions: dict[str, int] = {}
    review_split: dict[str, str] = {}
    review_files: dict[str, set] = {}
    seen: dict[tuple, int] = {}          # (review, sha1(title+abstract)) -> stage rank
    m = {"source": {"citation": "Chan et al. Res Synth Methods 2025;16(2):308-322 doi:10.1017/rsm.2025.1",
                    "data_doi": "10.17632/7sgmg89zb6.1", "licence": "CC BY 4.0"},
         "label_meaning": "1 = passed title/abstract screening (included or excluded at full text); "
                          "0 = excluded at title/abstract",
         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "rows_read": {}, "label_counts": {}, "dropped": {"duplicate_within_review": 0, "bad_label": 0,
                                                          "no_title_no_abstract": 0},
         "missing_abstract": 0, "written": {s: 0 for s in splits},
         "written_by_stage": {s: {"included": 0, "ft_excluded": 0, "ta_excluded": 0} for s in splits},
         "older_review_versions_seen": 0}
    rank = {"ta_excluded": 0, "ft_excluded": 1, "included": 2}
    for tag, fn in FILES.items():
        p = raw / fn
        if not p.exists():
            raise SystemExit(f"missing {p}")
        n = 0
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                n += 1
                if a.limit and n > a.limit:
                    break
                cd, pub = review_key(row["Review_URL"])
                rid = f"chan:{cd}"
                lab = (row.get("label") or "").strip()
                stage = STAGE.get(lab)
                m["label_counts"][lab] = m["label_counts"].get(lab, 0) + 1
                if stage is None:
                    m["dropped"]["bad_label"] += 1
                    continue
                title = (row.get("Title") or "").strip()
                abstract = (row.get("Abstract_clean") or "").strip() or None
                if not title and not abstract:
                    m["dropped"]["no_title_no_abstract"] += 1
                    continue
                h = hashlib.sha1((_norm(title) + "|" + _norm(abstract or "")).encode()).hexdigest()
                k = (rid, h)
                if k in seen:
                    # duplicate within a review: keep the first copy; a conflicting stage is
                    # resolved toward relevance in stages.jsonl only via the count below
                    m["dropped"]["duplicate_within_review"] += 1
                    if rank[stage] > seen[k]:
                        m.setdefault("duplicate_stage_conflicts", 0)
                        m["duplicate_stage_conflicts"] += 1
                    continue
                seen[k] = rank[stage]
                if rid not in criteria or pub > crit_versions[rid]:
                    if rid in criteria:
                        m["older_review_versions_seen"] += 1
                    sc = (row.get("Selection_criteria") or "").strip()
                    criteria[rid] = Criteria(
                        review_id=rid,
                        question=" ".join(x for x in ((row.get("Review_Title") or "").strip(),
                                                      (row.get("Objective") or "").strip()) if x),
                        design=design_of(sc),
                        other=(f"Selection criteria: {sc}\n" if sc else "") +
                              f"Background: {(row.get('Background') or '').strip()}",
                        source=f"chan:{row['Review_URL']}")
                    crit_versions[rid] = pub
                split = review_split.setdefault(rid, corpus_split("chan", cd))
                review_files.setdefault(rid, set()).add(tag)
                rec = Record(review_id=rid, record_id=f"{tag}-{row['']}", title=title, abstract=abstract,
                             source=f"chan:{tag}", label=1 if stage != "ta_excluded" else 0)
                rec.validate()
                m["missing_abstract"] += rec.abstract is None
                fh[split].write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                fst.write(json.dumps({"review_id": rid, "record_id": rec.record_id, "stage": stage,
                                      "final_included": int(stage == "included"), "orig_split": tag}) + "\n")
                m["written"][split] += 1
                m["written_by_stage"][split][stage] += 1
        m["rows_read"][tag] = n if not (a.limit and n > a.limit) else a.limit
        print(tag, m["rows_read"][tag], flush=True)
    for f in list(fh.values()) + [fst]:
        f.close()
    for s in splits:
        (out / f"records_{s}.jsonl.tmp").replace(out / f"records_{s}.jsonl")
    (out / "stages.jsonl.tmp").replace(out / "stages.jsonl")
    with open(out / "criteria.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in sorted(criteria.values(), key=lambda c: c.review_id):
            c.validate()
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    m["reviews"] = {s: sum(1 for v in review_split.values() if v == s) for s in splits}
    m["reviews_total"] = len(review_split)
    m["reviews_in_multiple_orig_files"] = sum(1 for v in review_files.values() if len(v) > 1)
    m["criteria_design"] = {d: sum(1 for c in criteria.values() if c.design == d) for d in ("RCT", "RCT+quasi", "any")}
    m["criteria_missing_selection_criteria"] = sum(1 for c in criteria.values() if not c.other.startswith("Selection"))
    m["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fetch classic SYNERGY v1.0 (26 reviews, 169,288 records) and write canonical records.

Run on a node with disk and network (not the CPU workstation):
    pip install synergy-dataset
    python scripts/fetch_synergy.py --out <SRS_DATA>/processed/synergy

synergy-dataset >= 3 defaults to SYNERGY+ (v3.0, ~11 GB, 620 files), which is NOT the
benchmark named in the protocol. SYNERGY_SET is read at import time, so it is forced
to the classic set before importing.

Every labelled work is written, including works the package has no OpenAlex record
for (abstract=None, title=""), so nothing is silently dropped. Writes per review:
<name>.jsonl, <name>.criteria.json (eligibility criteria from the package metadata),
and manifest.json. Fails closed if totals differ from the protocol's expected counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["SYNERGY_SET"] = "synergy"          # anything but "synergy_plus" -> classic
os.environ.setdefault("SYNERGY_VERSION", "1.0")
os.environ.setdefault("TQDM_DISABLE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.records import Record, write_jsonl  # noqa: E402

EXPECTED_REVIEWS = 26
EXPECTED_RECORDS = 169_288


def _short(oa: str | None) -> str | None:
    return oa.rstrip("/").rsplit("/", 1)[-1].upper() if oa else None


def _pmid(v) -> str | None:
    if not v:
        return None
    v = str(v).rstrip("/").rsplit("/", 1)[-1]
    return v if v.isdigit() else None


def _doi(v) -> str | None:
    if not v:
        return None
    v = str(v).strip()
    for p in ("https://doi.org/", "http://doi.org/", "doi:"):
        if v.lower().startswith(p):
            v = v[len(p):]
    return v.lower() or None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    import synergy_dataset as sd
    from synergy_dataset import iter_datasets

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"package_version": getattr(sd, "__version__", "unknown"),
                "synergy_set": os.environ["SYNERGY_SET"], "synergy_version": os.environ["SYNERGY_VERSION"],
                "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}
    # min_inclusions=0: do not let the package filter reviews out of the benchmark
    for ds in iter_datasets(min_inclusions=0):
        name = ds.name
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        labels = ds.labels                                  # every labelled work
        # "abstract" reads abstract_inverted_index_cleaned, which exists only in SYNERGY+;
        # classic v1.0 works carry abstract_inverted_index, exposed as "abstract_original".
        works = ds.to_dict(["title", "abstract_original", "abstract", "publication_year", "journal_name", "mesh"])
        recs, n_inc, n_missing_ab, n_missing_work = [], 0, 0, 0
        for oa_id, lab in labels.items():
            w = works.get(oa_id)
            if w is None:
                n_missing_work += 1
                w = {}
            ab = w.get("abstract_original") or w.get("abstract")
            ab = ab if isinstance(ab, str) and ab.strip() else None
            n_missing_ab += ab is None
            y = int(lab["label_included"])
            n_inc += y
            mesh = w.get("mesh") or []
            if mesh and isinstance(mesh[0], dict):
                mesh = [m.get("descriptor_name", "") for m in mesh]
            recs.append(Record(
                review_id=f"synergy:{name}", record_id=_short(oa_id), title=w.get("title") or "",
                abstract=ab, year=w.get("publication_year"), doi=_doi(lab.get("doi")),
                pmid=_pmid(lab.get("pmid")), openalex_id=_short(oa_id), journal=w.get("journal_name"),
                mesh=list(dict.fromkeys(m for m in mesh if m)), source="synergy-1.0", label=y))
        write_jsonl(out / f"{name}.jsonl", recs)
        crit = {}
        try:
            pub = ds.metadata.get("publication", {})
            crit = {"title": pub.get("title") or pub.get("display_name"),
                    "doi": pub.get("doi"), "eligibility_criteria": pub.get("eligibility_criteria")}
        except Exception as e:                              # metadata is optional; record why
            crit = {"error": repr(e)}
        (out / f"{name}.criteria.json").write_text(json.dumps(crit, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
        manifest["datasets"][name] = {"n": len(recs), "n_included": n_inc,
                                      "n_missing_abstract": n_missing_ab,
                                      "n_no_openalex_work": n_missing_work,
                                      "seconds": round(time.time() - t0, 1)}
        print(name, manifest["datasets"][name], flush=True)
    tot = sum(v["n"] for v in manifest["datasets"].values())
    manifest["totals"] = {"reviews": len(manifest["datasets"]), "records": tot,
                          "included": sum(v["n_included"] for v in manifest["datasets"].values()),
                          "missing_abstract": sum(v["n_missing_abstract"] for v in manifest["datasets"].values())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("TOTALS", manifest["totals"])
    if manifest["totals"]["missing_abstract"] == tot and tot:
        print("DEFECT: every record lacks an abstract; extractor/field mismatch", file=sys.stderr)
        return 1
    if not a.only and (manifest["totals"]["reviews"] != EXPECTED_REVIEWS or tot != EXPECTED_RECORDS):
        print(f"COUNT MISMATCH: expected {EXPECTED_REVIEWS} reviews / {EXPECTED_RECORDS} records", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

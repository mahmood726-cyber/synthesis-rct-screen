"""Build cached Pairwise70 candidate pools. See docs/P70_POOLS.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.p70.pools import Bibliography, CachedHTTP, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--criteria", required=True, type=Path)
    parser.add_argument("--links", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Parent of pools/ and cache/")
    parser.add_argument("--cap", type=int, default=3000)
    parser.add_argument("--review-year", type=int, help="Explicit publication-year override for selected reviews")
    parser.add_argument("--review-years", type=Path, help="JSON mapping review_id to publication year")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--only", nargs="+", help="Review IDs to process")
    parser.add_argument("--no-ncbi-fallback", action="store_true")
    parser.add_argument("--no-rct-filter", action="store_true",
                        help="Topic+date query only (unfiltered pool for Gate 1 calibration, DEVIATIONS D3)")
    args = parser.parse_args(argv)
    years = json.loads(args.review_years.read_text(encoding="utf-8")) if args.review_years else None
    if years is not None and not isinstance(years, dict):
        parser.error("--review-years must contain an object mapping review IDs to years")
    client = Bibliography(CachedHTTP(args.cache_dir or args.out / "cache"), ncbi_fallback=not args.no_ncbi_fallback)
    manifest = run(args.criteria, args.links, args.out, cap=args.cap, review_year=args.review_year,
                   review_years=years, bibliography=client, only=args.only,
                   rct_filter=not args.no_rct_filter)
    chosen = [v for k, v in manifest["reviews"].items() if not args.only or k in args.only]
    failed = [v for v in chosen if v.get("status") == "failed"]
    selected = [v for v in chosen if v.get("status") != "failed"]
    # Counts only: abstracts, titles, criteria and query strings stay on disk.
    print(json.dumps({"reviews": len(selected), "reviews_failed": len(failed),
                      **{key: sum(v[key] for v in selected) for key in
                         ("records", "query_records", "high_confidence_includes", "includes_retrieved",
                          "include_not_in_pool", "unlinked_studies")}}, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

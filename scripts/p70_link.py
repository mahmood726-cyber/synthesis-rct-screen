"""Link Pairwise70 study labels to PMIDs; write links/criteria/landmarks (docs/DATA_P70.md).

  python scripts/p70_link.py --csv <pairwise70_v2.0.0_studies.csv> --out <SRS_DATA>/processed/p70 \
      --cache <SRS_DATA>/cache/p70_http [--limit N]

Prints counts only (never Cochrane text).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.p70.link import run  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    stats = run(a.csv, a.out, a.cache, limit=a.limit, log=lambda m: print(m, flush=True))
    (Path(a.out) / "link_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

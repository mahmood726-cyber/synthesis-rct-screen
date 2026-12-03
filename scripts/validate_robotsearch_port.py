# SPDX-License-Identifier: GPL-3.0-only
# Re-implements RobotSearch (github.com/ijmarshall/robotsearch, GPL-3.0); this file is
# GPL-3.0, unlike the rest of the repository (MIT). See LICENSE.
"""Check the numpy port of RobotSearch against upstream's own expected outputs.

  python scripts/validate_robotsearch_port.py <robotsearch/data/rct dir> [--limit N]

Upstream ships data/rct/pubmed_test.txt (MEDLINE-format records) and
data/rct/pubmed_expected.json (scores the original TF/Keras stack produced on them).
This script scores the same records with srs.layers.robotsearch_port and reports,
per model class, how closely the port reproduces the original scores and
classifications. Heavy: needs numpy, scipy, scikit-learn, h5py. Run it on a machine
with RAM to spare, not on a constrained one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srs.layers.robotsearch_port import RobotSearchRCT  # noqa: E402

_KEY = re.compile(r"^([A-Z0-9]{1,4})\s*-\s(.*)$")


def read_medline(path):
    recs, cur, last = [], {}, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                if cur:
                    recs.append(cur)
                cur, last = {}, None
                continue
            m = _KEY.match(line)
            if m:
                last = m.group(1)
                cur.setdefault(last, []).append(m.group(2).rstrip())
            elif last:
                cur[last][-1] += " " + line.strip()
    if cur:
        recs.append(cur)
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--classes", default="svm,cnn,svm_cnn")
    a = ap.parse_args(argv)
    raw = read_medline(os.path.join(a.data_dir, "pubmed_test.txt"))
    with open(os.path.join(a.data_dir, "pubmed_expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    items = [{"pmid": r.get("PMID", [""])[0], "title": " ".join(r.get("TI", [])),
              "abstract": " ".join(r.get("AB", [])),
              "ptyp": r.get("PT") if ("MEDLINE" in r.get("STAT", []) and "PT" in r) else None}
             for r in raw]
    if a.limit:
        items = items[:a.limit]
    report = {"n_records": len(items)}
    for cls in a.classes.split(","):
        for use_ptyp in (False, True):
            key = cls + ("_ptyp" if use_ptyp else "")
            exp = expected[key]["sensitive"][:len(items)]
            assert [e["pmid"] for e in exp] == [it["pmid"] for it in items], "pmid order mismatch"
            m = RobotSearchRCT(a.data_dir, filter_class=cls, use_ptyp=use_ptyp)
            z = m.raw_scores(items)
            ez = [float(e["score"]) for e in exp]
            diffs = [abs(x - y) for x, y in zip(z, ez)]
            thr = float(exp[0]["threshold_value"])
            agree = sum((x >= thr) == bool(e["is_rct"]) for x, e in zip(z, exp))
            n = len(z)
            mx, my = sum(z) / n, sum(ez) / n
            sxx = sum((x - mx) ** 2 for x in z)
            b = sum((x - mx) * (y - my) for x, y in zip(z, ez)) / sxx
            c0 = my - b * mx
            resid = max(abs(y - (c0 + b * x)) for x, y in zip(z, ez))
            report[key] = {"affine_fit_expected=a+b*port": [c0, b], "affine_max_resid": resid,"max_abs_diff": max(diffs), "mean_abs_diff": sum(diffs) / len(diffs),
                           "n_within_1e-4": sum(d < 1e-4 for d in diffs),
                           "classification_agreement": f"{agree}/{len(exp)} at expected-file threshold {thr:.4f}",
                           "first3_port": z[:3], "first3_expected": ez[:3]}
            print(key, json.dumps(report[key]), flush=True)
    return report


if __name__ == "__main__":
    main()

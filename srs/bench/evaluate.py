"""Evaluate a frozen review split from pipeline decision logs.

python -m srs.bench.evaluate --records records/ --decisions decisions.jsonl \
    --split-file splits.json --split-name calibration --out report.json --out-md report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from srs.bench import metrics, splits
from srs.bench.run import final_routes
from srs.records import Decision, Record, read_jsonl


DENOMINATORS = {
    "recall": "included records",
    "specificity": "non-included records",
    "manual_fraction": "all labelled records",
}


def _summary(conf):
    report = metrics.summarise(conf)
    for metric, denominator in DENOMINATORS.items():
        report[f"{metric}_pooled"]["denominator"] = denominator
    # metrics.summarise already flags perfect specificity, but not recall.
    for rid, c in sorted(conf.items()):
        if c.n_pos and c.tp == c.n_pos:
            report["flags"].append(
                f"{rid}: recall is 100% ({c.tp}/{c.n_pos}); defect to investigate")
    return report


def _landmarks(path, records, keep, routes):
    raw = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(raw, dict):
        raise ValueError("landmarks must be a JSON object")
    unlinked = raw.get("unlinked", {})
    if isinstance(unlinked, (dict, list)):
        n_unlinked = len(unlinked)
    elif isinstance(unlinked, int) and not isinstance(unlinked, bool) and unlinked >= 0:
        n_unlinked = unlinked
    else:
        raise ValueError("landmarks 'unlinked' must be a collection or nonnegative count")
    by_review = defaultdict(list)
    for r in records:
        by_review[r.review_id].append(r)
    linked, details, unmatched = {}, {}, []
    for rid, identifier in sorted(raw.items()):
        if rid == "unlinked" or rid not in keep:
            continue
        if not isinstance(identifier, (str, int)) or isinstance(identifier, bool):
            raise ValueError(f"invalid landmark identifier for {rid}")
        identifier = str(identifier)
        candidates = by_review[rid]
        matches = [r for r in candidates if r.pmid is not None and str(r.pmid) == identifier]
        method = "pmid"
        if not matches:
            matches = [r for r in candidates if r.record_id == identifier]
            method = "record_id"
        if not matches:
            unmatched.append({"review_id": rid, "identifier": identifier})
            continue
        if len(matches) > 1:
            raise ValueError(f"ambiguous landmark {identifier!r} in review {rid}")
        r = matches[0]
        linked[rid] = r.key
        details[rid] = {"review_id": rid, "record_id": r.record_id, "pmid": r.pmid,
                        "matched_by": method, "route": routes.get(r.key, "HUMAN"),
                        "missing_decision": r.key not in routes}
    missed = metrics.landmark_misses(linked, routes)
    return {"provided": path is not None, "n_requested": len(linked) + len(unmatched),
            "n_matched": len(linked), "n_unlinked_input": n_unlinked,
            "unlinked_count_scope": "entire landmarks input; ignored for scoring",
            "unmatched": unmatched, "matches": list(details.values()),
            "n_missing_decisions_counted_as_human": sum(d["missing_decision"] for d in details.values()),
            "n_misses": len(missed), "misses": [details[rid] for rid in missed],
            "required_misses": 0}


def evaluate(records_path, decisions_path, split_file, split_name, landmarks_path=None):
    """Build the report; refuse test scoring before reading any evaluation data."""
    if split_name == "test":
        missing = [f"protocol/{name}" for name in ("PROTOCOL_SHA.txt", "THRESHOLDS_SHA.txt")
                   if not (splits.PROTOCOL / name).is_file()]
        if missing:
            raise PermissionError("REFUSED: test-split scoring requires " + " AND ".join(missing)
                                  + "; protocol and thresholds must be frozen first")
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if not isinstance(split, dict) or split_name not in split:
        raise ValueError(f"split {split_name!r} is absent from split file")
    review_ids = split[split_name]
    if not isinstance(review_ids, list) or not all(isinstance(r, str) for r in review_ids):
        raise ValueError("selected split must be a list of review IDs")
    keep = set(review_ids)
    path = Path(records_path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    records = [r for file in files for r in read_jsonl(file, Record) if r.review_id in keep]
    if len({r.key for r in records}) != len(records):
        raise ValueError("duplicate record keys in selected split")
    labels = {r.key: r.label for r in records if r.label is not None}
    if not labels:
        raise ValueError("no labelled records in scope")
    routes = final_routes(d for d in read_jsonl(decisions_path, Decision) if d.review_id in keep)
    conf = metrics.confusion_by_review(labels, routes)
    report = _summary(conf)
    small = {rid: c for rid, c in conf.items() if 5 <= c.n_pos <= 15}
    report["small_stratum"] = _summary(small)
    report["small_stratum"]["included_records_range"] = [5, 15]
    report["small_stratum"]["n_reviews_with_any_miss"] = report["worst_case"]["small_stratum"]["n_reviews_with_any_miss"]
    report["landmarks"] = _landmarks(landmarks_path, records, keep, routes)
    for item in report["landmarks"]["unmatched"]:
        report["flags"].append(f"{item['review_id']}: landmark {item['identifier']} unmatched; investigate")
    report["meta"] = {
        "split": split_name, "split_file": str(split_file),
        "selected_review_ids": sorted(keep), "reviews_without_labelled_records": sorted(keep - conf.keys()),
        "records_file": str(records_path), "decisions_file": str(decisions_path),
        "landmarks_file": str(landmarks_path) if landmarks_path is not None else None,
        "unlabelled_records_skipped": sum(r.label is None for r in records),
        "protocol_sha": _sha("PROTOCOL_SHA.txt"), "thresholds_sha": _sha("THRESHOLDS_SHA.txt"),
    }
    return report


def _sha(name):
    path = splits.PROTOCOL / name
    return path.read_text(encoding="utf-8").strip() if path.is_file() else "UNRECORDED"


def _rate(x, n):
    return f"{x}/{n} ({100 * x / n:.2f}%)" if n else f"{x}/{n} (undefined)"


def _proportion(value):
    # Quantiles and confidence limits are proportions, not observed record counts.
    return "undefined" if value is None else f"{value:.6f}/1 ({100 * value:.2f}%)"


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def render_markdown(report):
    lines = [f"# Evaluation: {_cell(report['meta']['split'])}", "",
             "Rates use x/N with N named. Confidence limits and median/IQR use a unit "
             "denominator (N=1 proportion), not observed record counts. "
             "IQR is shown as Q1 to Q3 using the shared metrics estimator; its exclusive "
             "quartiles can extrapolate beyond the observed range with very few reviews. "
             "Undefined rates have no denominator observations.", "",
             "| Population | Reviews | Labelled records | Included records | Missing decisions counted HUMAN |",
             "| --- | ---: | ---: | ---: | ---: |"]
    populations = [("All selected reviews", report), ("Small reviews (5-15 included)", report["small_stratum"])]
    for name, summary in populations:
        lines.append(f"| {name} | {summary['n_reviews']} | {summary['n_records']} | "
                     f"{summary['n_included']} | {summary['n_undecided_counted_as_human']} |")
    lines += ["", "| Population | Metric (N) | Pooled x/N | Per-review median | Per-review IQR | Reviews with defined rate |",
              "| --- | --- | --- | --- | --- | ---: |"]
    for name, summary in populations:
        for metric, denominator in DENOMINATORS.items():
            pooled, per = summary[f"{metric}_pooled"], summary["per_review"][metric]
            lines.append(f"| {name} | {metric.replace('_', ' ')} ({denominator}) | "
                         f"{_rate(pooled['x'], pooled['n'])} | {_proportion(per.get('median'))} | "
                         f"{_proportion(per.get('q1'))} to {_proportion(per.get('q3'))} | {per['n']} |")
    lines += ["", "| Population | Recall exact one-sided 95% lower bound | Review cluster-bootstrap 95% CI (2000 resamples) |",
              "| --- | --- | --- |"]
    for name, summary in populations:
        ci = summary["recall_cluster_ci95"]
        lines.append(f"| {name} | {_proportion(summary['recall_pooled']['lower95_one_sided'])} | "
                     + (f"{_proportion(ci[0])} to {_proportion(ci[1])}" if ci else "undefined") + " |")
    lines += ["", "| WORST-CASE per-review recall | Review ID | Recall (N = included records) | Included records | Misses |",
              "| --- | --- | --- | ---: | ---: |"]
    for name, summary in populations:
        worst = summary["worst_case"]["worst_review"]
        if worst:
            lines.append(f"| {name} | {_cell(worst['review_id'])} | {_rate(worst['tp'], worst['n_included'])} | "
                         f"{worst['n_included']} | {worst['misses']} |")
        else:
            lines.append(f"| {name} | none | undefined | 0 | 0 |")
    lines += ["", f"Small reviews with any miss: {report['small_stratum']['n_reviews_with_any_miss']} "
              f"of {report['small_stratum']['n_reviews']} small reviews.", ""]
    lm = report["landmarks"]
    lines += ["## Landmark misses", "", "Required landmark misses: **zero**.", "",
              f"Observed misses: {lm['n_misses']} of {lm['n_matched']} matched landmarks; "
              f"{lm['n_requested']} requested in this split. "
              f"Missing decisions counted HUMAN: {lm['n_missing_decisions_counted_as_human']}. "
              f"Unlinked entries ignored: {lm['n_unlinked_input']} (entire landmarks input)."]
    if not lm["provided"]:
        lines += ["Landmarks were not supplied; the zero-miss requirement was not assessed."]
    lines += [""]
    for item in lm["misses"]:
        lines.append(f"- MISS: {_cell(item['review_id'])}, record {_cell(item['record_id'])}, PMID {_cell(item['pmid'])}.")
    for item in lm["unmatched"]:
        lines.append(f"- UNMATCHED: {_cell(item['review_id'])}, identifier {_cell(item['identifier'])}; not assessed.")
    lines += ["", "## Flags — defects to investigate", ""]
    # Supply counts and percentages together even in defect descriptions.
    for rid, c in report["reviews"].items():
        for metric, x, n in (("recall", c["tp"], c["tp"] + c["fn"]),
                             ("specificity", c["tn"], c["tn"] + c["fp"])):
            if n and x == n:
                lines.append(f"- {_cell(rid)}: {metric} {_rate(x, n)} (N = {DENOMINATORS[metric]}); defect to investigate.")
    for flag in report["flags"]:
        if "is 100%" not in flag:
            lines.append(f"- {_cell(flag)}")
    if not report["flags"]:
        lines.append("None.")
    meta = report["meta"]
    lines += ["", f"Unlabelled records skipped in this split: {meta['unlabelled_records_skipped']}.",
              f"Selected reviews without labelled records: {', '.join(map(_cell, meta['reviews_without_labelled_records'])) or 'none'}.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "decisions", "split-file", "split-name", "out", "out-md"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--landmarks")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.records, args.decisions, args.split_file, args.split_name, args.landmarks)
        markdown = render_markdown(report)
        for path, content in ((args.out, json.dumps(report, indent=2, allow_nan=False) + "\n"),
                              (args.out_md, markdown)):
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 3 if str(exc).startswith("REFUSED:") else 2
    except (OSError, ValueError, TypeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {args.out} and {args.out_md}; scored {report['n_records']} records "
          f"in {report['n_reviews']} reviews")
    return 0


if __name__ == "__main__":
    sys.exit(main())

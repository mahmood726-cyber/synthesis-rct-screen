"""Fail-closed Pairwise70 TEST-split evaluation: frozen pipeline per review, then srs.bench.evaluate.

  python scripts/run_test_eval.py --pools <p70_test>/pools --split protocol/splits_p70.json \
      --criteria <p70>/criteria.jsonl --l2-config $SRS_DATA/runs/l2_ensemble_d4.json \
      --unfiltered --l1-weights <robotsearch/data/rct> --l1-threshold 0.475 \
      --landmarks <p70>/landmarks.json --out <run dir>

Refuses (exit 2) before scoring anything unless ALL hold:
  - protocol/PROTOCOL_SHA.txt and protocol/THRESHOLDS_SHA.txt exist (srs.bench.evaluate's own test gate);
  - the Gate 2 config has a "source" block whose sha256 matches the file it names, on disk;
  - the config's source git SHA is an ancestor of HEAD, and the working tree is clean;
  - the pools directory holds exactly the test reviews (one jsonl each, records of that review only),
    each pool's sha256 matches the pool manifest when the manifest records one;
  - the pool manifest agrees with --rct-filtered / --unfiltered (D3: Gate 1 runs only on unfiltered
    searches; a pool with no recorded rct_filter was built WITH the filter);
  - no test review appears in any other split list (calibration/train) or is forced elsewhere;
  - criteria exist for every test review; every required layer loaded (a skipped layer would be a
    silently different system).
The run manifest (HEAD, config hashes, pool sha256s) is written BEFORE any record is scored.
Resumable: one decisions file per review under <out>/decisions/; a rerun into the same --out must
present identical inputs, or it is refused. Labels are stripped before screening.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gate1_calibrate import pool_file  # noqa: E402
from srs import pipeline  # noqa: E402
from srs.bench import evaluate as bench_eval  # noqa: E402
from srs.bench import splits  # noqa: E402
from srs.bench.run import final_routes  # noqa: E402
from srs.records import Criteria, Decision, Record, read_jsonl, write_jsonl  # noqa: E402

LOG = logging.getLogger("run_test_eval")
SPLIT_NAME = "test"


class Refused(Exception):
    """A precondition failed; nothing may be scored."""


# ---- git (small functions so tests can run them on a tmp repo or patch them) ----
def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)


def git_head(repo) -> str:
    p = _git(repo, "rev-parse", "HEAD")
    if p.returncode:
        raise Refused(f"cannot read HEAD in {repo}: {p.stderr.strip()}")
    return p.stdout.strip()


def git_is_clean(repo) -> tuple[bool, str]:
    p = _git(repo, "status", "--porcelain")
    if p.returncode:
        raise Refused(f"cannot read git status in {repo}: {p.stderr.strip()}")
    return not p.stdout.strip(), p.stdout.strip()


def git_is_ancestor(sha, repo) -> bool:
    p = _git(repo, "merge-base", "--is-ancestor", sha, "HEAD")
    if p.returncode not in (0, 1):
        raise Refused(f"config git SHA {sha!r} is not a commit in {repo}: {p.stderr.strip()}")
    return p.returncode == 0


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def has_abstract(r: Record) -> bool:
    return isinstance(r.abstract, str) and bool(r.abstract.strip())


# ---- preconditions ----
def check_split(split_path):
    sp = json.loads(Path(split_path).read_text(encoding="utf-8"))
    test = sp.get(SPLIT_NAME) if isinstance(sp, dict) else None
    if not isinstance(test, list) or not test or not all(isinstance(r, str) for r in test):
        raise Refused(f"split file has no non-empty {SPLIT_NAME!r} list of review IDs")
    if len(set(test)) != len(test):
        raise Refused("test split lists a review more than once")
    for name, other in sp.items():
        if name == SPLIT_NAME:
            continue
        if isinstance(other, list):
            leaked = sorted(set(test) & set(map(str, other)))
            if leaked:
                raise Refused(f"{len(leaked)} test reviews also in split {name!r}: {leaked[:5]}")
        elif isinstance(other, dict) and name == "forced":
            wrong = sorted(r for r in test if r in other and other[r] != SPLIT_NAME)
            if wrong:
                raise Refused(f"{len(wrong)} test reviews forced to another split: {wrong[:5]}")
    return sorted(test)


def check_l2_config(path, repo):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    src = spec.get("source") if isinstance(spec, dict) else None
    if not isinstance(src, dict) or not src.get("file") or not src.get("sha256") or not src.get("git"):
        raise Refused("l2 config has no 'source' block with file, sha256 and git")
    target = Path(src["file"])
    if not target.is_file():
        raise Refused(f"l2 config source file not on disk: {target}")
    got = sha256_file(target)
    if got != src["sha256"]:
        raise Refused(f"l2 config source sha256 mismatch for {target}: recorded {src['sha256']}, on disk {got}")
    if not git_is_ancestor(str(src["git"]), repo):
        raise Refused(f"l2 config git {src['git']} is not an ancestor of HEAD")
    pipeline.load_l2_config(path)          # thresholds finite and floor <= threshold (no model loaded)
    return {"path": str(path), "sha256": sha256_file(path), "source_file": str(target),
            "source_sha256": got, "source_git": str(src["git"]), "members": spec.get("members"),
            "threshold_logit": spec.get("threshold_logit"), "band_floor_logit": spec.get("band_floor_logit")}


def _rid_of(file: Path) -> str:
    return unquote(file.stem)


def check_pools(pools, test, rct_filtered):
    pools = Path(pools)
    if not pools.is_dir():
        raise Refused(f"pools directory not found: {pools}")
    files = sorted(pools.glob("*.jsonl"))
    by_rid = {}
    for f in files:
        by_rid.setdefault(_rid_of(f), []).append(f)
    dup = sorted(r for r, fs in by_rid.items() if len(fs) > 1)
    if dup:
        raise Refused(f"more than one pool file for {dup[:5]}")
    missing, extra = sorted(set(test) - set(by_rid)), sorted(set(by_rid) - set(test))
    if missing or extra:
        raise Refused(f"pools must cover exactly the {len(test)} test reviews: "
                      f"missing {len(missing)} {missing[:5]}, extra {len(extra)} {extra[:5]}")
    man_path = pools / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")).get("reviews", {}) if man_path.is_file() else None
    if man is None and not rct_filtered:
        raise Refused("--unfiltered needs pools/manifest.json recording rct_filter=false per review (D3)")
    info = {}
    for rid in test:
        f = pool_file(pools, rid)
        if f != by_rid[rid][0]:
            raise Refused(f"pool file for {rid} resolves ambiguously")
        keys, n, n_abs = set(), 0, 0
        for r in read_jsonl(f, Record):
            if r.review_id != rid:
                raise Refused(f"{f.name} holds a record of review {r.review_id!r}")
            if r.key in keys:
                raise Refused(f"{f.name}: duplicate record {r.record_id!r}")
            keys.add(r.key)
            n += 1
            n_abs += has_abstract(r)
        if not n:
            raise Refused(f"pool for {rid} is empty")
        digest = sha256_file(f)
        entry = (man or {}).get(rid)
        if man is not None:
            if entry is None:
                raise Refused(f"pool manifest has no entry for {rid}")
            if entry.get("sha256") and entry["sha256"] != digest:
                raise Refused(f"pool {f.name} sha256 {digest} != manifest {entry['sha256']}")
            filt = entry.get("rct_filter", True)       # unrecorded = built with the RCT filter (D3)
            if bool(filt) != bool(rct_filtered):
                raise Refused(f"{rid}: pool rct_filter={filt} contradicts "
                              f"{'--rct-filtered' if rct_filtered else '--unfiltered'}")
        info[rid] = {"file": f.name, "sha256": digest, "n_records": n, "n_with_abstract": n_abs}
    return info


def check_protocol_freeze():
    out = {}
    for name in ("PROTOCOL_SHA.txt", "THRESHOLDS_SHA.txt"):
        p = splits.PROTOCOL / name
        if not p.is_file() or not p.read_text(encoding="utf-8").strip():
            raise Refused(f"test-split scoring requires non-empty protocol/{name} (thresholds frozen first)")
        out[name] = p.read_text(encoding="utf-8").strip()
    return out


def load_criteria(path, test):
    crit = {}
    for c in read_jsonl(path, Criteria):
        if c.review_id in test:
            if c.review_id in crit:
                raise Refused(f"duplicate criteria for {c.review_id}")
            crit[c.review_id] = c
    missing = sorted(set(test) - set(crit))
    if missing:
        raise Refused(f"no criteria for {len(missing)} test reviews: {missing[:5]}")
    return crit


# ---- pipeline ----
def build_config(a):
    l1_w = a.l1_weights if not a.rct_filtered else ""
    l1_t = a.l1_threshold if not a.rct_filtered else None
    extra = pipeline.frozen_thresholds(l1_t, a.l2_config)
    return pipeline.PipelineConfig(max_l3_records=a.l3_budget, l3_mode=a.l3_mode,
                                   search_rct_filtered=a.rct_filtered, l2_config=a.l2_config,
                                   verbatim_criteria=a.verbatim_criteria or "",
                                   l1_weights=l1_w, l1_threshold=l1_t, **extra)


def required_layers(rct_filtered):
    return {"L2_pico"} if rct_filtered else {"L1_rct", "L2_pico"}


def default_pipeline_factory(config, required):
    """Load the layers once; refuse if a required layer was skipped by _default_layers."""
    layers = pipeline._default_layers(config)
    names = {layer.name for layer in layers}
    if required - names:
        raise Refused(f"required layers failed to load: {sorted(required - names)} (loaded {sorted(names)})")

    def run(records, criteria):
        return pipeline.screen(records, criteria, layers=list(layers), config=config)
    run.layer_names = sorted(names)
    return run


def _decisions_path(out, rid):
    return Path(out) / "decisions" / f"{quote(rid, safe='')}.jsonl"


def _check_complete(path, rid, keys):
    finals = {(d.review_id, d.record_id) for d in read_jsonl(path, Decision) if d.layer == "COMBINE"}
    if finals != keys:
        raise Refused(f"{path.name}: COMBINE decisions cover {len(finals & keys)}/{len(keys)} records "
                      f"(+{len(finals - keys)} foreign); delete it to rerun {rid}")


# ---- report ----
def _nn(x, n):
    return f"{x}/{n}" + (f" ({100 * x / n:.2f}%)" if n else " (undefined)")


def summarise(report, pools, test, routes):
    revs = report["reviews"]
    pos = {rid: c for rid, c in revs.items() if c["tp"] + c["fn"]}
    neg = {rid: c for rid, c in revs.items() if c["tn"] + c["fp"]}
    rec, spec, man = report["recall_pooled"], report["specificity_pooled"], report["manual_fraction_pooled"]
    worst = report["worst_case"]["worst_review"]
    wspec = min(neg.items(), key=lambda kv: (kv[1]["tn"] / (kv[1]["tn"] + kv[1]["fp"]),
                                             -(kv[1]["tn"] + kv[1]["fp"]), kv[0])) if neg else None
    sm = report["small_stratum"]
    sm_pos = {rid for rid, c in sm["reviews"].items() if c["tp"] + c["fn"]}
    n_all = n_excl = n_noabs = n_noabs_excl = noabs_inc_excl = n_null = 0
    for rid in test:
        for r in read_jsonl(pool_file(Path(pools), rid), Record):
            route = routes.get(r.key, "HUMAN")
            n_all += 1
            n_excl += route == "EXCLUDE"
            n_null += r.label is None
            if not has_abstract(r):
                n_noabs += 1
                n_noabs_excl += route == "EXCLUDE"
                noabs_inc_excl += route == "EXCLUDE" and r.label == 1
    s = {
        "recall_pooled": {"x": rec["x"], "n": rec["n"], "clopper_pearson_lower95_one_sided": rec["lower95_one_sided"]},
        "worst_review_recall": None if not worst else
            {"review_id": worst["review_id"], "x": worst["tp"], "n": worst["n_included"]},
        "reviews_with_a_miss": {"x": sum(1 for c in pos.values() if c["fn"]), "n": len(pos)},
        "small_stratum": {"recall": {"x": sm["recall_pooled"]["x"], "n": sm["recall_pooled"]["n"]},
                          "reviews_with_a_miss": {"x": sm["n_reviews_with_any_miss"], "n": len(sm_pos)},
                          "included_records_range": [5, 15]},
        "landmark_misses": {"x": report["landmarks"]["n_misses"], "n": report["landmarks"]["n_matched"],
                            "misses": report["landmarks"]["misses"], "provided": report["landmarks"]["provided"]},
        "specificity_pooled": {"x": spec["x"], "n": spec["n"],
                               "definition": "labelled negatives routed EXCLUDE / all labelled negatives"},
        "worst_review_specificity": None if not wspec else
            {"review_id": wspec[0], "x": wspec[1]["tn"], "n": wspec[1]["tn"] + wspec[1]["fp"]},
        "human_review_fraction": {"x": man["x"], "n": man["n"], "denominator": "all labelled records"},
        "records_excluded_all": {"x": n_excl, "n": n_all, "denominator": "all pool records incl. null labels"},
        "null_label_records": {"x": n_null, "n": n_all, "note": "skipped by evaluate (no label); still screened"},
        "no_abstract_records": {"x": n_noabs, "n": n_all, "excluded": n_noabs_excl,
                                "includes_excluded": noabs_inc_excl},
        "undecided_counted_human": report["n_undecided_counted_as_human"],
    }
    s["defect_report"] = None
    if rec["n"] and rec["x"] == rec["n"]:
        s["defect_report"] = (f"100% recall is a defect report, not a headline: recall {rec['x']}/{rec['n']}; "
                              f"records excluded at all {n_excl}/{n_all} (labelled negatives excluded "
                              f"{spec['x']}/{spec['n']}). Investigate before reporting.")
    return s


def render(summary, manifest):
    s = summary
    def nn(d):
        return _nn(d["x"], d["n"])
    lines = ["# Pairwise70 test-split evaluation", "",
             f"HEAD `{manifest['inputs']['git_head']}`; Gate 2 config sha256 `{manifest['inputs']['l2_config']['sha256']}`; "
             f"search {'RCT-filtered (Gate 1 not applicable, D3)' if manifest['inputs']['rct_filtered'] else 'unfiltered (Gate 1 on, D3)'}.", "",
             "| Metric | n/N |", "| --- | --- |",
             f"| Pooled recall (N = included records) | {nn(s['recall_pooled'])}; Clopper-Pearson one-sided 95% lower bound "
             + ("undefined" if s['recall_pooled']['clopper_pearson_lower95_one_sided'] is None
                else f"{s['recall_pooled']['clopper_pearson_lower95_one_sided']:.4f}") + " |"]
    w = s["worst_review_recall"]
    lines.append(f"| Worst-case per-review recall | " + (f"{w['review_id']}: {_nn(w['x'], w['n'])}" if w else "undefined") + " |")
    lines += [f"| Reviews with a miss (N = reviews with includes) | {nn(s['reviews_with_a_miss'])} |",
              f"| Small stratum (5-15 includes) recall | {nn(s['small_stratum']['recall'])} |",
              f"| Small-stratum reviews with a miss | {nn(s['small_stratum']['reviews_with_a_miss'])} |",
              f"| Landmark misses (N = matched landmarks) | {nn(s['landmark_misses'])}"
              + ("" if s["landmark_misses"]["provided"] else "; landmarks NOT supplied") + " |",
              f"| Specificity pooled (excluded negatives / all negatives) | {nn(s['specificity_pooled'])} |"]
    ws = s["worst_review_specificity"]
    lines += [f"| Worst-case per-review specificity | " + (f"{ws['review_id']}: {_nn(ws['x'], ws['n'])}" if ws else "undefined") + " |",
              f"| Human-review fraction (N = labelled records) | {nn(s['human_review_fraction'])} |",
              f"| Records excluded at all (N = all pool records) | {nn(s['records_excluded_all'])} |",
              f"| Null-label records (screened, not scored) | {nn(s['null_label_records'])} |",
              f"| Records without abstract | {nn(s['no_abstract_records'])}; excluded {s['no_abstract_records']['excluded']}, "
              f"of which includes {s['no_abstract_records']['includes_excluded']} |", ""]
    for m in s["landmark_misses"]["misses"]:
        lines.append(f"- LANDMARK MISS: {m['review_id']}, record {m['record_id']}, PMID {m['pmid']}")
    if s["defect_report"]:
        lines += ["", f"**{s['defect_report']}**"]
    return "\n".join(lines) + "\n"


# ---- main ----
def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--l2-config", required=True)
    ap.add_argument("--l1-weights", default="")
    ap.add_argument("--l1-threshold", type=float, default=None)
    ap.add_argument("--landmarks")
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rct-filtered", dest="rct_filtered", action="store_true",
                   help="pools came from RCT-filtered searches: Gate 1 not applicable (D3)")
    g.add_argument("--unfiltered", dest="rct_filtered", action="store_false",
                   help="pools came from unfiltered searches: Gate 1 runs at the frozen D3 threshold")
    ap.add_argument("--verbatim-criteria", default="")
    ap.add_argument("--l3-budget", type=int, default=100, help="L3 allowance PER REVIEW (runs are per review)")
    ap.add_argument("--l3-mode", choices=["audit", "adjudicate"], default="audit")
    ap.add_argument("--repo", default=str(ROOT), help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def preflight(a):
    """Every refusal path. Returns (test reviews, criteria, manifest inputs)."""
    if not a.rct_filtered and (not a.l1_weights or a.l1_threshold is None):
        raise Refused("--unfiltered runs Gate 1: --l1-weights and --l1-threshold (frozen D3 value) are required")
    freeze = check_protocol_freeze()
    clean, dirty = git_is_clean(a.repo)
    if not clean:
        raise Refused(f"working tree is not clean:\n{dirty}")
    head = git_head(a.repo)
    l2 = check_l2_config(a.l2_config, a.repo)
    test = check_split(a.split)
    pools = check_pools(a.pools, test, a.rct_filtered)
    crit = load_criteria(a.criteria, set(test))
    if a.landmarks and not Path(a.landmarks).is_file():
        raise Refused(f"landmarks file not found: {a.landmarks}")
    inputs = {
        "split_name": SPLIT_NAME, "git_head": head, "protocol_freeze": freeze,
        "split": {"path": str(a.split), "sha256": sha256_file(a.split), "n_reviews": len(test)},
        "l2_config": l2, "rct_filtered": a.rct_filtered,
        "l1": None if a.rct_filtered else {"weights": a.l1_weights, "threshold": a.l1_threshold},
        "criteria": {"path": str(a.criteria), "sha256": sha256_file(a.criteria)},
        "verbatim_criteria": None if not a.verbatim_criteria else
            {"path": a.verbatim_criteria, "sha256": sha256_file(a.verbatim_criteria)},
        "landmarks": None if not a.landmarks else {"path": str(a.landmarks), "sha256": sha256_file(a.landmarks)},
        "l3": {"mode": a.l3_mode, "budget": a.l3_budget, "budget_scope": "per review"},
        "pools": {"dir": str(a.pools), "reviews": pools},
        "labels_stripped_before_screening": True,
    }
    return test, crit, inputs


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(a, pipeline_factory=default_pipeline_factory) -> int:
    test, crit, inputs = preflight(a)
    out = Path(a.out)
    man_path = out / "manifest.json"
    if man_path.is_file():
        old = json.loads(man_path.read_text(encoding="utf-8"))
        if old.get("inputs") != inputs:
            raise Refused(f"{man_path} records different inputs; use a fresh --out to start a new run")
        manifest = old
    else:
        manifest = {"inputs": inputs, "status": "started"}
    write_json(man_path, manifest)                    # identity on disk BEFORE anything is scored
    config = build_config(a)
    screen_fn = pipeline_factory(config, required_layers(a.rct_filtered))
    manifest["layers_loaded"] = getattr(screen_fn, "layer_names", None)
    write_json(man_path, manifest)
    for i, rid in enumerate(test, 1):
        f = pool_file(Path(a.pools), rid)
        recs = list(read_jsonl(f, Record))
        keys = {r.key for r in recs}
        dpath = _decisions_path(out, rid)
        if dpath.is_file():
            _check_complete(dpath, rid, keys)
            print(f"{i}/{len(test)} {rid}: done (resumed)", flush=True)
            continue
        decisions = screen_fn([replace(r, label=None) for r in recs], crit[rid])
        if {(d.review_id, d.record_id) for d in decisions if d.layer == "COMBINE"} != keys:
            raise RuntimeError(f"{rid}: pipeline did not return one COMBINE decision per record")
        write_jsonl(dpath, decisions)                 # atomic (tmp + replace): a file present is complete
        print(f"{i}/{len(test)} {rid}: {len(recs)} records screened", flush=True)
    all_dec = out / "decisions.jsonl"
    write_jsonl(all_dec, (d for rid in test for d in read_jsonl(_decisions_path(out, rid), Decision)))
    report = bench_eval.evaluate(a.pools, all_dec, a.split, SPLIT_NAME, a.landmarks)
    routes = final_routes(read_jsonl(all_dec, Decision))
    summary = summarise(report, a.pools, test, routes)
    manifest.update({"status": "complete", "decisions_sha256": sha256_file(all_dec)})
    write_json(man_path, manifest)
    write_json(out / "report.json", {"summary": summary, "evaluation": report, "manifest": manifest})
    (out / "report.md").write_text(render(summary, manifest) + "\n" + bench_eval.render_markdown(report),
                                   encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


def main(argv=None, pipeline_factory=default_pipeline_factory) -> int:
    a = parse(argv)
    try:
        return run(a, pipeline_factory)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except PermissionError as exc:                    # srs.bench.evaluate's own test gate
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())

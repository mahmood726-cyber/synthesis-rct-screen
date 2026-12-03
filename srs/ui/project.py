"""Project state for the local adjudication UI. Everything lives in one folder:

    state.json        criteria, upload info, run status, prior-review check, audit, sign-offs
    records.jsonl     imported records (validated)
    decisions.jsonl   append-only decision log (machine layers + every human action)
    prior_refs.jsonl  reference lists of previous reviews
    exports/          export bundle

Restarting the server on the same folder resumes exactly where it stopped. All
business rules (what blocks sign-off, what the queue is) live here, not in the HTTP layer.
"""
from __future__ import annotations

import inspect
import json
import re
import secrets
import random
import threading
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

from srs.io.csvio import load_csv
from srs.io.export import (PRIOR_MATCH_FLAG, adjudication_label, counts, export_bundle, human_decision,
                           statuses)
from srs.io.ris import load_ris
from srs.layers.base import make, now_utc
from srs.records import Criteria, Decision, Record, read_jsonl, write_jsonl
from srs.ui import runconfig

PRIOR_MODEL = "srs.ui.prior_match v1 (exact DOI / PMID / normalised-title match)"


def parse_upload(filename: str, data: bytes, review_id: str, mapping: Optional[dict] = None):
    """-> (records, warnings). Chooses the parser from the extension, then the content."""
    name = (filename or "").lower()
    head = data[:4096].decode("utf-8", errors="ignore").lstrip("﻿")
    is_ris = name.endswith((".ris", ".nbib", ".txt", ".enw")) or re.match(r"^\s*(TY  -|PMID-)", head)
    if is_ris and not name.endswith((".csv", ".tsv")):
        return load_ris(data, review_id, source=filename)
    recs, warns, used = load_csv(data, review_id, mapping=mapping, source=filename)
    warns.insert(0, "column mapping used: " + ", ".join(f"{k}={v}" for k, v in sorted(used.items())))
    return recs, warns


def parse_mapping(text: str) -> Optional[dict]:
    """'title=Heading; abstract=Body' -> {'title': 'Heading', 'abstract': 'Body'}"""
    if not text or not text.strip():
        return None
    out = {}
    for part in re.split(r"[;\n]", text):
        if part.strip():
            if "=" not in part:
                raise ValueError(f"mapping entry {part.strip()!r} must look like field=Column")
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def load_pipeline(fake: bool):
    """-> (screen, module, name). Fails loudly if the real pipeline is absent."""
    if fake:
        from srs.ui import fake_pipeline as mod
        return mod.screen, mod, "FAKE demo pipeline (srs.ui.fake_pipeline)"
    try:
        from srs import pipeline as mod
    except ImportError as e:
        raise RuntimeError("srs.pipeline is not available in this checkout; start the UI with "
                           "--fake-pipeline only for a demo") from e
    return mod.screen, mod, "srs.pipeline"


class Project:
    def __init__(self, folder, *, fake_pipeline: bool = False,
                 pipeline_settings: Optional[runconfig.PipelineSettings] = None):
        self.settings = (pipeline_settings or runconfig.PipelineSettings()).validate()
        if fake_pipeline and self.settings.configured:
            raise ValueError("--fake-pipeline cannot be combined with real pipeline settings "
                             "(--l1-weights/--l1-threshold/--l2-config/...)")
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fake = fake_pipeline
        # what WILL run, shown before the run (weights are hashed at run start, not on every poll)
        self.configured = (None if fake_pipeline else
                           self._describe(hash_weights=False))
        self.lock = threading.RLock()
        self.state = self._load_state()
        self.records: list[Record] = (list(read_jsonl(self.dir / "records.jsonl", Record))
                                      if (self.dir / "records.jsonl").exists() else [])
        self.decisions: list[Decision] = (list(read_jsonl(self.dir / "decisions.jsonl", Decision))
                                          if (self.dir / "decisions.jsonl").exists() else [])
        if self.state.get("run", {}).get("status") == "running":
            # the server died mid-run: the partial run is not trusted
            self.state["run"]["status"] = "interrupted"
            self.state["run"]["error"] = "server stopped during the run; start a new project to re-run"
            self._save_state()

    # ------------------------------------------------------------ persistence
    def _load_state(self) -> dict:
        p = self.dir / "state.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"review_id": "review", "created_utc": now_utc(), "criteria": None, "upload": None,
                "run": {"status": "not_started"}, "prior": {"status": None, "files": []},
                "audit": None, "escalated": False, "signoffs": []}

    def _save_state(self) -> None:
        p = self.dir / "state.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def _append(self, ds: list[Decision]) -> None:
        with open(self.dir / "decisions.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            for d in ds:
                d.validate()
                fh.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
        self.decisions.extend(ds)

    # ------------------------------------------------------------ steps
    def upload(self, filename: str, data: bytes, mapping_text: str = "") -> dict:
        with self.lock:
            if self.decisions:
                raise ValueError("records cannot be replaced after screening has run; use a new project folder")
            rid = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename or "upload").stem)[:60] or "review"
            recs, warns = parse_upload(filename, data, rid, parse_mapping(mapping_text))
            if not recs:
                raise ValueError("no records found in the file: " + "; ".join(warns))
            write_jsonl(self.dir / "records.jsonl", recs)
            self.records = recs
            self.state["review_id"] = rid
            self.state["upload"] = {"filename": filename, "n": len(recs), "warnings": warns[:200],
                                    "n_warnings": len(warns), "utc": now_utc()}
            if self.state.get("criteria"):
                self.state["criteria"]["review_id"] = rid
            self._save_state()
            return self.state["upload"]

    def set_criteria(self, data: dict) -> dict:
        with self.lock:
            if self.decisions:
                raise ValueError("criteria are frozen once screening has run")
            c = Criteria(review_id=self.state["review_id"],
                         **{k: str(data.get(k, "") or "").strip() for k in
                            ("question", "population", "intervention", "comparator", "outcomes", "other")},
                         design=str(data.get("design") or "RCT"), source="entered in UI")
            c.validate()
            if not (c.population or c.intervention or c.question):
                raise ValueError("enter at least a question, population or intervention")
            self.state["criteria"] = asdict(c)
            self._save_state()
            return self.state["criteria"]

    def criteria(self) -> Optional[Criteria]:
        c = self.state.get("criteria")
        return Criteria(**c) if c else None

    def start_run(self, background: bool = True) -> dict:
        with self.lock:
            if not self.records:
                raise ValueError("upload records first")
            if not self.state.get("criteria"):
                raise ValueError("enter criteria first")
            if self.state["run"].get("status") in ("running", "done"):
                raise ValueError(f"run already {self.state['run']['status']}")
            if self.state["run"].get("status") in ("failed", "interrupted") and self.decisions:
                raise ValueError("a previous run wrote decisions; start a new project folder to re-run")
            self.state["run"] = {"status": "running", "started_utc": now_utc(), "done": 0,
                                 "total": len(self.records), "stage": "starting"}
            self._save_state()
        if background:
            threading.Thread(target=self._run, daemon=True).start()
        else:
            self._run()
        return self.state["run"]

    def _progress(self, done, total, stage=""):
        with self.lock:
            self.state["run"].update({"done": int(done), "total": int(total), "stage": str(stage)[:80]})

    def _describe(self, hash_weights: bool) -> Optional[dict]:
        try:
            from srs import pipeline as mod
        except ImportError:
            return None
        return runconfig.describe(self.settings, mod, hash_weights=hash_weights)

    def _run(self) -> None:
        try:
            screen, mod, name = load_pipeline(self.fake)
            crit = self.criteria()
            kwargs = {}
            desc, load_warns = None, []
            if self.fake:
                thresholds = getattr(mod, "THRESHOLDS", None)
            else:
                # the frozen D3/D4 configuration goes through the pipeline's own
                # frozen_thresholds/load_l1/load_l2_config; nothing is defaulted here
                self._progress(0, len(self.records), "loading gates")
                desc = runconfig.describe(self.settings, mod, hash_weights=True)
                config = runconfig.pipeline_config(self.settings, mod)
                layers, desc["layers"], load_warns = runconfig.build_layers(self.settings, mod, config)
                kwargs.update(layers=layers, config=config)
                thresholds = runconfig.flat_thresholds(desc)
                screen = mod.screen
                with self.lock:
                    self.state["run"]["pipeline_config"] = desc
                self._progress(0, len(self.records), "screening")
            params = inspect.signature(screen).parameters
            if "progress" in params:
                kwargs["progress"] = self._progress
            ds = screen(list(self.records), crit, **kwargs)
            warns = load_warns + self._check_output(ds)
            with self.lock:
                self._append(ds)
                self.state["run"].update({"status": "done", "finished_utc": now_utc(), "pipeline": name,
                                          "thresholds": thresholds, "warnings": warns,
                                          "done": len(self.records), "stage": "finished"})
                self._save_state()
        except Exception as e:  # noqa: BLE001 - any failure is shown, nothing is excluded
            with self.lock:
                self.state["run"].update({"status": "failed", "error": f"{type(e).__name__}: {e}",
                                          "trace": traceback.format_exc()[-2000:]})
                self._save_state()

    def _check_output(self, ds: list) -> list:
        """Validate the pipeline output. Problems are reported; missing COMBINE -> HUMAN (fail closed)."""
        warns = []
        keys = {r.record_id for r in self.records}
        for d in ds:
            if not isinstance(d, Decision):
                raise RuntimeError(f"pipeline returned a {type(d).__name__}, not a Decision")
            d.validate()
            if d.layer == "HUMAN":
                raise RuntimeError("pipeline emitted a HUMAN-layer decision")
            if d.record_id not in keys:
                raise RuntimeError(f"pipeline returned a decision for unknown record {d.record_id!r}")
        comb: dict = {}
        for d in ds:
            if d.layer == "COMBINE":
                comb.setdefault(d.record_id, []).append(d.route)
        missing = keys - set(comb)
        if missing:
            warns.append(f"{len(missing)} of {len(keys)} records had no COMBINE decision and are routed to a "
                         "human (fail-closed)")
        multi = [k for k, v in comb.items() if len(v) > 1]
        if multi:
            warns.append(f"{len(multi)} records had more than one COMBINE decision; any HUMAN wins")
        return warns

    # ------------------------------------------------------------ status / queue
    def status(self) -> dict:
        return statuses(self.records, self.decisions)

    def queue_ids(self, st=None) -> list:
        st = st or self.status()
        esc = self.state.get("escalated")
        return [rid for rid, s in st.items() if s.effective_auto == "HUMAN" or (esc and s.effective_auto == "EXCLUDE")]

    def queue(self) -> list:
        st = self.status()
        out = []
        for rid in self.queue_ids(st):
            s = st[rid]
            r = s.record
            out.append({
                "record_id": rid, "title": r.title, "abstract": r.abstract, "year": r.year, "doi": r.doi,
                "pmid": r.pmid, "journal": r.journal, "pub_types": r.pub_types,
                "auto_route": s.auto_route, "recovered": s.recovered,
                "escalated_from_exclude": s.effective_auto == "EXCLUDE",
                "layers": [{"layer": d.layer, "route": d.route, "score": d.score, "reason": d.reason,
                            "flags": d.flags, "model": d.model} for d in s.layers],
                "adjudication": s.adjudication,
                "adjudicated_by": s.last_human.actor if s.last_human else None,
            })
        return out

    def adjudicate(self, record_id: str, label: str, actor: str, note: str = "") -> dict:
        with self.lock:
            st = self.status()
            if record_id not in st:
                raise ValueError(f"unknown record {record_id!r}")
            if record_id not in self.queue_ids(st):
                raise ValueError("record is not in the adjudication queue")
            d = human_decision(st[record_id].record, label, actor, note=note)
            self._append([d])
            return {"record_id": record_id, "adjudication": label}

    # ------------------------------------------------------------ previous reviews (L4 input)
    def add_prior(self, filename: str, data: bytes, mapping_text: str = "") -> dict:
        with self.lock:
            if self.state["run"].get("status") != "done":
                raise ValueError("run screening before the previous-reviews check")
            refs, warns = parse_upload(filename, data, "prior:" + Path(filename or "prior").stem,
                                       parse_mapping(mapping_text))
            if not refs:
                raise ValueError("no references found in the file: " + "; ".join(warns))
            p = self.dir / "prior_refs.jsonl"
            old = list(read_jsonl(p, Record)) if p.exists() else []
            write_jsonl(p, old + refs)
            matches = self._match_prior(refs, filename)
            self.state["prior"]["files"].append({"filename": filename, "n": len(refs), "matches": len(matches),
                                                 "warnings": warns[:50], "utc": now_utc()})
            self._save_state()
            return {"n_refs": len(refs), "matched": matches}

    def _match_prior(self, refs: list[Record], filename: str) -> list:
        dois = {r.doi.lower() for r in refs if r.doi}
        pmids = {r.pmid for r in refs if r.pmid}
        titles = {_norm_title(r.title) for r in refs if len(_norm_title(r.title)) >= 20}
        st = self.status()
        new = []
        matched = []
        for rid, s in st.items():
            r = s.record
            how = ("doi" if r.doi and r.doi.lower() in dois else
                   "pmid" if r.pmid and r.pmid in pmids else
                   "title" if _norm_title(r.title) in titles else None)
            if not how:
                continue
            if any(PRIOR_MATCH_FLAG in d.flags for d in s.layers):
                continue
            new.append(make(r, "L4_recovery", "HUMAN",
                            reason=f"cited in previous review reference list {filename} (match by {how})",
                            flags=[PRIOR_MATCH_FLAG], model=PRIOR_MODEL))
            matched.append({"record_id": rid, "by": how, "was_auto_excluded": s.effective_auto == "EXCLUDE"})
        if new:
            self._append(new)
        return matched

    def finish_prior(self, actor: str, skipped: bool, note: str = "") -> dict:
        with self.lock:
            if not (actor or "").strip():
                raise ValueError("name required")
            if not skipped and not self.state["prior"]["files"]:
                raise ValueError("upload at least one reference list, or mark the check as not applicable")
            self.state["prior"].update({"status": "skipped" if skipped else "done", "by": actor.strip(),
                                        "note": note.strip()[:500], "utc": now_utc()})
            self._save_state()
            return self.state["prior"]

    # ------------------------------------------------------------ audit of auto-excluded records
    def start_audit(self, auditor: str, n: int) -> dict:
        with self.lock:
            auditor = (auditor or "").strip()
            if not auditor:
                raise ValueError("auditor name required")
            if self.state.get("audit"):
                raise ValueError("an audit has already been drawn for this project")
            st = self.status()
            pending = [rid for rid in self.queue_ids(st) if st[rid].adjudication is None]
            if pending:
                raise ValueError(f"adjudicate the queue first ({len(pending)} records left)")
            reviewers = {s.human.actor for s in st.values() if s.human}
            if auditor in reviewers:
                raise ValueError("the auditor must be a different person from the screening reviewer(s)")
            pop = [rid for rid, s in st.items() if s.final == "auto_exclude"]
            n = max(1, min(int(n), len(pop))) if pop else 0
            seed = secrets.randbits(32)
            sample = random.Random(seed).sample(pop, n) if n else []
            self.state["audit"] = {"auditor": auditor, "requested": n, "seed": seed, "population": len(pop),
                                   "sample": sample, "utc": now_utc()}
            self._save_state()
            return self.audit_info()

    def audit_info(self) -> Optional[dict]:
        a = self.state.get("audit")
        if not a:
            return None
        st = self.status()
        items = []
        done = includes = 0
        for rid in a["sample"]:
            s = st[rid]
            lab = adjudication_label(s.audit) if s.audit else None
            done += lab is not None
            includes += lab == "include"
            r = s.record
            items.append({"record_id": rid, "title": r.title, "abstract": r.abstract, "year": r.year,
                          "journal": r.journal, "audit": lab,
                          "layers": [{"layer": d.layer, "route": d.route, "score": d.score, "reason": d.reason,
                                      "flags": d.flags, "model": d.model} for d in s.layers]})
        return {**{k: a[k] for k in ("auditor", "seed", "population", "sample", "utc")},
                "done": done, "includes": includes, "items": items}

    def audit_decide(self, record_id: str, label: str, actor: str) -> dict:
        with self.lock:
            a = self.state.get("audit")
            if not a or record_id not in a["sample"]:
                raise ValueError("record is not in the audit sample")
            if (actor or "").strip() != a["auditor"]:
                raise ValueError("only the named auditor can record audit decisions")
            rec = self.status()[record_id].record
            self._append([human_decision(rec, label, actor, audit=True)])
            return {"record_id": record_id, "audit": label}

    def escalate(self, actor: str) -> dict:
        with self.lock:
            if not (actor or "").strip():
                raise ValueError("name required")
            self.state["escalated"] = True
            self.state["escalated_by"] = {"name": actor.strip(), "utc": now_utc()}
            self._save_state()
            return {"escalated": True}

    # ------------------------------------------------------------ sign-off
    def blockers(self) -> list:
        b = []
        if self.state["run"].get("status") != "done":
            b.append("screening has not finished")
            return b
        st = self.status()
        pending = [rid for rid in self.queue_ids(st) if st[rid].adjudication is None]
        if pending:
            b.append(f"{len(pending)} record(s) in the queue are not adjudicated")
        if not self.state["prior"].get("status"):
            b.append("previous-reviews check not completed (upload reference lists or mark not applicable)")
        a = self.audit_info()
        if a:
            if a["done"] < len(a["sample"]):
                b.append(f"audit incomplete: {a['done']} of {len(a['sample'])} sampled records reviewed")
            if a["includes"]:
                unresolved = [rid for rid, s in st.items() if s.final == "auto_exclude"]
                if not self.state.get("escalated") or unresolved:
                    b.append(f"AUDIT FOUND {a['includes']} INCLUDE(S) among automatically excluded records: "
                             "automatic exclusion is not safe for this review. Escalate and adjudicate every "
                             f"auto-excluded record ({len(unresolved)} left) before sign-off")
        return b

    def signoff(self, name: str, role: str = "reviewer") -> dict:
        with self.lock:
            name = (name or "").strip()
            if not name:
                raise ValueError("reviewer name required")
            if role not in ("reviewer", "auditor"):
                raise ValueError("role must be reviewer or auditor")
            b = self.blockers()
            if b:
                raise PermissionError("cannot sign off: " + "; ".join(b))
            a = self.state.get("audit")
            if role == "auditor" and (not a or a["auditor"] != name):
                raise ValueError("only the named auditor can sign off as auditor")
            if role == "reviewer" and a and a["auditor"] == name:
                raise ValueError("the auditor cannot also sign off as the screening reviewer")
            c = counts(self.status())
            what = (f"{c['records']} records: {c['include']} include, {c['exclude']} exclude, {c['unsure']} "
                    f"unsure by a human; {c['auto_exclude']} excluded automatically; "
                    f"{c['human_overridden']} machine exclusions overridden; decisions logged: {len(self.decisions)}")
            if a:
                ai = self.audit_info()
                what += f"; audit {ai['done']}/{len(ai['sample'])} sampled, {ai['includes']} include(s)"
            so = {"name": name, "role": role, "utc": now_utc(), "what": what}
            self.state["signoffs"].append(so)
            self._save_state()
            return so

    def export(self) -> dict:
        with self.lock:
            if not any(s["role"] == "reviewer" for s in self.state["signoffs"]):
                raise PermissionError("a reviewer must sign off before export")
            b = self.blockers()
            if b:
                raise PermissionError("state changed since sign-off: " + "; ".join(b))
            return export_bundle(self.dir / "exports", self.records, self.decisions, criteria=self.criteria(),
                                 thresholds=self.state["run"].get("thresholds"), signoffs=self.state["signoffs"],
                                 audit=self.audit_info(), pipeline_name=self.state["run"].get("pipeline", ""))

    # ------------------------------------------------------------ summary for the page
    def summary(self) -> dict:
        with self.lock:
            st = self.status()
            q = self.queue_ids(st)
            a = self.audit_info()
            return {
                "review_id": self.state["review_id"], "upload": self.state.get("upload"),
                "criteria": self.state.get("criteria"),
                "run": {k: v for k, v in self.state["run"].items() if k != "trace"},
                "counts": counts(st) if self.decisions else None,
                "queue_total": len(q), "queue_pending": sum(st[r].adjudication is None for r in q),
                "prior": self.state["prior"], "escalated": self.state.get("escalated", False),
                "audit": None if not a else {k: a[k] for k in ("auditor", "population", "done", "includes", "seed")}
                | {"n": len(a["sample"])},
                "blockers": self.blockers(), "signoffs": self.state["signoffs"],
                "fake_pipeline": self.fake,
                "pipeline_config": self.configured,
            }

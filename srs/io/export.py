"""Record status (auto route + human adjudication) and the export bundle.

Human adjudications are stored as ordinary Decisions with layer="HUMAN":
    include -> route HUMAN, flags ["adjudication:include"]
    unsure  -> route HUMAN, flags ["adjudication:unsure"]
    exclude -> route EXCLUDE, flags ["adjudication:exclude"]
An audit of an auto-excluded record additionally carries the flag "audit".
(The Decision contract has no INCLUDE route; see the report's proposed contract changes.)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from srs.io.csvio import write_csv
from srs.io.ris import write_ris
from srs.layers.base import now_utc
from srs.records import Decision, Record

ADJ_LABELS = ("include", "exclude", "unsure")
PRIOR_MATCH_FLAG = "prior_review_match"


def human_decision(rec: Record, label: str, actor: str, *, note: str = "", audit: bool = False,
                   protocol_sha: str = "") -> Decision:
    if label not in ADJ_LABELS:
        raise ValueError(f"adjudication must be one of {ADJ_LABELS}, got {label!r}")
    actor = (actor or "").strip()
    if not actor:
        raise ValueError("a reviewer name is required for every human decision")
    flags = [f"adjudication:{label}"] + (["audit"] if audit else [])
    reason = f"human {'audit ' if audit else ''}{label}" + (f": {note.strip()}" if note and note.strip() else "")
    d = Decision(review_id=rec.review_id, record_id=rec.record_id, layer="HUMAN",
                 route="EXCLUDE" if label == "exclude" else "HUMAN", reason=reason[:500], flags=flags,
                 model="", protocol_sha=protocol_sha, created_utc=now_utc(), actor=actor)
    d.validate()
    return d


def adjudication_label(d: Decision) -> Optional[str]:
    for f in d.flags:
        if f.startswith("adjudication:"):
            return f.split(":", 1)[1]
    return None


@dataclass
class Status:
    record: Record
    combine: Optional[Decision] = None
    layers: list = field(default_factory=list)       # all non-HUMAN decisions, in log order
    recovered: bool = False
    human: Optional[Decision] = None                 # latest non-audit human decision
    audit: Optional[Decision] = None                 # latest audit decision

    @property
    def auto_route(self) -> str:
        """COMBINE route; a record with no COMBINE decision is HUMAN (fail closed)."""
        return self.combine.route if self.combine else "HUMAN"

    @property
    def effective_auto(self) -> str:
        return "HUMAN" if (self.auto_route == "HUMAN" or self.recovered) else "EXCLUDE"

    @property
    def adjudication(self) -> Optional[str]:
        if self.human:
            return adjudication_label(self.human)
        if self.audit:
            return adjudication_label(self.audit)
        return None

    @property
    def final(self) -> str:
        """include | exclude | unsure | auto_exclude | pending"""
        a = self.adjudication
        if a:
            return a
        return "auto_exclude" if self.effective_auto == "EXCLUDE" else "pending"

    @property
    def overridden(self) -> bool:
        return self.auto_route == "EXCLUDE" and self.final in ("include", "unsure")

    @property
    def last_human(self) -> Optional[Decision]:
        return self.human or self.audit


def statuses(records: list[Record], decisions: Iterable[Decision]) -> dict:
    st = {r.record_id: Status(r) for r in records}
    for d in decisions:
        s = st.get(d.record_id)
        if s is None:
            continue
        if d.layer == "HUMAN":
            if "audit" in d.flags:
                s.audit = d
            else:
                s.human = d
        else:
            s.layers.append(d)
            if d.layer == "COMBINE" and (s.combine is None or d.route == "HUMAN"):
                s.combine = d          # conflicting COMBINE decisions: any HUMAN wins (fail closed)
            if d.layer == "L4_recovery" and d.route == "HUMAN" and PRIOR_MATCH_FLAG in d.flags:
                s.recovered = True
    return st


DATASET_HEADER = ["record_id", "title", "abstract", "year", "doi", "pmid", "journal", "auto_route",
                  "recovered_by_prior_reviews", "final_decision", "human_overridden", "adjudicated_by",
                  "adjudicated_utc", "audited_by", "auto_reason", "flags"]


def dataset_rows(st: dict) -> list[list]:
    rows = []
    for s in st.values():
        r = s.record
        flags = sorted({f for d in s.layers for f in d.flags})
        rows.append([r.record_id, r.title, r.abstract or "", r.year or "", r.doi or "", r.pmid or "",
                     r.journal or "", s.auto_route, "yes" if s.recovered else "", s.final,
                     "yes" if s.overridden else "",
                     s.last_human.actor if s.last_human else "",
                     s.last_human.created_utc if s.last_human else "",
                     s.audit.actor if s.audit else "",
                     s.combine.reason if s.combine else "no COMBINE decision (fail-closed to HUMAN)",
                     ";".join(flags)])
    return rows


def counts(st: dict) -> dict:
    c = {"records": len(st), "auto_HUMAN": 0, "auto_EXCLUDE": 0, "no_combine_decision": 0,
         "recovered_by_prior_reviews": 0, "include": 0, "exclude": 0, "unsure": 0,
         "auto_exclude": 0, "pending": 0, "human_overridden": 0, "audited": 0}
    for s in st.values():
        c["auto_" + s.auto_route] += 1
        c["no_combine_decision"] += s.combine is None
        c["recovered_by_prior_reviews"] += s.recovered
        c[s.final] += 1
        c["human_overridden"] += s.overridden
        c["audited"] += s.audit is not None
    return c


def _md(v) -> str:
    return str(v).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def declaration_md(st: dict, decisions: list[Decision], *, criteria=None, thresholds=None,
                   signoffs: Iterable[dict] = (), audit: Optional[dict] = None,
                   pipeline_name: str = "") -> str:
    models: dict = {}
    shas = set()
    for d in decisions:
        if d.layer != "HUMAN":
            models.setdefault(d.layer, set()).add(d.model or "(not recorded)")
        if d.protocol_sha:
            shas.add(d.protocol_sha)
    c = counts(st)
    L = ["# AI-use declaration", "",
         f"Generated {now_utc()} by Synthesis-RCT-Screen (research prototype).", "",
         "Machine screening only ever routed records to EXCLUDE or to a human (HUMAN). "
         "No record was included automatically; every HUMAN-routed record was adjudicated by a person.", ""]
    if pipeline_name:
        L += [f"Pipeline: {_md(pipeline_name)}", ""]
    L += ["## Models and versions", "", "| Layer | Model / version |", "|---|---|"]
    for layer in sorted(models):
        L.append(f"| {layer} | {_md('; '.join(sorted(models[layer])))} |")
    if not models:
        L.append("| (none) | no machine decisions in the log |")
    L += ["", "## Protocol", "",
          f"Protocol SHA(s) recorded on decisions: {', '.join(sorted(shas)) if shas else 'NOT RECORDED'}", ""]
    L += ["## Thresholds", ""]
    if thresholds:
        for k, v in sorted(thresholds.items()):
            L.append(f"- {_md(k)}: {_md(v)}")
    else:
        L.append("- NOT RECORDED by the pipeline for this run")
    if criteria is not None:
        L += ["", "## Eligibility criteria used", ""]
        for k in ("question", "population", "intervention", "comparator", "outcomes", "design", "other"):
            v = getattr(criteria, k, "")
            if v:
                L.append(f"- {k}: {_md(v)}")
    L += ["", "## Counts", "",
          f"- Records screened: {c['records']}",
          f"- Routed HUMAN by the machine: {c['auto_HUMAN']} of {c['records']}"
          f" (including {c['no_combine_decision']} with no machine decision, routed HUMAN fail-closed)",
          f"- Routed EXCLUDE by the machine: {c['auto_EXCLUDE']} of {c['records']}",
          f"- Re-routed to a human by the previous-reviews check: {c['recovered_by_prior_reviews']}",
          f"- Human decisions: include {c['include']}, exclude {c['exclude']}, unsure {c['unsure']}",
          f"- Machine exclusions overridden by a human (include/unsure): {c['human_overridden']}",
          f"- Excluded automatically and never seen by a human: {c['auto_exclude']}",
          f"- Still pending: {c['pending']}"]
    if audit:
        L += ["", "## Audit of automatic exclusions", "",
              f"- Auditor: {_md(audit.get('auditor', ''))}",
              f"- Sample: {audit.get('done', 0)} of {len(audit.get('sample', []))} sampled records reviewed, "
              f"drawn with seed {audit.get('seed')} from {audit.get('population', '?')} auto-excluded records",
              f"- Includes found in sample: {audit.get('includes', 0)}"]
    L += ["", "## Sign-offs", ""]
    so = list(signoffs)
    if so:
        L += ["| Who | Role | When (UTC) | What |", "|---|---|---|---|"]
        for s in so:
            L.append(f"| {_md(s.get('name'))} | {_md(s.get('role'))} | {_md(s.get('utc'))} | {_md(s.get('what'))} |")
    else:
        L.append("None.")
    return "\n".join(L) + "\n"


def export_bundle(out_dir, records: list[Record], decisions: list[Decision], *, criteria=None,
                  thresholds=None, signoffs: Iterable[dict] = (), audit=None, pipeline_name="") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = statuses(records, decisions)
    write_csv(out / "screened.csv", DATASET_HEADER, dataset_rows(st))
    notes = {}
    for s in st.values():
        n = [f"SRS final_decision={s.final}", f"SRS auto_route={s.auto_route}"]
        if s.last_human:
            n.append(f"SRS adjudicated_by={s.last_human.actor} at {s.last_human.created_utc}")
        notes[s.record.record_id] = n
    write_ris(out / "screened.ris", records, notes)
    with open(out / "decision_log.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for d in decisions:
            fh.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
    so = list(signoffs)
    (out / "ai_use_declaration.md").write_text(
        declaration_md(st, decisions, criteria=criteria, thresholds=thresholds, signoffs=so, audit=audit,
                       pipeline_name=pipeline_name), encoding="utf-8", newline="\n")
    (out / "signoffs.json").write_text(json.dumps(so, indent=2, ensure_ascii=False), encoding="utf-8",
                                       newline="\n")
    return {"dir": str(out), "files": ["screened.csv", "screened.ris", "decision_log.jsonl",
                                       "ai_use_declaration.md", "signoffs.json"], "counts": counts(st)}

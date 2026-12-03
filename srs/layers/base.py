"""Shared layer contract. Every layer (L1..L4) implements `Layer`.

Rules every layer must obey (tests in tests/test_layer_contract.py):
  * returns exactly one Decision per input record, same review_id/record_id
  * route is EXCLUDE or HUMAN, never anything else; INCLUDE is never automatic
  * a record whose abstract is None is NEVER excluded by L2 or L3 (flag "missing_abstract")
  * any internal error, timeout or unparseable model output -> HUMAN with a flag, never EXCLUDE
  * score, if given, is the layer's probability that the record is relevant (0..1)
"""
from __future__ import annotations

import time
from typing import Iterable, Protocol

from srs.records import Criteria, Decision, Record


class Layer(Protocol):
    name: str          # one of srs.records.LAYERS
    model: str         # model id + version string, logged on every decision

    def decide(self, records: list[Record], criteria: Criteria) -> list[Decision]:
        ...


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make(rec: Record, layer: str, route: str, *, score=None, reason="", flags: Iterable[str] = (),
         model="", protocol_sha="") -> Decision:
    d = Decision(review_id=rec.review_id, record_id=rec.record_id, layer=layer, route=route,
                 score=None if score is None else float(score), reason=reason, flags=list(flags),
                 model=model, protocol_sha=protocol_sha, created_utc=now_utc(), actor="auto")
    d.validate()
    return d


def fail_closed(rec: Record, layer: str, why: str, model: str = "") -> Decision:
    """The only correct response to an error inside a layer."""
    return make(rec, layer, "HUMAN", reason=f"error: {why}"[:300], flags=["layer_error"], model=model)


def check_contract(records: list[Record], decisions: list[Decision], layer: str) -> None:
    """Raise if a layer broke the contract. Called by the combiner on every layer output."""
    want = [r.key for r in records]
    got = [(d.review_id, d.record_id) for d in decisions]
    if sorted(want) != sorted(got) or len(got) != len(set(got)):
        raise RuntimeError(f"{layer}: decisions do not match records one-to-one "
                           f"({len(got)} decisions for {len(want)} records)")
    by = {r.key: r for r in records}
    for d in decisions:
        d.validate()
        if d.layer != layer:
            raise RuntimeError(f"{layer}: decision labelled {d.layer}")
        if (layer in ("L2_pico", "L3_llm") and d.route == "EXCLUDE"
                and by[(d.review_id, d.record_id)].abstract is None):
            raise RuntimeError(f"{layer}: excluded a record with no abstract ({d.record_id})")

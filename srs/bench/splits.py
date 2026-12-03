"""Deterministic, review-level splits as defined in protocol/protocol.yaml."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parents[2] / "protocol"
SALT = "srs-2026-12-01"          # must equal protocol.yaml split_salt (tested)
N_CALIBRATION = 6                # must equal protocol.yaml splits.synergy.n_calibration (tested)


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def synergy_split(names: list) -> dict:
    names = sorted(set(names))
    if len(names) <= N_CALIBRATION:
        raise ValueError(f"need more than {N_CALIBRATION} SYNERGY reviews, got {len(names)}")
    ranked = sorted(names, key=lambda n: _h(f"{SALT}:{n}"))
    cal = sorted(ranked[:N_CALIBRATION])
    test = sorted(ranked[N_CALIBRATION:])
    return {"salt": SALT, "n_total": len(names), "calibration": cal, "test": test}


def corpus_split(corpus: str, review_id: str) -> str:
    score = int(_h(f"{SALT}:{corpus}:{review_id}")[:8], 16) / 2 ** 32
    if score < 0.80:
        return "train"
    if score < 0.90:
        return "validation"
    return "internal_test"


def write_synergy_split(names: list, out: Path | None = None) -> Path:
    out = out or PROTOCOL / "splits_synergy.json"
    split = synergy_split(names)
    out.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def load_synergy_split() -> dict:
    return json.loads((PROTOCOL / "splits_synergy.json").read_text(encoding="utf-8"))


# ---- protocol v0.2: Pairwise70 split by review AND trial (AMENDMENT_v0.2.md section 4) ----
P70_TEST_MIN, P70_TEST_SMALL_MIN, P70_CAL_TARGET, P70_OVERSHOOT = 60, 20, 70, 1.5
SMALL_LO, SMALL_HI = 5, 15


def _components(review_pmids: dict) -> list:
    parent = {r: r for r in review_pmids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for r in sorted(review_pmids):
        for p in sorted(review_pmids[r]):
            if p in owner:
                a, b = find(r), find(owner[p])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[p] = r
    comps = {}
    for r in review_pmids:
        comps.setdefault(find(r), []).append(r)
    return [sorted(c) for c in comps.values()]


def p70_split(review_pmids: dict, synergy_pmid_split: dict | None = None) -> dict:
    """review_pmids: {review_id: set(high-confidence included PMIDs)};
    synergy_pmid_split: {pmid: 'calibration'|'test'} for SYNERGY records.
    Returns {'test': [...], 'calibration': [...], 'train': [...], 'forced': {...}}."""
    synergy_pmid_split = synergy_pmid_split or {}
    comps = _components(review_pmids)
    is_small = lambda r: SMALL_LO <= len(review_pmids[r]) <= SMALL_HI
    out = {"test": [], "calibration": [], "train": [], "forced": {}}
    free = []
    for c in comps:
        hits = {synergy_pmid_split[p] for r in c for p in review_pmids[r] if p in synergy_pmid_split}
        if hits:
            s = "test" if "test" in hits else "calibration"   # conservative: any test overlap -> test
            out[s].extend(c)
            out["forced"].update({r: s for r in c})
        else:
            free.append(c)
    free.sort(key=lambda c: _h(f"{SALT}:p70:{min(c)}"))
    used = set()

    def take(idx, split, cap):
        c = free[idx]
        if len(out[split]) + len(c) > cap:
            return False
        out[split].extend(c)
        used.add(idx)
        return True
    test_cap = P70_TEST_MIN * P70_OVERSHOOT
    for i, c in enumerate(free):                        # small quota first, in hash order
        if sum(map(is_small, out["test"])) >= P70_TEST_SMALL_MIN:
            break
        if any(is_small(r) for r in c):
            take(i, "test", test_cap)
    for i in range(len(free)):
        if len(out["test"]) >= P70_TEST_MIN:
            break
        if i not in used:
            take(i, "test", test_cap)
    for i in range(len(free)):
        if len(out["calibration"]) >= P70_CAL_TARGET:
            break
        if i not in used:
            take(i, "calibration", P70_CAL_TARGET * P70_OVERSHOOT)
    for i in range(len(free)):
        if i not in used:
            out["train"].extend(free[i])
    for k in ("test", "calibration", "train"):
        out[k] = sorted(out[k])
    out["n_small_test"] = sum(map(is_small, out["test"]))
    return out

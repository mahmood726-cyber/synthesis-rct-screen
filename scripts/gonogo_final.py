"""GO_NO_GO.md final-system scoring: Gate 2 ensemble + Gate 3 band routes (rules fixed in protocol/GO_NO_GO.md)."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, ".")
from scripts.ensemble_val import load_member, logit
import os
D = Path(os.environ.get("SRS_DATA", "data"))
base = D / "kaggle_work/output"
m = [load_member(base / n)[1] for n in ("biomedbert", "biolinkbert")]
keys = set(m[0]) & set(m[1]); assert len(keys) == len(m[0]) == len(m[1]) == 12440
ens = {k: statistics.fmean(logit(r[k][1]) for r in m) for k in keys}
lab = {k: m[0][k][0] for k in keys}
s1 = json.load(open(str(D / "runs") + "/gonogo_step1.json")); t, tl = s1["t"], s1["t_low"]
g3 = json.load(open(str(D / "runs") + "/gonogo_gate3.json", encoding="utf-8"))
route = {(r["review_id"], r["record_id"]): r["route"] for r in g3["rows"]}
assert all(r != "EXCLUDE" for r in route.values())
P = sum(lab.values()); N = len(keys) - P
band = [k for k in keys if tl <= ens[k] < t]
bandP = [k for k in band if lab[k] == 1]; bandN = [k for k in band if lab[k] == 0]
assert all(k in route for k in bandP)
kept_pos = sum(1 for k in keys if lab[k] == 1 and (ens[k] >= t or (tl <= ens[k] < t and route[k] != "EXCLUDE")))
below = sum(1 for k in keys if lab[k] == 0 and ens[k] < tl)
samp = [k for k in bandN if k in route]; ex_s = sum(route[k] == "EXCLUDE" for k in samp)
proj = round(ex_s / len(samp) * len(bandN))
out = {"recall": [kept_pos, P], "spec_projected": [below + proj, N], "spec_lower": [below + ex_s, N],
       "spec_upper": [below + ex_s + (len(bandN) - len(samp)), N], "band": [len(band), len(bandP), len(bandN), len(samp)]}
pr = defaultdict(lambda: [0, 0]); nr = defaultdict(lambda: [0, 0])
for k in keys:
    kept = ens[k] >= t or (tl <= ens[k] < t and route.get(k, "HUMAN") != "EXCLUDE")
    (pr if lab[k] else nr)[k[0]][1] += 1
    if lab[k] and kept: pr[k[0]][0] += 1
small = {r: v for r, v in pr.items() if 5 <= v[1] <= 15}
out["small_n"] = len(small)
out["small_kept"] = [sum(v[0] for v in small.values()), sum(v[1] for v in small.values())]
out["small_below_80"] = {r: v for r, v in small.items() if v[0] / v[1] < 0.8}
out["small_with_miss"] = {r: v for r, v in sorted(small.items()) if v[0] < v[1]}
out["worst_small"] = min(small.items(), key=lambda x: x[0 if False else 1][0] / x[1][1])
out["worst_any"] = min(pr.items(), key=lambda x: x[1][0] / x[1][1])
out["g3_flags"] = g3["flags"]; out["g3_unadjudicated"] = [sum("llm_unavailable" in r["flags"] and r["label"] == 1 for r in g3["rows"]), sum("llm_unavailable" in r["flags"] and r["label"] == 0 for r in g3["rows"])]
print(json.dumps(out, indent=1))
json.dump(out, open(str(D / "runs") + "/gonogo_final.json", "w"), indent=1)

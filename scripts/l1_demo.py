"""Run L1_rct with the ported RobotSearch model on a few synthetic abstracts.

  python scripts/l1_demo.py <robotsearch/data/rct dir>

The abstracts below are written for this demo (no benchmark data is used).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srs.layers.l1_rct import L1RCT  # noqa: E402
from srs.layers.robotsearch_port import RobotSearchRCT  # noqa: E402
from srs.records import Criteria, Record  # noqa: E402

DEMO = [
    ("randomised", "A protective device versus no device in simulated falls: a randomised controlled "
     "trial (synthetic demo record).",
     "Synthetic demo abstract. Fifty simulated falls were randomly assigned to a protective device or to "
     "no device. Injuries were less frequent with the device. This randomised controlled trial is "
     "invented for the demo."),
    ("cohort", "Statin use and all-cause mortality in older adults: a population-based cohort study",
     "We identified 12,400 adults aged 75 or over from a regional health registry. Statin exposure was "
     "ascertained from dispensing records. Over a median follow-up of 6 years, statin use was associated "
     "with lower all-cause mortality after adjustment for age, sex and comorbidity (hazard ratio 0.82)."),
    ("allocated_at_random", "Early versus delayed mobilisation after hip surgery",
     "Two hundred patients were allocated at random to early or delayed mobilisation. The primary outcome "
     "was length of stay, which was shorter with early mobilisation."),
    ("case_report", "Pulmonary embolism presenting as syncope: a case report",
     "We describe a 54-year-old man who presented with recurrent syncope. CT pulmonary angiography showed "
     "bilateral emboli. He recovered after anticoagulation."),
]


def main(argv=None):
    d = (argv or sys.argv[1:])[0]
    model = RobotSearchRCT(d, filter_class="svm_cnn")
    recs = [Record("demo", k, title=t, abstract=a) for k, t, a in DEMO]
    z = model.raw_scores([{"title": r.title, "abstract": r.abstract} for r in recs])
    ds = L1RCT(model=model).decide(recs, Criteria("demo", design="RCT"))
    for r, zi, dd in zip(recs, z, ds):
        print(json.dumps({"record": r.record_id, "robotsearch_z": round(zi, 4), "P_rct": dd.score,
                          "route": dd.route, "reason": dd.reason, "flags": dd.flags}))
    print("model:", ds[0].model)


if __name__ == "__main__":
    main()

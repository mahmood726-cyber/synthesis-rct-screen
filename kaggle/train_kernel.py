"""Kaggle GPU kernel: fine-tune Gate 2 cross-encoder ensemble members.

Inputs (private Kaggle dataset, mounted under /kaggle/input/<slug>/):
  code.zip    - srs/ package + scripts/train_crossenc.py (from the private repo, pinned SHA)
  pairs.jsonl - public training pairs: trial title+abstract with TITLE-DERIVED criteria only
                (no Cochrane objectives/background/selection-criteria text)
  split.json  - review-level train/validation split
  run.json    - members, steps, batch size, code SHA
Outputs (/kaggle/working, kept as the kernel version's output):
  <member>/final/            - trained model + tokenizer + crossenc.json
  <member>/training_report.json
  run_manifest.json          - GPU, package versions, timings, per-member status
Each member is skipped (not started) if fewer than `min_hours_left` hours remain of the
12 h session, so a session never ends mid-member without a clean record of what ran.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
SESSION_HOURS = 12.0
WORK = Path("/kaggle/working")
# Kaggle may mount a dataset below /kaggle/input/<slug>/ or deeper (e.g. datasets/<user>/<slug>/);
# version 1 of this kernel looked only one level down and failed with StopIteration.
_found = sorted(Path("/kaggle/input").rglob("run.json"))
if len(_found) != 1:
    listing = [str(p) for p in Path("/kaggle/input").rglob("*")][:200]
    (WORK / "run_manifest.json").write_text(json.dumps({"fatal": f"expected exactly one run.json, found {len(_found)}",
                                                        "input_listing": listing}, indent=1))
    sys.exit(2)
INP = _found[0].parent
CODE = WORK / "code"
run = json.loads((INP / "run.json").read_text())
# Kaggle unpacks uploaded archives, so code.zip may exist only as its extracted tree
# (kernel v2 failed on a missing code.zip). Accept either form.
if (INP / "code.zip").exists():
    with zipfile.ZipFile(INP / "code.zip") as z:
        z.extractall(CODE)
else:
    _tc = sorted(INP.rglob("scripts/train_crossenc.py"))
    if len(_tc) != 1:
        (WORK / "run_manifest.json").write_text(json.dumps({"fatal": f"code not found (train_crossenc.py x{len(_tc)})",
            "input_listing": [str(p) for p in INP.rglob("*")][:200]}, indent=1))
        sys.exit(2)
    CODE = _tc[0].parent.parent

manifest = {"code_sha": run["code_sha"], "members": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
try:
    import torch
    import transformers
    manifest["torch"] = torch.__version__
    manifest["transformers"] = transformers.__version__
    manifest["cuda"] = torch.cuda.is_available()
    manifest["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception as e:  # recorded, then the run fails loudly below
    manifest["import_error"] = repr(e)


def save_manifest():
    (WORK / "run_manifest.json").write_text(json.dumps(manifest, indent=1))


save_manifest()
if not manifest.get("cuda"):
    manifest["fatal"] = "no CUDA device: enable the GPU accelerator for this kernel"
    save_manifest()
    sys.exit(2)

for m in run["members"]:
    name, ckpt = m["name"], m["checkpoint"]
    hours_left = SESSION_HOURS - (time.time() - T0) / 3600
    if hours_left < run.get("min_hours_left", 2.5):
        manifest["members"][name] = {"status": "skipped_time", "hours_left": round(hours_left, 2)}
        save_manifest()
        continue
    out = WORK / name
    if ckpt.startswith("dataset:"):
        # D5: start from a previously trained member mounted as a private dataset
        hits = sorted(p.parent for p in Path("/kaggle/input").rglob("crossenc.json")
                      if p.parent.name == ckpt.split(":", 1)[1])
        if len(hits) != 1:
            manifest["members"][name] = {"status": "fatal_checkpoint", "checkpoint": ckpt,
                                         "found": [str(h) for h in hits]}
            save_manifest()
            continue
        ckpt = str(hits[0])
    cmd = [sys.executable, str(CODE / "scripts" / "train_crossenc.py"),
           "--pairs", str(INP / "pairs.jsonl"), "--split", str(INP / "split.json"),
           "--checkpoint", ckpt, "--out", str(out), "--device", "cuda",
           "--batch-size", str(run["batch_size"]), "--max-steps", str(run["max_steps"]),
           "--learning-rate", str(run.get("learning_rate", 2e-5)),
           "--checkpoint-every", str(run.get("checkpoint_every", 1000)),
           "--validate-every", str(run["max_steps"]), "--seed", str(run.get("seed", 20261202))]
    if Path(ckpt).is_dir():
        cmd.append("--local-files-only")
    t = time.time()
    env = dict(os.environ, PYTHONPATH=str(CODE))
    with open(WORK / f"{name}.log", "w") as log:
        rc = subprocess.call(cmd, cwd=str(CODE), env=env, stdout=log, stderr=subprocess.STDOUT)
    rep = out / "training_report.json"
    manifest["members"][name] = {"checkpoint": ckpt, "exit": rc, "minutes": round((time.time() - t) / 60, 1),
                                 "report": json.loads(rep.read_text()) if rep.exists() else None}
    # keep the output small: final model + report only (intermediate checkpoints removed)
    for d in out.glob("checkpoint-*"):
        subprocess.call(["rm", "-rf", str(d)])
    save_manifest()

manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save_manifest()
print(json.dumps({k: v for k, v in manifest.items() if k != "members"}, indent=1))
print({k: {kk: vv for kk, vv in v.items() if kk != "report"} for k, v in manifest["members"].items()})

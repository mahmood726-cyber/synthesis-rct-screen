"""Assemble the private Kaggle dataset + kernel folders for Gate 2 GPU training.

  python scripts/kaggle_prepare.py --pairs-dir <SRS_DATA>/processed/pairs_kaggle --work <dir>

Reads the Kaggle username from ~/.kaggle/kaggle.json (the key is never read into output,
printed or copied). Refuses if the pairs contain criteria with Cochrane text markers.
Then, from <dir>:
  kaggle datasets create -p <dir>/dataset            (private by default; --public is NOT used)
  kaggle kernels push    -p <dir>/kernel
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = [
    {"name": "biomedbert", "checkpoint": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"},
    {"name": "biolinkbert", "checkpoint": "michiyasunaga/BioLinkBERT-base"},
]
FORBIDDEN_MARKERS = ("Selection criteria:", "Background:", "OBJECTIVES", "SELECTION CRITERIA")


def username(explicit: str | None = None) -> str:
    """Username only: from --user, KAGGLE_USERNAME, or the legacy kaggle.json.
    A new-style ~/.kaggle/access_token carries no username, so --user is needed then."""
    import os
    if explicit:
        return explicit
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    p = Path.home() / ".kaggle" / "kaggle.json"
    if not p.exists():
        raise SystemExit(f"REFUSED: {p} not found (token not set up yet; with access_token pass --user)")
    u = json.loads(p.read_text(encoding="utf-8")).get("username")
    if not u:
        raise SystemExit("REFUSED: kaggle.json has no username field")
    return u


def check_public(pairs: Path) -> int:
    n = 0
    with open(pairs, encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)["criteria"]
            blob = " ".join(str(c.get(k, "")) for k in ("question", "population", "intervention",
                                                       "comparator", "outcomes", "other"))
            if c.get("other") or any(m in blob for m in FORBIDDEN_MARKERS):
                raise SystemExit(f"REFUSED: criteria for {c['review_id']} look like Cochrane text")
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--slug", default="srs-gate2-pairs")
    ap.add_argument("--kernel-slug", default="srs-gate2-train")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--user", help="Kaggle username (needed with a new-style access_token)")
    ap.add_argument("--members-dataset", help="D5: slug of a private dataset holding <member>/crossenc.json "
                    "starting checkpoints; members then start from it instead of the HF base models")
    ap.add_argument("--max-steps", type=int, help="fixed step count (overrides --epochs)")
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--title", default="SRS Gate2 training pairs")
    ap.add_argument("--description", default="Private. Trial title/abstract pairs from Chan et al. 2025 (CC BY 4.0, "
                    "doi:10.17632/7sgmg89zb6.1) with title-derived criteria only.")
    a = ap.parse_args(argv)
    user = username(a.user)
    pairs_dir, work = Path(a.pairs_dir), Path(a.work)
    n_pairs = check_public(pairs_dir / "pairs.jsonl")
    split = json.loads((pairs_dir / "split.json").read_text(encoding="utf-8"))
    n_train = sum(1 for l in open(pairs_dir / "pairs.jsonl", encoding="utf-8")
                  if json.loads(l)["review_id"] in set(split["train"]))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    ds, kn = work / "dataset", work / "kernel"
    shutil.rmtree(work, ignore_errors=True)
    ds.mkdir(parents=True)
    kn.mkdir(parents=True)
    with zipfile.ZipFile(ds / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in list((ROOT / "srs").rglob("*.py")) + [ROOT / "scripts" / "train_crossenc.py"]:
            if "__pycache__" not in f.parts:
                z.write(f, f.relative_to(ROOT).as_posix())
    shutil.copy(pairs_dir / "pairs.jsonl", ds / "pairs.jsonl")
    shutil.copy(pairs_dir / "split.json", ds / "split.json")
    steps = a.max_steps or int(a.epochs * n_train / a.batch_size)
    members = MEMBERS if not a.members_dataset else [
        {"name": m["name"], "checkpoint": "dataset:" + m["name"], "base": m["checkpoint"]} for m in MEMBERS]
    (ds / "run.json").write_text(json.dumps({"code_sha": sha, "members": members, "max_steps": steps,
                                             "batch_size": a.batch_size, "learning_rate": a.learning_rate,
                                             "min_hours_left": 2.5}, indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps({
        "title": a.title, "id": f"{user}/{a.slug}",
        "licenses": [{"name": "CC-BY-4.0" if not a.members_dataset else "other"}],
        "description": a.description}, indent=1))
    shutil.copy(ROOT / "kaggle" / "train_kernel.py", kn / "train_kernel.py")
    (kn / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{a.kernel_slug}", "title": "srs gate2 train", "code_file": "train_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{user}/{a.slug}"] + ([f"{user}/{a.members_dataset}"] if a.members_dataset else []),
        "competition_sources": [], "kernel_sources": []}, indent=1))
    print(json.dumps({"user": user, "pairs": n_pairs, "train_pairs": n_train, "max_steps": steps,
                      "code_sha": sha, "dataset_dir": str(ds), "kernel_dir": str(kn)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

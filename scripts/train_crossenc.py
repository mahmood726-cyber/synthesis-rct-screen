"""Deterministic CPU fine-tuning; splits are supplied, never inferred from rows.

Split JSON: {"train": [review IDs], "validation": [review IDs]}.
Optional calibration/test partitions are checked for overlap and never scored.
The pairs file must contain only the declared train/validation reviews.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.models.crossenc import CrossEncoder, relevance_logits, TEMPLATE_VERSION
from srs.records import Criteria, Record


@dataclass
class Pair:
    review_id: str
    criteria: Criteria
    record: Record
    label: int


@dataclass(frozen=True)
class TrainConfig:
    max_steps: int = 100
    batch_size: int = 8
    grad_accumulation: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    loss: str = "bce"
    pos_weight: float | None = None  # None = negative/positive training count.
    focal_gamma: float = 2.0
    seed: int = 20261202
    num_threads: int = 4
    checkpoint_every: int = 100
    validate_every: int = 100

    def validate(self):
        for field in ("max_steps", "batch_size", "grad_accumulation", "num_threads",
                      "checkpoint_every", "validate_every"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.loss not in ("bce", "focal"):
            raise ValueError("loss must be bce or focal")
        for name in ("learning_rate", "weight_decay", "focal_gamma"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(f"invalid {name}")
        if self.pos_weight is not None and (not math.isfinite(self.pos_weight) or self.pos_weight <= 0):
            raise ValueError("pos_weight must be positive")


def seed_everything(seed: int, num_threads: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True)


def read_pairs(path: str | Path) -> list[Pair]:
    pairs, seen, criteria_by_review = [], set(), {}
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if set(obj) != {"review_id", "criteria", "record", "label"}:
                    raise ValueError("pair fields must be review_id, criteria, record, label")
                criteria, record = Criteria(**obj["criteria"]), Record(**obj["record"])
                criteria.validate()
                record.validate()
                review = obj["review_id"]
                if not isinstance(review, str) or not review or review != criteria.review_id or review != record.review_id:
                    raise ValueError("all three review_id fields must agree")
                label = obj["label"]
                if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                    raise ValueError("label must be integer 0 or 1")
                if record.label is not None and record.label != label:
                    raise ValueError("pair and record labels disagree")
                if record.abstract is None:
                    raise ValueError("training/validation requires an abstract")
                if record.key in seen:
                    raise ValueError("duplicate record key")
                if criteria_by_review.setdefault(review, criteria) != criteria:
                    raise ValueError("inconsistent criteria within review")
                seen.add(record.key)
                pairs.append(Pair(review, criteria, record, label))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    if not pairs:
        raise ValueError("pairs file is empty")
    return pairs


def split_pairs(pairs: list[Pair], split_file: str | Path):
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if not isinstance(split, dict) or not {"train", "validation"} <= set(split):
        raise ValueError("split file needs train and validation review lists")
    if set(split) - {"train", "validation", "calibration", "test"}:
        raise ValueError("unknown split partition")
    assignment = {}
    for partition, ids in split.items():
        if not isinstance(ids, list) or any(not isinstance(r, str) or not r for r in ids):
            raise ValueError("split IDs must be nonempty strings in lists")
        for review in ids:
            if review in assignment:
                raise ValueError(f"duplicate/overlapping review in split: {review}")
            assignment[review] = partition
    if any(assignment.get(p.review_id) not in ("train", "validation") for p in pairs):
        raise ValueError("pairs contain unassigned, calibration or test reviews")
    train = [p for p in pairs if assignment[p.review_id] == "train"]
    val = [p for p in pairs if assignment[p.review_id] == "validation"]
    if not train or not val:
        raise ValueError("train and validation must both contain pairs")
    present = {p.review_id for p in pairs}
    if (set(split["train"]) | set(split["validation"])) != present:
        raise ValueError("declared train/validation reviews are missing pairs")
    if {p.label for p in train} != {0, 1} or not any(p.label for p in val):
        raise ValueError("training needs both classes; validation needs positives")
    # Review grouping is necessary but does not by itself exclude duplicate trials.
    # Reject shared source-backed identities when available; title similarity and
    # unlinked trials remain the upstream leakage filter's responsibility.
    def identifiers(rows):
        result = set()
        for p in rows:
            for field in ("pmid", "doi", "openalex_id"):
                value = getattr(p.record, field)
                if value:
                    value = str(value).strip().casefold()
                    for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "https://openalex.org/"):
                        value = value.removeprefix(prefix).strip()
                    result.add((field, value))
        return result
    if identifiers(train) & identifiers(val):
        raise ValueError("shared trial identifier across train/validation reviews")
    return train, val, split


def binary_loss(logits, labels, *, kind="bce", pos_weight=1.0, gamma=2.0):
    """Unreduced, class-weighted BCE or focal BCE (weights from train only)."""
    base = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    weights = torch.where(labels == 1, pos_weight, 1.0)
    if kind == "focal":
        pt = torch.where(labels == 1, logits.sigmoid(), (-logits).sigmoid())
        base = base * (1 - pt).pow(gamma)
    elif kind != "bce":
        raise ValueError("unknown loss")
    return base * weights


def recall_report(pairs: list[Pair], scores, target=0.99):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("invalid validation scores")
    if not 0 < target <= 1:
        raise ValueError("invalid recall target")
    labels = np.array([p.label for p in pairs])
    positive = np.sort(scores[labels == 1])[::-1]
    if not len(positive):
        raise ValueError("validation requires positive labels")
    # Highest observed threshold retaining ceil(target * positives); ties kept.
    required = math.ceil(target * len(positive))
    threshold = float(positive[required - 1])
    kept = scores >= threshold
    per_review = {}
    for review in sorted({p.review_id for p in pairs}):
        mask = np.array([p.review_id == review for p in pairs])
        n = int(labels[mask].sum())
        hits = int((mask & (labels == 1) & kept).sum())
        per_review[review] = {"n_records": int(mask.sum()), "n_positive": n,
                              "retained_positive": hits, "misses": n - hits,
                              "recall": hits / n if n else None}
    hits = int(((labels == 1) & kept).sum())
    return {"target_recall": target, "threshold": threshold,
            "n_positive": len(positive), "retained_positive": hits,
            "pooled_recall": hits / len(positive), "per_review": per_review,
            "threshold_use": "validation diagnostic only; deployment requires separate calibration"}


def _evaluate(encoder, pairs, config, pos_weight):
    was_training = encoder.model.training
    encoder.model.eval()
    total, scores = 0.0, []
    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), config.batch_size):
                batch = pairs[start:start + config.batch_size]
                x = encoder.encode_pairs([(p.criteria, p.record) for p in batch])
                logits = relevance_logits(encoder.model(**x).logits)
                y = torch.tensor([p.label for p in batch], dtype=torch.float32, device=logits.device)
                total += binary_loss(logits, y, kind=config.loss, pos_weight=pos_weight,
                                     gamma=config.focal_gamma).sum().item()
                scores.extend(logits.sigmoid().cpu().tolist())
    finally:
        encoder.model.train(was_training)
    return total / len(pairs), scores


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_crossencoder(encoder: CrossEncoder, pairs_file, split_file, output_dir,
                       config: TrainConfig, *, resume=None, log=print):
    config.validate()
    seed_everything(config.seed, config.num_threads)
    pairs = read_pairs(pairs_file)
    train, val, split = split_pairs(pairs, split_file)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps({"pairs": [asdict(p) for p in pairs], "split": split},
                                           sort_keys=True).encode()).hexdigest()
    invariant = {k: v for k, v in asdict(config).items()
                 if k not in ("max_steps", "checkpoint_every", "validate_every")}
    invariant.update(data_sha256=fingerprint, template=TEMPLATE_VERSION,
                     max_length=encoder.max_length)
    pos = sum(p.label for p in train)
    pos_weight = config.pos_weight if config.pos_weight is not None else (len(train) - pos) / pos
    state = None
    if resume:
        resume = Path(resume)
        metadata = json.loads((resume / "trainer.json").read_text(encoding="utf-8"))
        if metadata["invariant"] != invariant:
            raise ValueError("resume input, tokenizer policy or training configuration changed")
        encoder = CrossEncoder(resume, max_length=encoder.max_length, batch_size=config.batch_size,
                               local_files_only=True, device=str(encoder.device))
        state = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=True)
    # Preflight every pair before any optimizer step (including overlong criteria).
    for p in pairs:
        encoder.encode_pair(p.criteria, p.record)
    optimizer = torch.optim.AdamW(encoder.model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    step, cursor, history = 0, 0, []
    initial_loss, _ = _evaluate(encoder, train, config, pos_weight)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state((state["numpy_rng"][0], np.array(state["numpy_rng"][1], dtype=np.uint32),
                             *state["numpy_rng"][2:]))
        step, cursor, history = state["step"], state["cursor"], state["history"]
        initial_loss = state["initial_loss"]
        if step > config.max_steps:
            raise ValueError("resume step exceeds requested max_steps")

    def checkpoint():
        destination = output / f"checkpoint-{step}"
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite checkpoint {destination}")
        temporary = output / f".checkpoint-{step}.tmp"
        temporary.mkdir()  # An incomplete prior save is a loud error.
        encoder.save(temporary)
        rng = np.random.get_state()
        torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                    "python_rng": random.getstate(),
                    "numpy_rng": (rng[0], rng[1].tolist(), *rng[2:]),
                    "step": step, "cursor": cursor, "history": history,
                    "initial_loss": initial_loss}, temporary / "trainer_state.pt")
        _json(temporary / "trainer.json", {"invariant": invariant, "config": asdict(config),
                                           "step": step, "pos_weight": pos_weight})
        temporary.rename(destination)

    batches_per_epoch = math.ceil(len(train) / config.batch_size)
    cached_epoch, order = None, None
    while step < config.max_steps:
        encoder.model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = []
        for _ in range(config.grad_accumulation):
            epoch, offset = divmod(cursor, batches_per_epoch)
            if epoch != cached_epoch:
                generator = torch.Generator(device="cpu").manual_seed(config.seed + epoch)
                order = torch.randperm(len(train), generator=generator).tolist()
                cached_epoch = epoch
            indices = order[offset * config.batch_size:(offset + 1) * config.batch_size]
            batches.append([train[i] for i in indices])
            cursor += 1
        count = sum(map(len, batches))
        total = 0.0
        for batch in batches:
            x = encoder.encode_pairs([(p.criteria, p.record) for p in batch])
            logits = relevance_logits(encoder.model(**x).logits)
            y = torch.tensor([p.label for p in batch], dtype=torch.float32, device=logits.device)
            loss = binary_loss(logits, y, kind=config.loss, pos_weight=pos_weight,
                               gamma=config.focal_gamma).sum() / count
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        event = {"step": step, "train_batch_loss": total}
        if step % config.validate_every == 0 or step == config.max_steps:
            val_loss, scores = _evaluate(encoder, val, config, pos_weight)
            event.update(validation_loss=val_loss, validation=recall_report(val, scores))
        history.append(event)
        log(json.dumps(event, allow_nan=False))
        if step % config.checkpoint_every == 0 or step == config.max_steps:
            checkpoint()
    final_loss, _ = _evaluate(encoder, train, config, pos_weight)
    val_loss, scores = _evaluate(encoder, val, config, pos_weight)
    report = {"steps": step, "initial_train_loss": initial_loss, "final_train_loss": final_loss,
              "validation_loss": val_loss, "validation": recall_report(val, scores),
              "train_reviews": sorted({p.review_id for p in train}),
              "validation_reviews": sorted({p.review_id for p in val}),
              "data_sha256": fingerprint, "pos_weight": pos_weight, "history": history,
              "config": asdict(config)}
    encoder.save(output / "final")
    _json(output / "training_report.json", report)
    return encoder, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--checkpoint", required=True, help="HF checkpoint ID or local model directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", help="completed checkpoint-N directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda / cuda:N")
    defaults = TrainConfig()
    for name in ("max_steps", "batch_size", "grad_accumulation", "seed", "num_threads",
                 "checkpoint_every", "validate_every"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "weight_decay", "pos_weight", "focal_gamma"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--loss", choices=("bce", "focal"), default="bce")
    args = parser.parse_args(argv)
    config = TrainConfig(**{k: getattr(args, k) for k in asdict(defaults)})
    config.validate()
    seed_everything(config.seed, config.num_threads)  # Includes new classifier-head initialization.
    encoder = CrossEncoder(args.resume or args.checkpoint, batch_size=config.batch_size,
                           local_files_only=args.local_files_only or bool(args.resume), cache_dir=args.cache_dir,
                           device=args.device)
    _, report = train_crossencoder(encoder, args.pairs, args.split, args.out, config, resume=args.resume)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

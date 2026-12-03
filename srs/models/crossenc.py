"""CPU cross-encoder with a fixed, abstract-only truncation policy.

Scores from this module are *uncalibrated*. Fit the L2 layer's calibrator on
caller-supplied held-out calibration data before making exclusion decisions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from srs.records import Criteria, Record

MAX_LENGTH = 384
TEMPLATE_VERSION = "pico-pair-v1"
CRITERIA_FIELDS = (
    ("Question", "question"), ("Population", "population"),
    ("Intervention", "intervention"), ("Comparator", "comparator"),
    ("Outcomes", "outcomes"), ("Design", "design"), ("Other", "other"),
)


def criteria_text(criteria: Criteria) -> str:
    """Eligibility fields in fixed order; identifiers/provenance are not features."""
    criteria.validate()
    if any(not isinstance(getattr(criteria, field), str) for _, field in CRITERIA_FIELDS):
        raise ValueError("criteria text fields must be strings")
    return "\n".join(f"{label}: {getattr(criteria, field)}" for label, field in CRITERIA_FIELDS)


def relevance_logits(logits: torch.Tensor) -> torch.Tensor:
    """Support a single binary logit or class order [irrelevant, relevant]."""
    if logits.ndim != 2 or logits.shape[-1] not in (1, 2):
        raise ValueError("cross-encoder must have one logit or two ordered classes")
    return logits[:, 0] if logits.shape[-1] == 1 else logits[:, 1] - logits[:, 0]


class CrossEncoder:
    def __init__(self, checkpoint: str | Path | None = None, *, model=None,
                 tokenizer=None, max_length: int | None = None, batch_size: int = 8,
                 num_threads: int | None = None, local_files_only: bool = False,
                 cache_dir: str | Path | None = None, device: str = "cpu"):
        if device != "cpu" and not (device.startswith("cuda") and torch.cuda.is_available()):
            raise ValueError(f"device {device!r} unavailable (CPU is the default; CUDA only if present)")
        saved = None
        if checkpoint is not None and (Path(checkpoint) / "crossenc.json").is_file():
            saved = json.loads((Path(checkpoint) / "crossenc.json").read_text(encoding="utf-8"))
            if saved.get("template_version") != TEMPLATE_VERSION:
                raise ValueError("unsupported saved criteria template")
            if max_length is not None and max_length != saved["max_length"]:
                raise ValueError("max_length differs from the saved tokenization policy")
        if max_length is None:
            max_length = saved["max_length"] if saved else MAX_LENGTH
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not 1 <= max_length <= MAX_LENGTH:
            raise ValueError(f"max_length must be in [1, {MAX_LENGTH}]")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if num_threads is not None:
            if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
                raise ValueError("num_threads must be a positive integer")
            torch.set_num_threads(num_threads)
        if (model is None) != (tokenizer is None):
            raise ValueError("supply both model and tokenizer, or a checkpoint")
        if model is None:
            if checkpoint is None:
                raise ValueError("checkpoint is required")
            options = dict(local_files_only=local_files_only, trust_remote_code=False,
                           cache_dir=None if cache_dir is None else str(cache_dir))
            tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), **options)
            config = AutoConfig.from_pretrained(str(checkpoint), **options)
            # Preserve a trained binary head; base/MLM encoders acquire one logit.
            trained_head = any(a.endswith("ForSequenceClassification") for a in (config.architectures or []))
            if trained_head and config.num_labels not in (1, 2):
                raise ValueError("checkpoint classification head is not binary")
            if not trained_head:
                config.num_labels = 1
            model = AutoModelForSequenceClassification.from_pretrained(
                str(checkpoint), config=config, attn_implementation="eager", **options)
        if model.config.num_labels not in (1, 2):
            raise ValueError("expected a binary sequence classification model")
        if max_length > getattr(model.config, "max_position_embeddings", max_length):
            raise ValueError("max_length exceeds model positional capacity")
        if tokenizer.pad_token_id is None:
            raise ValueError("tokenizer requires a padding token")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.version = str(checkpoint or f"local-{model.config.model_type}")
        self.model.eval()

    def encode_pair(self, criteria: Criteria, record: Record) -> dict:
        record.validate()
        if record.review_id != criteria.review_id:
            raise ValueError("record and criteria review_id differ")
        if not isinstance(record.title, str):
            raise ValueError("record title must be a string")
        if record.abstract is None:
            raise ValueError("missing_abstract")
        tok = self.tokenizer
        first = tok.encode(criteria_text(criteria), add_special_tokens=False, truncation=False)
        title = tok.encode(f"Title: {record.title}\nAbstract:", add_special_tokens=False,
                           truncation=False)
        abstract = tok.encode(record.abstract, add_special_tokens=False, truncation=False)
        budget = self.max_length - tok.num_special_tokens_to_add(pair=True) - len(first) - len(title)
        if budget < 0 or (abstract and budget == 0):
            raise ValueError("criteria and title leave no room for the abstract; refusing truncation")
        # Only this slice can remove source tokens. Neither criteria nor title is sliced.
        # Built explicitly as [CLS] a [SEP] b [SEP] (BERT-family pair layout): transformers 5
        # removed prepare_for_model/build_inputs_with_special_tokens, and training and
        # scoring must encode identically across library versions.
        if tok.cls_token_id is None or tok.sep_token_id is None:
            raise ValueError("tokenizer lacks CLS/SEP tokens; BERT-family pair layout required")
        second = title + abstract[:budget]
        ids = [tok.cls_token_id] + first + [tok.sep_token_id] + second + [tok.sep_token_id]
        encoded = {"input_ids": ids,
                   "token_type_ids": [0] * (len(first) + 2) + [1] * (len(second) + 1),
                   "attention_mask": [1] * len(ids)}
        return {k: v for k, v in encoded.items() if k in tok.model_input_names}

    def encode_pairs(self, pairs: Sequence[tuple[Criteria, Record]], *, padding=True) -> dict:
        if not pairs:
            raise ValueError("cannot encode an empty batch")
        features = [self.encode_pair(c, r) for c, r in pairs]
        batch = self.tokenizer.pad(features, padding=padding,
                                   max_length=self.max_length if padding == "max_length" else None,
                                   return_tensors="pt")
        return {k: v.to(self.device) for k, v in dict(batch).items()}

    def predict_pairs(self, pairs: Sequence[tuple[Criteria, Record]]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float64)
        values = []
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                for start in range(0, len(pairs), self.batch_size):
                    inputs = self.encode_pairs(pairs[start:start + self.batch_size])
                    probs = relevance_logits(self.model(**inputs).logits).sigmoid()
                    values.extend(probs.cpu().tolist())
        finally:
            self.model.train(was_training)
        result = np.asarray(values, dtype=np.float64)
        if result.shape != (len(pairs),) or not np.isfinite(result).all():
            raise ValueError("invalid model probabilities")
        return result

    def score(self, criteria: Criteria, records: Sequence[Record]) -> np.ndarray:
        return self.predict_pairs([(criteria, r) for r in records])

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)
        (directory / "crossenc.json").write_text(json.dumps({
            "template_version": TEMPLATE_VERSION, "max_length": self.max_length,
            "class_order": ["irrelevant", "relevant"], "calibrated": False,
        }, indent=2) + "\n", encoding="utf-8")

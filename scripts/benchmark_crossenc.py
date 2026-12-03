"""Optional CPU throughput measurement on explicitly synthetic, full-length pairs.

No screening-quality claim: a downloaded base checkpoint has a random binary
head. Timings exclude tokenization/loading and include complete AdamW updates
for training. No benchmark weights are saved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_crossenc import seed_everything
from srs.models.crossenc import CrossEncoder, relevance_logits
from srs.records import Criteria, Record


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.num_threads, args.batch_size, args.iterations, args.warmup) < 1:
        parser.error("threads, batch size, iterations and warmup must be positive")
    seed_everything(20261202, args.num_threads)
    print("Loading CPU checkpoint", args.checkpoint, flush=True)
    model = CrossEncoder(args.checkpoint, cache_dir=args.cache_dir, batch_size=args.batch_size)
    criteria = Criteria("synthetic:throughput", question="Does treatment improve outcomes?",
                        population="adults", intervention="treatment", comparator="placebo")
    records = [Record(criteria.review_id, f"synthetic-{i}", title="Synthetic randomized trial",
                      abstract="Adults received treatment or placebo in a randomized trial. " * 100)
               for i in range(args.batch_size)]
    inputs = model.encode_pairs([(criteria, r) for r in records], padding="max_length")
    assert list(inputs["input_ids"].shape) == [args.batch_size, 384]
    inference = []
    model.model.eval()
    with torch.inference_mode():
        for i in range(args.warmup + args.iterations):
            started = time.perf_counter()
            logits = relevance_logits(model.model(**inputs).logits)
            logits.sigmoid()
            elapsed = time.perf_counter() - started
            if i >= args.warmup:
                inference.append(elapsed)
            print(f"inference batch {i + 1}: {elapsed:.3f}s", flush=True)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5)
    labels = torch.tensor([i % 2 for i in range(args.batch_size)], dtype=torch.float32)
    training = []
    model.model.train()
    for i in range(args.warmup + args.iterations):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = relevance_logits(model.model(**inputs).logits)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        elapsed = time.perf_counter() - started
        if i >= args.warmup:
            training.append(elapsed)
        print(f"training batch {i + 1}: {elapsed:.3f}s", flush=True)
    report = {"checkpoint": args.checkpoint, "revision": getattr(model.model.config, "_commit_hash", None),
              "cpu": cpu_name(), "threads": torch.get_num_threads(),
              "interop_threads": torch.get_num_interop_threads(), "torch": torch.__version__,
              "dtype": str(next(model.model.parameters()).dtype), "device": "cpu",
              "attention": model.model.config._attn_implementation,
              "batch_size": args.batch_size, "sequence_length": 384,
              "parameters": sum(p.numel() for p in model.model.parameters()),
              "warmup_batches_per_mode": args.warmup, "measured_batches_per_mode": args.iterations,
              "inference_batch_seconds": inference, "training_batch_seconds": training,
              "inference_pairs_per_second": args.batch_size * args.iterations / sum(inference),
              "training_pairs_per_second": args.batch_size * args.iterations / sum(training),
              "timing_scope": "pretokenized forward+sigmoid; training forward+BCE+backward+clip+AdamW",
              "data": "synthetic full-length pairs; random binary head; throughput only"}
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

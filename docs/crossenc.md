# CPU Gate 2 cross-encoder

`srs.models.crossenc.CrossEncoder` scores criteria/record pairs with a Hugging
Face sequence classifier, always on CPU. Base biomedical encoders get a newly
initialized binary classification head and **must be fine-tuned**. A pretrained
language model is not an evaluated relevance classifier.

## Inputs and truncation

The fixed `pico-pair-v1` template is:

```text
Question: {question}
Population: {population}
Intervention: {intervention}
Comparator: {comparator}
Outcomes: {outcomes}
Design: {design}
Other: {other}
```

The second sequence is `Title: {title}\nAbstract: {abstract}`. Identifier and
provenance fields are retained in the source records, but are not model features.
At most 384 tokens (including model special tokens) are used. The entire first
sequence and title prefix are preserved; only abstract tokens are sliced from
the end. If they leave no room for a present abstract, scoring fails explicitly.
Whitespace tokenization at the title/abstract boundary is fixed by separately
encoding the prefix and abstract, identically during training and inference.

## Installation and training

From the repository root, in PowerShell:

```powershell
New-Item -ItemType Directory -Force _tmp | Out-Null
$env:TMP = (Join-Path (Get-Location) '_tmp')
$env:TEMP = $env:TMP
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-crossenc.txt
python scripts/train_crossenc.py --pairs pairs.jsonl --split split.json --checkpoint microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --out runs/crossenc --batch-size 8 --grad-accumulation 4 --num-threads 4 --max-steps 1000 --checkpoint-every 100 --validate-every 100 --loss bce
```

The same interface accepts `michiyasunaga/BioLinkBERT-base` or a compatible local
binary sequence classifier. Tests construct a 2-layer, hidden-size-32 BERT and
local WordPiece vocabulary; they never fetch a model.

Each UTF-8 JSONL row has exactly `review_id`, `criteria` (a `Criteria` dictionary),
`record` (a `Record` dictionary), and integer `label` (0 or 1). All three review
IDs must agree. Duplicate record keys, inconsistent criteria or labels, and
missing abstracts are errors. The split file is explicit:

```json
{"train": ["synthetic:training-review"], "validation": ["synthetic:validation-review"]}
```

These IDs are illustrative synthetic identifiers, not real reviews. Optional
`calibration` and `test` lists are checked for overlap, but the training input may
contain only train/validation rows. No split is generated or changed. Shared
PMID, DOI, or OpenAlex identifiers across train/validation also cause rejection;
source validation, OA eligibility, component splits and unlinked trial leakage
remain upstream responsibilities. Neither identifiers nor labels are invented.

The positive-class weight defaults to training negatives / training positives;
`--pos-weight` overrides it. `--loss focal` applies `(1 - p_t)^gamma` to weighted
BCE (`--focal-gamma`, default 2). Gradients are accumulated and normalized by the
actual number of examples per optimizer update, including short batches. CPU
threads, shuffling, random seeds and deterministic Torch algorithms are explicit.

`--max-steps` counts optimizer updates. `checkpoint-N` includes model, tokenizer,
optimizer, RNG states, sampler cursor, history, and a content hash binding the
input pairs and split. A temporary directory is renamed only after a complete
save. Resume with the same optimization settings and an increased step limit:

```powershell
python scripts/train_crossenc.py --pairs pairs.jsonl --split split.json --checkpoint runs/crossenc/checkpoint-100 --resume runs/crossenc/checkpoint-100 --out runs/crossenc --batch-size 8 --grad-accumulation 4 --num-threads 4 --max-steps 1000 --checkpoint-every 100 --validate-every 100
```

Exact continuation is tested on this CPU/software setup; cross-version or
cross-hardware bitwise reproducibility is not promised. A new output directory
is required if continuing from an older checkpoint whose later checkpoints
already exist. Checkpoints are never silently overwritten.

Validation logs include the largest observed probability threshold retaining
at least 99% of pooled positive validation examples (ties retained), and each
review's positive denominator, retained positives, misses and recall. A review
with no positives has `recall: null`. This is a validation diagnostic on raw
scores, not a deployment threshold or an independently validated performance
claim. `training_report.json` holds the full history and initial/final train loss.

## Calibrated layer

```python
from srs.models.crossenc import CrossEncoder
from srs.layers.l2_crossenc import L2CrossEncoder

models = [CrossEncoder(path, local_files_only=True) for path in model_paths]
layer = L2CrossEncoder(models, threshold=chosen_calibration_threshold,
                       aggregation="mean", calibration="isotonic")
layer.fit_calibration(calibration_pairs, calibration_labels,
                      training_review_ids=training_review_ids)
decisions = layer.decide(records, criteria)
```

`calibration_pairs` is a list of `(Criteria, Record)` tuples and labels are aligned
0/1 values. Supply held-out calibration reviews with both classes. Passing training
review IDs enables the overlap guard. The caller is responsible for keeping
calibration separate from validation/model selection and test reviews.

One model or two/three-model ensembles are supported. Probabilities are aggregated
with `mean` or `max` **before** isotonic or Platt fitting. Platt calibration is
logistic regression on clipped log-odds, with a fixed random seed. A fitted
calibrator belongs to that exact ensemble and aggregation rule: recreate and
refit the layer if models or configuration change. Calibrators are in-memory;
callers must refit them from the same calibration set after restart.

The layer is named `L2_pico`. A calibrated score strictly below the caller's
threshold routes to EXCLUDE; equality routes to HUMAN. A `None` threshold routes
everything to HUMAN. Missing/blank abstracts always have `missing_abstract` and
no score. An unfitted calibrator, model exception, review mismatch, malformed
probability or overlong criteria/title routes to HUMAN through `fail_closed`.

## ONNX

```powershell
python scripts/export_onnx.py --checkpoint runs/crossenc/final --pairs parity_examples.jsonl --out runs/crossenc/onnx --num-threads 4
```

This exports `model.onnx` and `model.int8.onnx`, including sigmoid probability
outputs and dynamic batch/sequence axes. Dynamic quantization targets constant
MatMul/Gemm weights, not every tensor. CPU ONNX Runtime checks all supplied
examples individually and together. Default absolute tolerances are 0.00001
(float) and 0.02 (int8), configurable through CLI flags. Export fails if either
tolerance is exceeded. `onnx_report.json` records actual sizes, shapes and maximum
differences; the tokenizer is saved alongside. The exported graph is one raw
model, so ensemble aggregation and fitted calibration must still be applied.
Small parity examples do not establish screening recall after quantization;
recalibration/evaluation on held-out reviews is needed before deployment.

References for the implementation APIs: [Hugging Face tokenizers](https://huggingface.co/docs/transformers/main_classes/tokenizer)
and [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

## Optional throughput measurement

```powershell
python scripts/benchmark_crossenc.py --cache-dir _tmp/huggingface/hub --out _tmp/artifacts/biomedbert_throughput.json --num-threads 4 --batch-size 8 --warmup 1 --iterations 3
```

This downloads the requested BiomedBERT base checkpoint, initializes a random
binary head, and times full 384-token synthetic inputs. One warmup batch per
mode is excluded. Inference includes forward plus sigmoid; training includes
forward, BCE, backward, gradient clipping and an AdamW update. Loading and
tokenization are excluded. The JSON includes every measured batch time, CPU
name, thread counts, checkpoint revision, dtype and aggregate pairs/second.
It measures compute cost, not model quality or an optimized thread configuration.

## Verification and hardcode disclosure

```powershell
$env:TMP = (Join-Path (Get-Location) '_tmp')
$env:TEMP = $env:TMP
python -m pytest -q -p no:cacheprovider --basetemp=.\_tmp\pytest
```

In this job's restricted Windows environment, merely changing TMP/TEMP did not
resolve Python 3.13's private-directory ACL failures. The local test run also
used an ignored `_tmp/compat/sitecustomize.py`, which changes mkdir mode 0700 to
0777 **only within TMP**, allowing normal inherited workspace permissions. No
system permissions were changed. ONNX dependencies were installed by pip into
`_tmp/deps`, accessible to the current Python through this additional setting:

```powershell
$env:PYTHONPATH = ((Join-Path (Get-Location) '_tmp/compat') + ';' + (Join-Path (Get-Location) '_tmp/deps'))
```

These two directories are local execution artifacts; a regular Python setup
with writable temporary directories and installed dependencies does not need
the workaround. The exact test outcome is recorded in `OUT.md`.

| Item | Static or dynamic | Meaning |
|---|---|---|
| Template/order, 384-token ceiling, validation recall target | Static protocol/task choices | Not measured model performance |
| Tiny BERT, vocabulary, synthetic records and labels | Static test fixtures | Engineering checks only; no research results |
| Model weights, predictions, calibration fit | Dynamic | Learned/scored from supplied files/models |
| Review split | Caller-supplied file | Validated and content-hashed, never synthesized |
| Loss, per-review recall, ONNX errors/sizes | Dynamic measurements | Recomputed by tests/scripts |
| Exclusion threshold | Caller-supplied | Must be chosen on held-out calibration reviews |

No clinical data, real-study results, calibrated biomedical model or new protocol
evaluation is included in this implementation.

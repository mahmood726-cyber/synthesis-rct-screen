# Evaluation protocol (v0.1.0)

The machine-readable version is `protocol/protocol.yaml`; this file explains it. Both were committed **before any test-split result existed**, and the commit SHA is recorded in `protocol/PROTOCOL_SHA.txt`. The benchmark runner refuses to score the test split if that file is missing.

## What is measured
Abstract-level screening of records for systematic reviews. Every record ends up in one of two routes:

- **EXCLUDE**: automatically excluded.
- **HUMAN**: shown to a person.

Nothing is ever included automatically. The research question is how small the HUMAN share can be made while recall stays very high.

| Metric | Definition |
|---|---|
| Recall | included records routed HUMAN ÷ included records |
| Specificity | non-included records routed EXCLUDE ÷ non-included records |
| Manual fraction | records routed HUMAN ÷ all records (target: < 1%) |
| WSS@recall | (TN+FN)/N − (1 − recall) |

Gold labels are SYNERGY's `label_included`: final inclusion after full-text review.

## Fail-closed rules
- A record without a decision counts as HUMAN, and the count is reported.
- A missing abstract, model disagreement, uncertainty or a recovery flag routes the record to HUMAN.
- Any exclusion can be reversed by any later layer or by a human.

## Splits (by review, never by record)
- **SYNERGY (26 reviews):** each name is scored with sha256(`srs-2026-12-01:<name>`). The 6 lowest scores form the calibration set; the other reviews are the frozen test set. The realised list is written to `protocol/splits_synergy.json` and committed before any model is run on the test reviews.
- **Training corpora (Chan et al. and others):** split by review id with the same hash: 80% train, 10% validation, 10% internal test.
- **Leakage:** a training record that matches a SYNERGY test record by DOI, PMID or OpenAlex id is dropped. A training review whose included studies overlap a test review's is dropped entirely. The drop counts are reported.

## Primary test population
The primary test population is the SYNERGY test reviews whose published eligibility criteria restrict study design to randomised trials. Each review's design is classified from its published methods in `protocol/synergy_review_designs.csv`, and that file is committed before any test output. As a secondary analysis, all test reviews are scored with L1 (the RCT filter) switched off.

## Thresholds
Thresholds are calibrated only on the calibration reviews and the training-corpus validation split. They are then frozen and recorded with a SHA before the test run.

| | Recall | Specificity |
|---|---|---|
| Prototype target | 99% | 90–95% |
| Ultimate target | 99.8–99.9% | ≥ 99.5% |

The baseline is TITAN-SR's published result: 90.2% median specificity at 99% recall across 3,434 test reviews. It is a reported figure, not re-run here.

## Statistical honesty
- Results are always reported as n of N, with N named.
- A result of 100% is investigated as a defect.
- Pooled recall is reported with its exact one-sided 95% Clopper–Pearson lower bound. With zero misses among n included records, that bound is 0.05^(1/n), so demonstrating 99.8% needs n ≥ 1497.
- Records within a review are correlated, which makes the pooled bound optimistic. The review-level cluster-bootstrap CI (2000 resamples) is therefore co-primary.

# Stage-0 reporting checklist

Companion: [preprint skeleton](stage0_preprint.md). “done” means the skeleton states the requirement or method; it does not certify execution. “pending” means an empirical result, artifact, or verification is still needed. Result-table body cells remain [RESULT PENDING].

| Check | Protocol metric or requirement | Preprint location | Status |
|---|---|---|---|
| [x] | Research objective rather than performance claim; amended recall/specificity aims and manual-fraction stretch goal | Introduction; Pre-registration | done |
| [x] | Original protocol and amendment versions, SHAs, timing statements and what changed | Pre-registration | done |
| [ ] | Verify external registration, frozen artifacts and chronological evidence; attach governing SHA to results | Pre-registration; Threshold calibration; Results: Frozen configuration and calibration | pending |
| [x] | D1 identifier limitation, normalised-title matching and calibration/test leakage filter | Pre-registration; Splits | done |
| [ ] | D1 record and whole-review drops by corpus split; unresolved cross-corpus overlap | Results: Data flow, linking and leakage | pending |
| [x] | D2 label mismatch, exclusion from RCT-filter calibration, unchanged design entry and retained reporting label | Pre-registration; Outcomes and statistics | done |
| [ ] | Preserve Jeyaraman_2020 with its D2 label in calibration and per-review reports | Results: Frozen configuration and calibration; Workload and per-review outcomes | pending |
| [x] | Pairwise70 version, review/row/pair counts, third-party origin and include-only pooled labels | Data | done |
| [x] | Linking method, confidence categories, high-confidence primary analysis and unlinked-trial reporting | Data | done |
| [ ] | Link coverage by confidence, duplicate mappings, unique PMIDs, unlinked studies and mapping audit | Data; Results: Data flow, linking and leakage | pending |
| [x] | Reconstructed searches, caps, linked-record injection, noisy negatives and query/screening denominator distinction | Data | done |
| [ ] | Source-specific pool counts, snapshots, query coverage, injected and displaced records, excluded-list/registry use | Results: Data flow, linking and leakage | pending |
| [x] | Chan training corpus, source licence metadata and abstract-stage label meaning | Data; Data/code availability | done |
| [ ] | Training snapshot, selected examples and field-level redistribution permissions | Data; Data/code availability | pending |
| [x] | Published-criteria protocol contrasted with implemented title derivation; local verbatim-criteria separation | Data; Discussion: Limitations | done |
| [ ] | Verify criteria coverage, rule suitability and protocol/deviation reconciliation | Data; Discussion: Limitations | pending |
| [x] | SYNERGY as secondary external check; frozen RCT-only test population and inability to establish the high-recall bound | Data; Outcomes and statistics | done |
| [x] | Review and trial-component splits, small-review/test/calibration targets, hash order and component cap | Splits | done |
| [x] | SYNERGY overlap inheritance without redrawing its split; implementation's mixed-overlap handling disclosed | Splits | done |
| [ ] | Realised split counts, quota checks, component conflicts, leakage checks and SHA before model output | Results: Data flow, linking and leakage | pending |
| [x] | Training review-level split and whole-review overlap exclusions | Splits | done |
| [x] | Gate roles, recovery, default audit combiner, directional contradictions and supported-exclusion semantics | System | done |
| [x] | Missing abstracts/decisions, uncertainty, errors and recovery fail closed; layer exception versus final override | System; Outcomes and statistics | done |
| [ ] | Actual gate checkpoints, calibrator, bands, audit budget, model digests and frozen policy | Results: Frozen configuration and calibration | pending |
| [x] | Calibration-only operating thresholds; validation/model-selection separation; SHA before test | Threshold calibration | done |
| [ ] | Confirm narrowed threshold-selection scope and document any further departures before testing | Threshold calibration | pending |
| [x] | Human routing, reversible exclusions and human full-text screening | System | done |
| [ ] | Adjudicator assignment, masking, disagreement resolution, sampling and reversal counts | System; Results: Failure handling, human review and external checks | pending |
| [x] | Local deployment, CPU constraints and export checks distinguished from screening validation | System; Discussion: Limitations | done |
| [ ] | Runtime, hardware, audit coverage and failure counts with denominators | Results: Failure handling, human review and external checks | pending |
| [x] | Recall definition, exact one-sided Clopper-Pearson lower bound and co-primary cluster bootstrap | Outcomes and statistics | done |
| [ ] | Pooled recall, exact bound and cluster interval for each split and applicable stratum | Results: Recall, small reviews and landmarks | pending |
| [x] | Bootstrap resamples, seed and percentile interval; dependence limitations | Outcomes and statistics | done |
| [x] | Zero-miss formula and required positive denominator for the higher recall bound | Outcomes and statistics | done |
| [ ] | Worst-case per-review recall with review name, positive denominator and misses | Results: Recall, small reviews and landmarks | pending |
| [ ] | Small-review pooled, exact-bound, cluster, worst-case and per-review recall summaries | Results: Recall, small reviews and landmarks; Workload and per-review outcomes | pending |
| [x] | Prespecified landmark selection, tie rule, zero-miss criterion and unlinked-landmark caveat | Outcomes and statistics | done |
| [ ] | Landmark misses as n of assessable landmarks; unlinked landmark counts | Results: Data flow, linking and leakage; Recall, small reviews and landmarks | pending |
| [ ] | Specificity pooled and per-review median/IQR, with labelled-negative counts | Results: Workload and per-review outcomes | pending |
| [ ] | Manual fraction pooled and per-review median/IQR, with HUMAN and all-record counts | Results: Workload and per-review outcomes | pending |
| [x] | Original work-saved metric retained with definition | Outcomes and statistics | done |
| [ ] | Per-review WSS and median/IQR; all per-review outcomes and undefined denominators | Results: Workload and per-review outcomes | pending |
| [x] | n of N throughout; named populations; trial labels, PMIDs and record-review observations distinguished | Outcomes and statistics; all Results tables | done |
| [ ] | Confirm null-label workload handling and report excluded labelled-metric denominators | Outcomes and statistics; Results: Data flow, linking and leakage | pending |
| [x] | Perfect-recall defect investigation requirement | Outcomes and statistics | done |
| [ ] | Missing-decision counts, fail-closed/override counts and any perfect-recall investigation | Results: Failure handling, human review and external checks | pending |
| [ ] | RCT-only SYNERGY test results and all-test-reviews secondary analysis with RCT filter disabled | Results: Failure handling, human review and external checks | pending |
| [ ] | Assess validation bar jointly: unseen-review coverage, worst-case recall, small reviews and landmark misses | Introduction; Results; Discussion: Interpretation | pending |
| [x] | Include-only labels, title-derived criteria, linking ceiling, single-person design classification and CPU limits | Discussion: Limitations | done |
| [x] | Repeat linked-pooled recall and noisy-negative specificity qualifications beside results | Results: Recall, small reviews and landmarks; Workload and per-review outcomes | done |
| [x] | No unsupported external benchmark claims and no invented result values | Introduction; Pre-registration; Results | done |
| [ ] | Release URL, code licence/SHA, environments, analysis commands, model artifacts and source access permissions | Data/code availability | pending |
| [x] | Local-only verbatim criteria and no Cochrane text sent to cloud models | Data; Data/code availability; AI use declaration | done |
| [x] | Codex drafting, Claude code review and local Qwen screening roles distinguished | AI use declaration | done |
| [ ] | Exact assistant versions, review scope, model digest and human approval records | AI use declaration | pending |

Source requirements: [original protocol](../../PROTOCOL.md), [amendment](../../protocol/AMENDMENT_v0.2.md), [machine-readable protocol](../../protocol/protocol.yaml), [realised SYNERGY protocol](../../protocol/REALISED_v0.1.md), [deviations](../../protocol/DEVIATIONS.md), [data contract](../DATA_P70.md), [pool methods](../P70_POOLS.md), [cross-encoder documentation](../crossenc.md), and the implementation links in the manuscript. “done” entries must be revisited if the evaluated implementation differs from this draft.

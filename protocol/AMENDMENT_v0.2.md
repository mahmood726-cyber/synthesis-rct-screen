# Protocol amendment v0.2.0 (2026-12-01)

Committed **before any test-split result exists.** At this commit:

- No model has produced output on any SYNERGY test review.
- No model has produced output on any Pairwise70 record.
- The only model outputs that exist are L1 scores on the 6 SYNERGY calibration reviews, which are being computed now.

Everything in v0.1.0 still applies unless this amendment changes it. The amendment is driven by design input from the PI (Mahmood Arai, 2026-12-01), restricted to medical RCTs.

## 1. Primary target and metrics
The target is **recall (sensitivity) of at least 99%**, with specificity of at least 65–75% as the workload aim. This replaces v0.1's "<1% manual screening" framing, which is now a stretch goal.

Every report gives, for each split:

- pooled recall, with the exact one-sided 95% Clopper–Pearson lower bound and the review-level cluster-bootstrap CI;
- **worst-case per-review recall** (the minimum across reviews, naming the review, its n and its misses);
- the same figures for the **small-review stratum** (5–15 included trials), where a single miss in 9 drops that review's recall to 89%;
- specificity and manual fraction (pooled and per-review median/IQR);
- **landmark-trial misses**, which must be zero. The landmark trial of a Pairwise70 review is defined in advance as the included trial with the largest `Weight` in the review's first analysis (Analysis.group = 1, Analysis.number = 1, lowest Subgroup); ties go to the larger total N.

## 2. Architecture (a 3-gate cascade plus recovery)
| Gate | Layer | Role and exclusion rule |
|---|---|---|
| 1 | L1_rct | **RCT filter.** Target recall at least 99.5%. Auto-excludes only clear non-RCTs (animal studies, cohorts, case reports, editorials, reviews); anything uncertain passes on. Current model: the RobotSearch SVM+CNN weights (numpy port) plus rules. A fine-tuned biomedical encoder (RCT vs non-RCT) may replace it if it beats it on calibration. |
| 2 | L2_pico | **The primary ranker.** A continuous, calibrated score for each (PICO criteria, abstract) pair. Planned: an ensemble of 2–3 biomedical cross-encoders (~110–300M parameters). The current fallback is TF-IDF or frozen embeddings plus logistic regression. The auto-exclude line is set by empirical calibration on the held-out calibration reviews only (section 3). |
| 3 | L3_llm | **The quote-checker**, run only on the borderline band (target 10–15% of records). It defaults to KEEP. It may exclude only when it returns (a) a VERBATIM quote from the abstract and (b) a VERBATIM quote of an exclusion rule from the review's criteria text, both confirmed programmatically as exact substrings of the text it was sent (normalised only for whitespace and Unicode NFC). The LLM's claims are never trusted on their own. Anything ambiguous goes to a human. |
| — | L4_recovery | Recovery flags (prior meta-analyses, registry ids, near-duplicate titles). It never excludes. |

The combiner defaults (L3 in audit mode, so it can only add human review; directional contradictions) stay in force.

## 3. Data: Pairwise70 as the primary RCT-review source
**Source:** the Pairwise70 R package v2.0.0 (2026-01-15, installed copy, used read-only): 501 Cochrane intervention reviews, 86,492 trial-by-analysis rows, and 10,581 distinct (review, trial) pairs.

- The PI describes Pairwise70 as 595 reviews and about 50,000 per-trial rows. The installed v2.0.0 has 501 reviews, and its 86,492 rows reduce to 10,581 distinct trials. Results are reported against the version actually used.
- Pairwise70 is a third-party extraction, not Cochrane primary data.

**Label meaning, and its limit:** Pairwise70 lists the trials that were **pooled** in an analysis.

- They are treated as **included-only** positives.
- They undercount true includes, because included-but-not-pooled studies are missing. So "recall" here is recall of pooled trials.
- Negatives do not come from Pairwise70. They come from reconstructed search pools and, where obtainable, Cochrane excluded-studies lists. Records excluded only at full text are hard negatives, and a pool negative may in fact be an unpooled include. Specificity is therefore a lower bound and recall an approximation; both are stated with every result.

**Linking trials to PMIDs:** each (review, "Author Year") label is matched to a PubMed record, with the method and a confidence (high / medium / low / none) recorded.

- Primary analyses use **high-confidence links only**.
- Unlinked trials are counted and reported, never dropped silently.

**Criteria:** PICO criteria come from each review's published criteria, cited by DOI.

- Stored criteria are structured paraphrases and short factual fields, never copied review text.
- Cochrane text is never sent to cloud models. Only public, openly licensed data may go to cloud models.

**Additional sources:** SYNERGY (as in v0.1) and ClinicalTrials.gov–PubMed linked RCTs.

## 4. Splits: by review and by trial
1. Build components: two Pairwise70 reviews belong to the same component if they share a high-confidence included PMID (union-find over shared PMIDs). Every review in a component goes to the same split, so **no trial appears in two splits.**
2. **SYNERGY overlap:** a component that shares any PMID with a SYNERGY review takes that SYNERGY review's split (calibration or test), and SYNERGY's own split is never changed.
3. Rank the remaining components by sha256(`srs-2026-12-01:p70:` + the lowest CD number in the component).
4. Walking that order, assign components to **test** until test has at least 60 reviews, **including at least 20 small reviews** (5–15 linked included trials). Small-review components are taken first in hash order until the small quota is met, then the walk continues. Next, assign components to **calibration** until it has 70 reviews. Everything else goes to **train**.
5. A component that would push test or calibration past 1.5 times its target is skipped and goes to train.
6. The realised split (`protocol/splits_p70.json`) is written by code and committed, with its SHA, after linking finishes and before any model output on Pairwise70 records.

## 5. Validation bar (Stage-0 preprint)
The bar is pooled and worst-case per-review recall across **at least 50 unseen RCT reviews**, including small ones, with zero missed landmark trials.

- SYNERGY's primary test population is a single review (see REALISED_v0.1.md). It remains a secondary, external check.

## 6. Unverified claims: do not cite
These figures appeared in source material but have not been checked against a fetched primary source. They must not appear in the repo, reports or manuscript as fact until they have been verified:

- TITAN v7.5's "3.85M decisions"
- "CoreSR 85-review benchmark"
- the October 2026 "Jev" benchmark
- the Cochrane RCT classifier's "99.64%"
- the model-name comparisons in the PI's source text
- **the TITAN-SR baseline (90.2% median specificity at 99% recall, 3,434 reviews) from the original brief**, which is also unverified and is no longer quoted as a baseline until its paper has been fetched.

## 7. Deployment (not part of the evaluation)
Gates 1–2 should be quantised ~110M encoders exported to ONNX (~60–110 MB) so they can run locally, including in the browser (ONNX Runtime Web/WebGPU). A multilingual encoder (Chinese/English, ChiCTR) is a later extension.

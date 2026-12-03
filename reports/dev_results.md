# Development results (validation data only; NOT protocol test results)

## Gate 2 candidate: tiny-biobert cross-encoder (2026-12-02)
- **Model:** `nlpie/tiny-biobert` (4 layers, 312 hidden), fine-tuned on the CPU workstation (3 threads).
  - 1,348 steps, batch 16, 2 epochs over 10,779 pairs from 400 Chan train reviews (after the D1 leakage filter).
  - Training loss 0.662 → 0.310; validation loss 0.391.
- **Criteria:** derived from review TITLES only (`scripts/chan_public_criteria.py`). No Cochrane objective or selection-criteria text is used.
- **Validation:** 200 Chan validation reviews, 12,440 pairs (6,503 positive = passed title/abstract screening).
- **Results at the threshold reaching 99% pooled validation recall (t = 0.0286):**

  | Measure | Result |
  |---|---|
  | Pooled recall | 6,438/6,503 = 99.0% (one-sided 95% lower bound 0.9877) |
  | Reviews with any miss | 19/200 |
  | Worst review | chan:MR000035, 1/35 (a Cochrane *methodology* review, not an intervention review) |
  | Small stratum (5–15 positives) | 653/655 recall; 2/66 reviews with a miss |
  | Specificity, pooled | 1,233/5,937 = 20.8% |
  | Specificity, per-review median | 17.3% (IQR 9.8–29.5%, n = 200) |

- **Reading:**
  - This is below the TF-IDF L2 recorded earlier (median per-review specificity 34.1% over 794 Chan validation reviews). That comparison is not like-for-like: the TF-IDF model used the full ingested criteria, including Cochrane selection-criteria text, and a larger validation set.
  - Chan negatives are on-topic excluded studies (hard negatives), so none of these numbers transfer to search-pool specificity.
- **Open item:** methodology reviews (MR*) are in the Chan corpus. Excluding them needs a pre-declared rule before any test use.

## Gate 2 members and ensemble: BiomedBERT + BioLinkBERT (Kaggle GPU, 2026-12-02)
- **Members:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` and `michiyasunaga/BioLinkBERT-base`, fine-tuned on Kaggle on the same Chan train pairs and title-derived criteria as tiny-biobert.
- **Validation:** the same 200 Chan validation reviews and 12,440 pairs (6,503 positive). Each member's threshold gives 99% pooled validation recall.
- **Rules, fixed before the BioLinkBERT scores were seen** (`scripts/ensemble_val.py`):
  - ensemble score = the mean of the member logits;
  - union comparator = keep if either member keeps;
  - Gate 3 band = records between a band floor and the ensemble threshold.
- **Label caveat:** Chan label 1 = passed title/abstract screening. "Recall" here is agreement with title/abstract decisions, not trial retention. Most of the 65 misses are non-trial records (narrative reviews, commentaries, guidelines, cohorts). By my own reading of the titles (not independently checked), about 3–4 look like genuine trials.

| Model | Recall (pooled) | Reviews with a miss | Worst review | Small stratum (5–15 positives) | Specificity (pooled) | Specificity (per-review median) |
|---|---|---|---|---|---|---|
| BiomedBERT | 6,438/6,503 | 22/200 | chan:CD009182 2/7 | 647/655 (4/66 reviews with a miss) | 2,535/5,937 = 42.7% | 41.7% |
| BioLinkBERT | 6,438/6,503 | 27/200 | chan:CD009182 4/7 | 648/655 (4/66) | 2,866/5,937 = 48.3% | 46.0% |
| Ensemble (mean logit) | 6,438/6,503 | 26/200 | chan:CD009182 2/7 | 647/655 (4/66) | 2,948/5,937 = 49.7% | 50.0% |
| Union (either member keeps) | 6,470/6,503 | 15/200 | chan:CD009182 4/7 | 650/655 (3/66) | 2,258/5,937 = 38.0% | 35.1% |

**Gate 3 band options.** The "upper bound" assumes Gate 3 keeps every band record. Gate 3 can only cut specificity *gains*, never recall below the ensemble line.

| Band floor (pooled recall) | Records sent to Gate 3 | Includes in band | Recall upper bound | Reviews with a miss | Worst review | Small stratum | Specificity if all kept |
|---|---|---|---|---|---|---|---|
| 0.995 | 764/12,440 | 33 | 6,471/6,503 | 15/200 | CD009182 4/7 | 651/655 | 37.3% |
| 0.998 | 1,672/12,440 | 52 | 6,490/6,503 | 8/200 | CD009182 6/7 | 653/655 | 22.4% |
| 0.999 | 1,880/12,440 | 59 | 6,497/6,503 | 5/200 | CD009182 6/7 | 654/655 | 19.0% |
| 1.0 | 2,847/12,440 | 65 | 6,503/6,503 | 0/200 | — | 655/655 | 2.8% |

- **Reading:**
  - The ensemble gains specificity over the better member (49.7% vs 48.3% pooled) at equal pooled recall. It does not improve the worst review.
  - CD009182's misses are narrative reviews, and Gate 3 is not tuned to rescue them. Real trial recall for small reviews has to be measured on Pairwise70 (study lists of included trials), not on Chan labels.
  - The 1.0 floor reaches 6,503/6,503 only by sending nearly every negative to Gate 3. That is a defect signal, not a result.
- **Gate 3 development run (floor 0.998):** every band positive (52) plus 100 of the 1,620 band negatives (seed 20261202) go to qwen3:4b, with title-derived criteria as its "verbatim" text. Results below once complete.

## Pre-declared: end-to-end development run on small calibration reviews (declared before any run)
- **Subset (fixed now, before any pipeline output):** the Pairwise70 *calibration* reviews with 5–15 includes in their pool, restricted to pools of ≤1,000 records. These 8 of 34 small calibration reviews were chosen for the CPU workstation budget:
  - CD008858, CD009609, CD015520, CD015524, CD015584, CD015462, CD015003, CD003477;
  - 4,191 records in total.
- **Selection bias, stated up front:** small pools come from narrow searches, so these reviews are not representative of the 34. Results describe this subset only.
- **Configuration:**
  - pools are RCT-filtered, so `--search-rct-filtered` applies (D3: Gate 1 not applied);
  - Gate 2 = the BiomedBERT + BioLinkBERT mean-logit ensemble, threshold at 99% pooled Chan validation recall, band floor at 99.8% (`$SRS_DATA/runs/l2_ensemble.json`, built from `ensemble_val.json`, git `47f5e8d`);
  - `--l3-mode adjudicate --l3-budget 0`: every band record goes to HUMAN. Gate 3 is evaluated separately.
- **Denominator:** includes found *in the pool*. Includes the search did not retrieve are search failures, are reported separately and are not counted against screening.
- **Reported:** pooled and per-review recall (n of N), the worst review, specificity and manual fraction, all via `srs.bench.evaluate`.

## Open blocker: ONNX export parity (2026-12-02)
- `scripts/export_onnx.py` refused both members on its own parity gate. Max |ONNX − torch| in probability:
  - BiomedBERT: float 0.0240, int8 0.0236;
  - BioLinkBERT: float 0.190, int8 0.184.
- The float graph already diverges, so quantisation is not the cause.
- **Hypothesis (untested):** the graph was traced on one padded two-pair batch, and SDPA attention's mask handling is shape/data dependent. Tracing freezes those branches (the trace warned on `torch.where(mask…)` and `aten::index`).
- **Test:** re-export with `attn_implementation="eager"`; float parity must reach ≤1e-5.
- Not on the critical path: the pipeline scores with PyTorch. No ONNX model is used until the gate passes.
- `$SRS_DATA/onnx/*` holds the refused artefacts (marked `verified: false`) and must be cleared before a re-export.

## Result: end-to-end development run, 8 small calibration reviews (Chan-calibrated Gate 2)
- **Run:** pipeline at `aac3f19`, Gate 1 not applied (D3), Gate 3 budget 0. 4,191 records, 4,173 labelled, 74 includes. Scoring took about 75 min on the CPU workstation.
- **Recall:**
  - 74/74 pooled (exact one-sided 95% lower bound 0.960);
  - worst review CD003477, 15/15;
  - 0/8 reviews with a miss;
  - 0/6 matched landmarks missed.
  - **The evaluator flags every review at 100%. The reason is below: almost nothing was excluded.**
- **Specificity:**
  - 19/4,099 = 0.46% pooled; per-review median 0.17%;
  - manual fraction 4,154/4,173.
- **Root cause, measured on the decision log:**
  1. **Gate 2 scored every record** (no fail-closed beyond 27 missing abstracts), but the Chan-transferred threshold is far too low for search pools. Only 576/4,191 records fell below it, and 556 of those were inside the band, which goes to HUMAN with Gate 3 off. On these reviews Gate 2 has AUC 0.891 and every scored include is at logit ≥ −1.25. Fix: D4.
  2. **L4 recovery forced 1,024/4,191 records (24%) to HUMAN:**
     - 725 for `registry_id` (any trial-registration ID);
     - 364 for `possible_secondary_report`.
     - This is a large manual-load source independent of the gates and needs its own review.
- **Not a result:** a threshold anywhere from −3 to −1.25 would have kept 72/72 and excluded 46–56% of negatives here. Those values were read off this data, so they are optimistic and not reportable.

## Result: Gate 3 (qwen3:4b quote-checker) on the Gate 2 band, Chan validation (pre-declared at `47f5e8d`)
- **Band:** floor at 99.8% pooled recall. 1,672 of 12,440 validation records fall in the band, 52 of them includes.
- **Sample:** all 52 includes, plus 100 of the 1,620 band negatives (seed 20261202).
- **Includes kept:** 52/52, in every review:
  - CD009182 4/4;
  - CD008350 1/1;
  - CD009609 1/1.
  - Gate 3 caused no misses.
- **Negatives excluded:** 0/100 sampled (0 of 1,620 projected).
  - Flags: 89 no violation, 7 unclear, 4 inconsistent (a "violates" paired with an "unclear" verdict, correctly routed HUMAN).
- **Root cause of zero exclusions:** the criteria given to Gate 3 here are title-derived (question / population / intervention only). These band negatives are on-topic exclusions, and their exclusion reasons are not stated in a title. The model therefore finds every criterion "met" and has no rule text to quote a violation against. Gate 3 can only exclude on a verbatim rule quote, so it correctly does nothing.
- **Reading:**
  - Safe (zero recall cost) but no specificity gain on Chan.
  - Gate 3's value has to be measured on Pairwise70, where it sees the verbatim selection criteria. That run stays local (a local GPU-less machine, no cloud).
  - Throughput: about 110 s per record on a local GPU-less machine today (measured earlier at 40 s), so roughly 33 records per hour.

## Pre-declared: Gate 3 on Pairwise70 calibration with verbatim criteria (declared before D4 output exists)
- **Band:** the D4 band f2 ≤ ensemble logit < t2, applied to the D4 scored calibration sample (`g2_p70_cal_scores.jsonl`).
- **Sample:** every include in the band, plus up to 150 band negatives drawn with seed 20261204 (sorted keys, `random.Random(seed).sample`).
- **Gate 3 input:** `criteria_verbatim.jsonl` (local only; never sent to a cloud model), qwen3:4b on a local GPU-less machine.
- **Report:**
  - includes kept, n of N, per review and for the small stratum;
  - negatives excluded, n of N sampled, with the band projection;
  - every flag;
  - every exclusion of an include, quoted with its rule quote.
- **If D4 finds no threshold,** this run is not done and is recorded as such.

## Result: L4 recovery veto cost at the frozen D4 threshold (development measurement)
- **Script:** `scripts/l4_veto_cost.py`. L4 ran on each full calibration pool (offline, no NCT resolution). Output `runs/l4_veto_cost.json` (sha256 `8aee9da7bd50aee4e3cbdbf29de61ce4f5f7d593038b00446dd67f9f7dae9550`).
- **Cost:** L4 forces 158/1,579 sampled non-includes below t2 back to HUMAN (10.0%).
  - `possible_secondary_report` (title Jaccard ≥ 0.8 within the pool): 143.
  - `registry_id`: 15.
- **Rescues:** 0/1. The single include below t2 (CD006257, pmid 22718189) carries no L4 flag.
- **Reading:** on Pairwise70 pools the registry-ID veto is cheap (15 records); the secondary-report check is the main cost. In the earlier 8-review e2e run, registry_id flagged 709 negatives. That run had all 4,191 pool records, not a sample below t2, so the two figures are not comparable. No rule changed; narrowing either veto is a decision for Mahmood.

## Result: Gate 3 on Pairwise70 calibration with verbatim criteria (pre-declared at `47fa7bd`)
- **Run:** `scripts/gate3_p70_band_eval.py`, qwen3:4b (digest 359d7dd4bcda) on a local GPU-less machine, D4 band f2 = −5.7218 ≤ logit < t2 = −4.65. Output `runs/gate3_p70.json` (sha256 `d4d7c7d6cd6cd67b502d500a8ecb93d2cf46d04d6b6874730653f226d35c3bfd`), rows `runs/gate3_p70_rows.jsonl` (sha256 `bba506271b04aff0909fcd4174446b0971ac15dc9317a177097eafefe5dac1b6`).
- **Includes kept:** 1/1 (CD006257 pmid 22718189, verdict include). The band held only one include, so this run says almost nothing about Gate 3 recall.
- **Negatives excluded:** 0/150 sampled (band has 1,576; projected 0). All 151 records routed HUMAN.
- **Flags:** llm_no_violation 122; llm_unclear 19; llm_inconsistent 9; llm_output_truncated 1; layer_error 1 (the same record: hit num_predict=700).
- **Root cause, from the raw outputs:**
  - In 122/150 the model judged every criterion met. Pairwise70 negatives are "not a linked pooled include", which includes records excluded only at full text or not pooled, so many may be genuinely eligible at abstract level. How many is unmeasured.
  - The 9 "inconsistent" records are the model claiming a violation while giving an overall verdict of unclear. Their quotes do not support a violation, e.g. population "violates" with abstract quote and rule quote both "[quote removed for public release]". The consistency check routing these HUMAN is the fail-closed design working; relaxing it would let incoherent output exclude records.
- **Reading:** with a 4B model, Gate 3 removed nothing on either Chan (0/100) or Pairwise70 (0/150). As configured it adds human-review cost only through time, not exclusions. Options (a larger local model, or Gate 3 off so the band goes straight to HUMAN) are a decision for Mahmood; nothing changed.

## Result: e2e on the 8 small calibration reviews with frozen D4 Gate 2 (development run)
- **Run:** same records and split as the pre-declared e2e (`7d7f0ef`); pipeline with `--l2-config runs/l2_ensemble_d4.json`, `--search-rct-filtered` (Gate 1 not applicable, D3), Gate 3 budget 0. Output `runs/e2e_small_d4/` (report sha256 `4a347f01a684b671a7f7964cb1cebcb3ae20afc9a508681f6ea9b0a0be348706`; decisions sha256 `4b8223f12243274ab0f332da99ac57da9b6cd6d03c44425dc81d2d34c86ee224`).
- **Recall:** 74/74 (exact one-sided 95% lower bound 0.960); worst review CD003477 15/15; small reviews with a miss 0/8; landmark misses 0 of 6 matched.
- **Specificity:** 1/4,099 (0.02%), down from 19/4,099 with the Chan threshold. Manual fraction 4,172/4,173.
- **Where the records went** (4,191 records):
  - 3,262 scored at or above t2: kept by Gate 2.
  - 901 in the D4 band (f2 ≤ logit < t2): HUMAN, because Gate 3 had no budget. 183 of them also carried an L4 flag.
  - 1 below f2: excluded.
  - 27 with no abstract: HUMAN.
- **Root cause:** the D4 floor rule (lowest calibration-include logit − 0.5) sits lower than the Chan floor, so almost nothing falls below it. Gate 2 removes records only through the band, which needs a working Gate 3. With Gate 3 excluding 0/150 on Pairwise70, the upper bound on what this configuration could remove here is the 718 band records without an L4 flag (718/4,099 = 17.5%), and only if Gate 3 excluded all of them.
- **Recall reads 100% in every review.** Per the targets, that is a defect report: on these pools the system keeps nearly everything, so recall cannot fail.

## Defect fixed: the pipeline did not implement the frozen Gate 1 rule
- Found while checking the e2e logs: the pipeline built Gate 1 with **no model** and the default threshold 0.05. On a search without an RCT filter every abstract would have gone HUMAN (fail-closed, but not the frozen D3 rule).
- **Second mismatch:** the layer excluded more than was calibrated. D3 calibrated "abstract present AND rules NOT_RCT AND P(RCT) < t". The layer also excluded non-primary records whatever the rules verdict, and non-primary records with no abstract. On the 65 in-scope calibration reviews at t = 0.475 the extra predicates would remove 6,687 more records (4,057 with rules verdict RCT, 1,779 UNSURE, 851 without abstract), 0 of them labelled includes. Not calibrated, so now opt-in (`nonprimary_extension`, off by default). Turning it on is a decision for Mahmood and needs its own deviation before test use.
- **Third mismatch:** the combiner flagged any L1 exclusion with P(RCT) within 0.05 of 0.5 as uncertain (HUMAN), a default band not in the calibration. With `--l1-threshold` the combiner now uses t1 with band 0.
- **Fix:** `--l1-weights` + `--l1-threshold` (both required together) load RobotSearch svm_cnn at the frozen threshold. Tests: calibrated-predicate default, opt-in extension, weights loading, refusal without threshold, zero combiner band. Suite 452 passed, 2 skipped.

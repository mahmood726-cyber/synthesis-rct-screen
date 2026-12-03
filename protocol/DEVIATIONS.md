# Protocol deviations log

Each entry records a departure from the frozen protocol text. It says when the deviation happened, why, and whether it can affect any test result.

## D1 (2026-12-01): leakage filter for the Chan corpus (v0.1 `training_corpora.leakage_exclusion`)
- **Protocol text:** drop training records that match SYNERGY test records by DOI, PMID or OpenAlex id.
- **What was done instead:**
  - Chan records carry none of those identifiers. Matching on identifiers alone would have dropped nothing and reported a false zero.
  - Records were therefore matched on normalised title (at least 30 characters).
  - The filter was run against the SYNERGY calibration reviews **as well as** the test reviews.
- **Effect:** this is stricter than the protocol, because it removes more training data. It cannot inflate any test metric.
- **Counts:**

  | Split | Records dropped | Whole reviews dropped |
  |---|---|---|
  | train | 7,689 | 40 |
  | validation | 855 | 2 |
  | internal_test | 996 | 5 |

  Full figures are in `leakage_report.json`.
- **Related definitions, made before any test result:**
  - The `corpus_split` key is the version-free CD/MR number.
  - In the Chan corpus, label 1 means "passed title/abstract screening" (included, or excluded at full text).

## D2 (2026-12-02): SYNERGY Jeyaraman_2020 labels are not an RCT-only set (calibration review)
- **Finding** (calibration data only; no test output involved):
  - Jeyaraman_2020's published review restricts to RCTs searched up to May 2020.
  - Its SYNERGY included records run to **2022**.
  - 32 of its 96 includes are rule-NOT_RCT, and only 52 of 96 abstracts mention randomisation.
  - Some includes are clearly off-topic for a knee-osteoarthritis stem-cell review (e.g. a cerebral-ischaemia pharmacology paper).
  - The design classification in `synergy_review_designs.csv` is correct for the published review but not for SYNERGY's label set. The file is left unchanged.
- **Decision:**
  - Jeyaraman_2020 is not used to calibrate Gate 1 (the RCT filter). It stays in every report, labelled "label set not RCT-only (D2)".
  - The Gate 1 threshold is **not** frozen from SYNERGY. The two clean RCT-only calibration reviews (Oud_2018: 20 includes; van_Dis_2020: 72) give 92 includes. With zero misses that supports a one-sided 95% recall lower bound of only 0.9680, far below the Gate 1 target of 99.5%.
  - Gate 1 will be calibrated on the Pairwise70 calibration reviews, whose positives are pooled trials and therefore RCTs by construction.
- **L1 calibration result** (SVM+CNN; rule NOT_RCT AND P < t; Oud + van_Dis):
  - 0 of 92 includes are excluded at every t up to 0.55. At t = 0.55, L1 removes 301 of 952 records in Oud (31.6%) and 2,183 of 9,128 in van_Dis (23.9%).
  - At t = 0.60, van_Dis loses 5 includes.
  - Source: `runs/l1_calibration_report.json`, from `scripts/l1_calibration_report.py`.

## D3 (2026-12-02): Pairwise70 includes are not RCTs by construction, and Gate 1 has almost nothing to remove from RCT-filtered pools (calibration only)
- **Correction to D2:** D2 assumed Pairwise70 positives are RCTs by construction. They are not. On the 70 calibration reviews (163,433 pool records, 1,003 high-confidence includes), every Gate 1 miss falls in a review whose own SELECTION CRITERIA admit non-randomised designs:
  - CD013800 ("RCTs and NRSIs"): 5 dialysis cohort studies.
  - CD015124 (prognostic cohorts): the 4 of 5 includes Gate 1 rejected, including the review's landmark.
- **Design scope rule** (`srs/p70/design.py`, written after seeing the two reviews above and before any test result):
  - The rule reads only the verbatim SELECTION CRITERIA, never an L1 score.
  - Classes: non_randomised / rct_quasi / rct_only / unknown.
  - Gate 1 scope covers every class except non_randomised. Quasi-RCTs must be kept by an RCT screener, and unknown stays in (fail-closed).
  - The labels for all 501 reviews are in `protocol/p70_review_designs.json`:

    | Split | rct_only | rct_quasi | unknown | non_randomised |
    |---|---|---|---|---|
    | Calibration | 31 | 17 | 17 | 5 |
    | Test | 40 | 8 | 11 | 1 |
- **In-scope Gate 1 calibration** (65 reviews; 921 includes; 148,433 records; `runs/l1_p70_cal_report_d3.json`):
  - Recall is 921/921 for every t ≤ 0.425.
  - Gate 1 excludes **at most 10 of 148,433 records at any grid threshold**.
  - The pools come from RCT-filtered queries (PUB_TYPE or "randomised" in the query), so 161,612 of 163,433 records get rule verdict RCT. Gate 1 has nothing left to remove.
- **Decision:**
  - The pre-declared rule (the largest t with pooled recall ≥ 0.995 and 0 landmark misses) selects t=0.55. That threshold removes 6 records at the cost of 3 includes. The rule is mechanically satisfied but makes no sense, so **the threshold is NOT frozen**. It awaits Mahmood's decision.
  - On a search that already applies an RCT filter, Gate 1 adds risk and no yield. The proposed rule is that Gate 1 runs only on unfiltered searches.
  - The threshold rule should add a worst-review constraint and a minimum-yield condition.
  - SYNERGY pools are unfiltered. There Gate 1 removed 24–32% of records at 0 misses (D2), but over only 92 includes.
- **The non_randomised reviews stay in every Gate 2/3 and end-to-end report.** They are excluded only from Gate 1 calibration, and that scope is reported next to every Gate 1 figure.
- **Decision accepted 2026-12-02** (Mahmood, delegated to dispatch). Implemented before any unfiltered-pool score existed:
  - **Applicability:** Gate 1 runs only on searches without an RCT filter.
    - `L1RCT(search_rct_filtered=True)` and the pipeline's `--search-rct-filtered` route every record HUMAN, with a D3 reason.
    - `threshold=None` does the same (Gate 1 off).
  - **Threshold rule v2** (`scripts/gate1_calibrate.py`): the largest grid t meeting all four conditions:
    - pooled recall ≥ 0.995;
    - **every in-scope review's recall ≥ 0.95**, so a review with fewer than 20 includes may lose none;
    - zero landmark misses;
    - **records removed ≥ 5%** of in-scope records.
  - If no t qualifies, Gate 1 is off. Pools built with the RCT filter, or built before `rct_filter` was recorded, report `not_applicable`.
    - On the existing RCT-filtered calibration pools the report gives `not_applicable` (`runs/l1_p70_cal_report_d3v2.json`).
  - **Calibration data:** unfiltered pools for the same 70 calibration reviews, built with the topic + date query only (`p70_pools.py --no-rct-filter`, out `processed/p70_cal_unfiltered`).

## D4 — Gate 2 threshold recalibrated on Pairwise70 calibration pools (declared 2026-12-02, before any D4 scoring)
- **Trigger:** a development run on 8 small calibration reviews (`reports/dev_results.md`, pre-declared at `7d7f0ef`).
  - The Gate 2 threshold transferred from Chan validation (logit −5.12, P ≈ 0.006) excluded 576/4,191 records.
  - On the same reviews, every scored include sat at logit ≥ −1.25 (AUC 0.891).
  - The Chan negatives are hard on-topic exclusions, so that threshold does not transfer to search pools.
- **Disclosure:** those 8 reviews (CD008858, CD009609, CD015520, CD015524, CD015584, CD015462, CD015003, CD003477) were seen before this rule was written. The rule is fixed without reference to their specific score values. It is also reported with those 8 excluded, as a sensitivity analysis.
- **Data:** all 70 Pairwise70 calibration reviews, using their existing (RCT-filtered) pools. Scored records:
  - every labelled include;
  - a seeded random sample of up to 100 labelled non-includes per review (seed 20261203, `random.Random(seed + index of the review in sorted order)`).
- **Score:** the frozen BiomedBERT + BioLinkBERT mean-logit ensemble (members as in `$SRS_DATA/runs/l2_ensemble.json`). No retraining.
- **Rule:** threshold t2 = the largest t on the grid −8.00 to +4.00 (step 0.05, logit) such that:
  - pooled include recall ≥ 0.995;
  - every review with ≥1 scored include has recall ≥ 0.95;
  - zero landmark misses.
  - If no t qualifies, Gate 2 keeps the Chan threshold.
- **Band floor:** f2 = min(t2, lowest calibration-include logit) − 0.50. Records with f2 ≤ score < t2 go to Gate 3 (adjudicate) or HUMAN; records below f2 are excluded by Gate 2.
- **Reported:**
  - specificity on sampled negatives (n of N sampled, with the per-review sampling fraction);
  - pooled and worst-case per-review recall, n of N;
  - the small stratum;
  - the result with the 8 seen reviews excluded.
- **Out of scope:** L4 recovery overrides. They are measured separately.
- **Freeze:** t2 and f2 are written into this file with the commit SHA before any test-split use.
- **D4 result (frozen 2026-12-03, before any test-split use).** Scores: `runs/g2_p70_cal_scores.jsonl` (7,988 rows, sha256 `572066eddfb60c8f463fde6e58e86c654d87c00b22e62977605e66ae4f066297`). Report: `runs/g2_p70_cal_report.json` (full hashes below). Rule applied by `scripts/gate2_p70_calibrate.py` at `9bf5517`.
  - **t2 = −4.65 logit; f2 = −5.7218 logit.** Config: `runs/l2_ensemble_d4.json`.
  - At t2, all 70 reviews: recall 1,002/1,003; worst review CD006257 46/47; reviews with a miss 1/68; small stratum (5–15 includes) 307/307 in 34 reviews; landmark misses 0; sampled specificity 1,579/6,985 (22.6%; ≤100 sampled negatives per review, not population-weighted).
  - Excluding the 8 seen reviews: t2 and f2 unchanged; recall 928/929; worst CD006257 46/47; small 233/233 in 26 reviews; sampled specificity 1,438/6,185 (23.2%).
  - At f2 Gate 2 alone excludes 3/6,985 sampled negatives. The other 1,576 negatives below t2 are in the band (f2 ≤ logit < t2), as is 1 include (CD006257). So the 22.6% at t2 is realised only through Gate 3 exclusions; with Gate 3 off, band records go HUMAN and Gate 2's own specificity is 3/6,985. (Correction, same day: an earlier wording of this line said the band was ~77% of sampled negatives; that was wrong.)
  - Full hashes: report `7d2369f5682da7ba302ad6f4b556c304ed48c6123b9522e4985fec0154fd861d`; unseen-excluded report `5c9c5157e21d86e87db65af76a9f0f34451b20d31e8725efef558e30b4a4ec87`.
- **D3 result (frozen 2026-12-03, before any test-split use).** Scores: `runs/l1_p70_unf_scores.jsonl` (sha256 `ab1f00bfa74ea757198b9ddea8e1ab1337ca731ac326ce0c55043428412eaf23`). Report: `runs/l1_p70_unf_report.json` (sha256 `4fb5abc643638873da2fcc2fc0bf7c7d43187d3fefb01307257c4abde8ace5e3`).
  - **Gate 1 is ON for searches without an RCT filter, threshold t1 = 0.475** (exclude iff abstract present AND NOT_RCT AND p < 0.475). Searches built with an RCT filter: Gate 1 not applicable.
  - Scope: 65 in-scope calibration reviews (5 reviews whose eligible designs are not RCT-only are out of scope: CD006632, CD013758, CD013800, CD014845, CD015124); 184,249 records; 921 labelled includes; 381 null-label records excluded from recall.
  - At t1: recall 920/921 (Clopper-Pearson 95% lower bound 0.994); worst review CD008552 28/29; reviews with a miss 1/65; landmark misses 0; records removed 112,662/184,249 (61.1%).
  - **Fragility:** the next grid step (0.50) fails the worst-review limit (CD009679 7/8). The chosen threshold sits one step from the edge of the rule.
  - **Denominator caveat:** "records removed" is measured on each search's first ≤3,000 hits in Europe PMC order, with linked includes injected regardless of the query. It is not the workload of the full search.

## D5 — Gate 2 members fine-tuned in-domain on the Pairwise70 train split (declared 2026-12-03, before any D5 pair file, training run or score exists)
- **Trigger:** the D4 end-to-end development run (`reports/dev_results.md`) kept 4,098/4,099 non-includes on 8 small calibration reviews. Gate 2 alone excludes 3/6,985 sampled calibration negatives at f2. The members were trained only on Chan (CLEF-derived) pairs, whose negatives are hard, on-topic exclusions. Pairwise70 search pools are a different distribution.
- **Training data:** the 371 Pairwise70 **train**-split reviews (`protocol/splits_p70.json`). Pools are built by `scripts/p70_pools.py` with the RCT filter and `--cap 1000` (calibration used 3,000; the smaller cap only limits fetch time). Criteria: title-derived `criteria.jsonl` only. No Cochrane objectives, background or selection-criteria text. Records are PubMed/Europe PMC titles and abstracts, which may go to Kaggle (private dataset).
- **Pairs (seed 20261205):** per review:
  - every labelled include with an abstract (at most 40, seeded sample if more);
  - 3 × that number of labelled non-includes with an abstract (at least 20), seeded sample from the pool.
  - Reviews with 0 includes with an abstract are dropped.
  - 30 train reviews (seeded) are held out as training validation, for loss monitoring only. They are never used for any threshold.
- **Leakage exclusion:** a training record is dropped if its PMID appears in any calibration- or test-review link (any confidence), or in any calibration pool. The count is reported.
- **Training:** continue fine-tuning each Chan-trained member (`kaggle_work/output/<member>/final`) with `scripts/train_crossenc.py`: max_steps 3000, batch 16, lr 1e-5, class-weighted BCE, seed 20261202, on a Kaggle GPU. The kernel and run manifest record the code SHA.
- **Known confound (declared now):** 836 of 1,003 calibration includes were not retrieved by their topic query and were injected into the pool. Train pools are built the same way, so a model can learn "injected-looking" versus "query-hit-looking" rather than eligibility, and calibration metrics share the same bias. D5 therefore also reports recall on the **query-retrieved** include stratum separately (n of N). The injected-include result is not evidence on its own.
- **Threshold:** the D4 rule unchanged (same grid, same constraints, same calibration sample of D4 records, same f2 margin), applied to a fresh scoring of that sample by the D5 ensemble. Reported as in D4, plus the retrieved/injected strata.
- **Adoption rule:** the D5 ensemble replaces the D4 ensemble only if all three hold:
  - the D4 rule qualifies a threshold;
  - Gate 2-alone sampled specificity at f2 exceeds 3/6,985;
  - sampled specificity at t2 is at least 1,579/6,985.
  Otherwise D4 stays frozen and the D5 result is reported as a negative development result.
- **Freeze:** as D4. Thresholds and hashes are written here with the commit SHA before any test-split use.

# Synthesis-RCT-Screen (paused)

An attempt at a fail-closed, locally runnable abstract-screening assistant for medical systematic reviews of randomised trials. It was meant as a replacement for TITAN-SR. **The project is paused.** It did not meet its pre-committed go/no-go bar (see [`protocol/GO_NO_GO.md`](protocol/GO_NO_GO.md)). It is published so it can be picked up later.

This is research code. Do not use it to exclude records from a real review.

## What it is
A four-layer pipeline. A layer that fails to load sends records to a human; it never fails open to an exclusion.
- **Gate 1, RCT filter.** A numpy port of RobotSearch (SVM + CNN), with a rules layer. It applies only to searches without an RCT filter (deviation D3).
- **Gate 2, PICO relevance.** A mean-logit ensemble of two cross-encoders, BiomedBERT and BioLinkBERT, fine-tuned on public title-derived criteria and trial abstracts.
- **Gate 3, quote-checker.** A small local LLM (qwen3:4b via Ollama) reviews the borderline band. The default is KEEP. It can exclude only when it quotes both the abstract and the criterion **verbatim**, and both quotes are verified as exact substrings.
- **L4, recovery.** Registry IDs, possible secondary reports and prior-meta-analysis matches force HUMAN.
- **Also included:**
  - a local adjudication UI (`python -m srs.ui`, loopback only);
  - an evaluation harness;
  - a fail-closed test-split runner (`scripts/run_test_eval.py`);
  - a preprint skeleton (`docs/preprint/`).

## Results to date (honest)
All figures are n of N. The test split was **never** unsealed.

**Go/no-go checkpoint** (200 Chan validation reviews: 12,440 records, 6,503 includes, 5,937 non-includes). The bar: at 99% pooled recall, pooled specificity ≥ 70% and no small review (5–15 includes) below 80% recall.

| | Result |
|---|---|
| Gate 2 ensemble, threshold at 99% recall | recall 6,438/6,503; specificity 2,948/5,937 (**49.7%**); per-review median specificity 50.0% |
| Small reviews at that threshold | 647/655 includes kept across 66 reviews; 4 reviews with a miss; worst **CD009182 2/7** |
| Gate 3 on the band (1,672 records; 52 includes, all checked; 100 of 1,620 non-includes sampled) | Gate 3 excluded **0/100** sampled non-includes and 0/52 includes. The connection to the LLM host dropped, so the last 50/152 checked records (16 includes, 34 non-includes) were routed to HUMAN unadjudicated (fail-closed). This cannot change the verdict. |
| **Verdict** | **NO-GO.** Even with Gate 3 excluding every band non-include, specificity could not exceed Gate 2's 49.7% at the 99%-recall threshold, well below the 70% bar. Final system: recall **6,490/6,503 (99.8%)**; specificity **1,328/5,937 (22.4%)** projected, exact bounds 22.4% to 48.0%; 66 small reviews, 653/655 includes kept, worst CD009182 **6/7 (85.7%)**, so criterion (b) was met. |

**Gap to TITAN-SR.** The brief quoted TITAN-SR at 90.2% median specificity at 99% recall over 3,434 reviews. **That figure is unverified**: it was never checked against the paper. Taken at face value, this system's 50.0% median specificity at the same recall leaves a gap of about 40 percentage points.

**Small-review failure.** The cross-encoders rank a few includes of small reviews far down. In CD009182, 5 of 7 includes score below the 99%-recall threshold. Only the Gate 3 band (which then excluded nothing) kept that review above 80%. The band buys recall for small reviews by giving up most of the specificity.

**Pairwise70 development results** (calibration split only; details in `reports/dev_results.md` and `protocol/DEVIATIONS.md`):
- **Gate 2, D4 rule:** recall 1,002/1,003; worst review CD006257 46/47.
  - Gate 2 alone excludes only 3/6,985 sampled non-includes below its floor.
  - The band holds 1,576 of them.
- **Gate 3 (qwen3:4b):** excluded 0/150 sampled band non-includes on Pairwise70 and 0/100 on Chan. It adds review load and removes nothing.
- **Gate 1, D3:** recall 920/921; worst CD008552 28/29; 61.1% of records removed from searches without an RCT filter.
  - This is the one layer that clearly works.
- **End to end, 8 small calibration reviews:** recall 74/74, but only 1/4,099 non-includes excluded.
  - 100% recall here is a defect report: the system keeps almost everything.

## What was tried
1. Two cross-encoder members trained on Chan et al. (2025) title-derived pairs on a Kaggle GPU; mean-logit ensemble; recall-rule thresholds, no calibrator.
2. Recalibrating the Gate 2 threshold on Pairwise70 search pools (D4).
3. Gate 3 with title-derived criteria (Chan) and with full eligibility criteria (Pairwise70, run locally only). Both gave 0 exclusions with a 4B model.
4. L4 veto cost at the D4 threshold: 158/1,579 forced to HUMAN; 0/1 rescues.
5. RobotSearch ported to numpy and validated against upstream's expected scores; Gate 1 threshold frozen on unfiltered pools (D3).
6. **Declared but not run (suspended at the checkpoint):** D5, fine-tuning the members in-domain on the Pairwise70 train split.

## How to resume
- **Data.** Nothing with abstract or Cochrane text is in this repo. Rebuild locally:
  - Chan et al. 2025 corpus: CC BY 4.0, doi:10.17632/7sgmg89zb6.1 (`scripts/ingest_chan.py`, `scripts/filter_leakage.py`);
  - Pairwise70 pools from PMIDs via Europe PMC / NCBI (`scripts/p70_link.py`, `scripts/p70_pools.py`, `docs/P70_POOLS.md`);
  - SYNERGY (`scripts/fetch_synergy.py`).
  - Set `SRS_DATA` to a data directory.
- **Weights.** Not distributed. Retrain both Gate 2 members with the Kaggle kernel: `scripts/build_pairs.py`, then `scripts/kaggle_prepare.py`, then `kaggle/train_kernel.py`. Training took 168 and 174 minutes per member on a Kaggle Tesla T4. Gate 1 needs the upstream RobotSearch weights (GPL-3.0; see `THIRD_PARTY.md`).
- **Protocol.** Read `PROTOCOL.md`, `protocol/AMENDMENT_v0.2.md`, `protocol/DEVIATIONS.md` (D1–D5) and `protocol/GO_NO_GO.md`. Thresholds are frozen before any test-split use; `scripts/run_test_eval.py` refuses to run otherwise.
  - Protocol SHAs in `protocol/` refer to commits in the original private history, which is not published.
  - The public copy was sanitised: host names removed, abstract and criteria quotes redacted, fixtures made synthetic.
- **Tests.** `pip install -r requirements-crossenc.txt` then `python -m pytest -q`.

## Open questions
1. **Is the 70% bar reachable with abstract-level cross-encoders on search pools?** The Chan negatives are hard, on-topic exclusions; perhaps the bar should be read per review rather than pooled.
2. **Would D5 (in-domain fine-tuning) fix Pairwise70 specificity?** Or would it learn "injected include vs search hit"? 836 of 1,003 calibration includes were not retrieved by their topic query.
3. **Does Gate 3 need a much larger model, or full eligibility criteria on every review, to exclude anything?**
4. **Per-review thresholds or ranking-plus-stopping-rules** (rather than one pooled threshold) for small reviews.
5. **Pairwise70 labels mark pooled studies only.** Many "non-includes" may be eligible at abstract level, so specificity there is a lower bound.

## Licence
Code: MIT (`LICENSE`), **except** `srs/layers/robotsearch_port.py` and `scripts/validate_robotsearch_port.py`. Those reimplement RobotSearch (GPL-3.0) and are GPL-3.0. Third-party data and models: see `THIRD_PARTY.md`.

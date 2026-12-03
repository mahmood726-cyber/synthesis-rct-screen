# GO / NO-GO checkpoint (Mahmood's decision, 2026-12-03)

One final checkpoint with a fixed bar. This file is committed and pushed **before** either step below is run for this checkpoint. The bar is not changed after results are seen.

## Bar (set by Mahmood)
On the **200 Chan validation reviews** (`$SRS_DATA/processed/pairs_kaggle/split.json` key `validation`: 12,440 records, 6,503 labelled includes, 5,937 labelled non-includes, all with abstracts), at the **99% pooled-recall operating point**, GO requires all three:
- **(R)** final system pooled recall ≥ 99% (n of N);
- **(a)** final system pooled specificity ≥ 70% (n of N);
- **(b)** no small review (5–15 labelled includes) with final recall below 80% (each reported n of N).

Otherwise the result is **NO-GO**: the project pauses and is published as a public repo per Mahmood's instructions.

## The two steps (no other tuning)
1. **Gate 2 score ensemble.** BiomedBERT + BioLinkBERT, the Chan-trained members (`kaggle_work/output/<member>/final`), with their existing per-record validation scores (`<member>/val_scores.jsonl`, 12,440 rows each). Ensemble score = mean of member logits (`scripts/ensemble_val.py` rule).
   - t = largest score with pooled recall ≥ 0.99.
   - t_low = largest score with pooled recall ≥ 0.998 (the existing `gate3_band_eval.py` default floor).
2. **Gate 3 quote-checker** on the band t_low ≤ score < t. This uses `scripts/gate3_band_eval.py` unchanged at its defaults:
   - target 0.99, floor 0.998;
   - every band include, plus 100 band non-includes seeded with 20261202;
   - qwen3:4b via Ollama on a local GPU-less machine (tunnel `OLLAMA_HOST=http://127.0.0.1:11435`);
   - default KEEP, exclusion only on a verified verbatim quote;
   - public title-derived criteria as the pair file carries them;
   - a fresh cache dir (`$SRS_DATA/cache/l3_gonogo`).

## How the final system is scored (fixed now)
- **Excluded by Gate 2:** score < t_low.
- **Sent to Gate 3:** t_low ≤ score < t. Excluded only if Gate 3 routes EXCLUDE.
- **Kept:** score ≥ t.
- **Recall:** exact. Includes ≥ t, plus band includes Gate 3 did not exclude; every band include is adjudicated.
- **Specificity:** non-includes < t_low (exact), plus band non-includes excluded by Gate 3.
  - Band non-includes are sampled, so the decision uses the **projection**: sampled exclusion fraction × number of band non-includes, rounded.
  - The exact bounds are also reported: lower = only the sampled exclusions; upper = all unsampled band non-includes excluded.
- **Per-review recall** is computed the same way for every small review.
- **Upper bound:** Gate 2's own specificity at t (everything below t excluded) bounds what the two-step system can reach. If it is < 70%, criterion (a) cannot be met. Gate 3 still runs, as instructed, for the record.

## Disclosure
Development results on this same validation set already exist from earlier in the sprint: `runs/ensemble_val.json`, and `runs/gate3_band.json` (commit `2a69b74`, same script and defaults, separate cache). The bar was set by Mahmood, not derived from them. This checkpoint reruns Gate 3 with a fresh cache and reports the rerun.

D5 (in-domain fine-tune) is **suspended** under "no other tuning". Its pool builds were stopped before any pairs or training existed.

## Result
(to be filled after both steps, without editing anything above this line)

**Verdict: NO-GO.** Criterion (a) fails. Scored by the rules above (`scripts/gonogo_final.py`, output `runs/gonogo_final.json`).

| Criterion | Result | Met? |
|---|---|---|
| (R) pooled recall ≥ 99% | 6,490/6,503 (99.80%) | yes |
| (a) pooled specificity ≥ 70% | projected 1,328/5,937 (22.4%); exact bounds 1,328 to 2,848/5,937 (22.4% to 48.0%) | **no** |
| (b) no small review < 80% recall | 66 small reviews, 653/655 includes kept; misses only CD009182 6/7 (85.7%) and CD006810 11/12 (91.7%) | yes |

- **Step 1 (Gate 2 ensemble).** t = −5.1208, t_low = −5.5332. At t: recall 6,438/6,503 and specificity 2,948/5,937 (49.7%), the upper bound for the system. Below t_low: 1,328/5,937 non-includes excluded and 13 includes lost.
- **Step 2 (Gate 3, qwen3:4b).**
  - Band: 1,672 records (52 includes, 1,620 non-includes); 152 checked (all 52 includes plus 100 sampled non-includes).
  - **Gate 3 excluded 0/100 sampled non-includes** and 0/52 includes.
  - Flags: no_violation 91, unclear 7, inconsistent 4.
- **Deviation in execution, disclosed.** The SSH tunnel to a local GPU-less machine dropped after record 101. The last **50/152 records (16 includes, 34 non-includes) were not adjudicated**: `llm_unavailable` routed them to HUMAN, fail-closed, so they count as kept. That machine was unreachable afterwards, and they were not rerun.
  - This cannot change the verdict. Even if all 1,620 band non-includes were excluded, specificity would be 49.7% < 70%.
  - All 4 CD009182 band includes were among the adjudicated records and were kept.
  - The one unadjudicated small-review include (CD009609) would leave that review at 5/6 (83.3%) ≥ 80% even if Gate 3 had excluded it.

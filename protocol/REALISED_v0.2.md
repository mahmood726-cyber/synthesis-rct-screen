# Protocol v0.2.0: what the Pairwise70 split rules produced

Written 2026-12-02, before any model output on any Pairwise70 record. No v0.2.0 rule is changed here.

- **Inputs:**
  - `links.jsonl` from `scripts/p70_link.py`, run over all 501 reviews: 10,581 trial labels, of which 6,406 high confidence, 1,001 medium, 561 low and 2,613 none.
  - 499 of 501 reviews resolved to a PubMed record with a reference list; one lookup failed.
  - Landmarks are linked for 313 of 501 reviews.
  - The sha256 hashes of the inputs are recorded in `splits_p70.json`.
- **Split** (`splits_p70.json`, from `srs.bench.splits.p70_split`, high-confidence links only):

  | Split | Reviews | Small reviews | Forced by SYNERGY overlap | No high-confidence include | High-confidence includes | Landmarks linked |
  |---|---|---|---|---|---|---|
  | test | 60 | 25 | 51 | 1 | 1,359 | 33 |
  | calibration | 70 | — | 24 | 2 | 1,011 | 42 |
  | train | 371 | — | 0 | 31 | 4,036 | 238 |

## Consequences, stated before any result
1. **The SYNERGY-overlap rule dominated test selection.** The committed rule forces a component into a SYNERGY review's split if it shares *any* PMID with that review, including SYNERGY's candidate (non-included) records. 51 of the 60 test reviews were placed this way rather than by hash. The test set's topics therefore lean toward areas SYNERGY's search pools cover. The rule is applied as written; this caveat goes with every test result.
2. **Statistical reach.** With zero misses among 1,359 included trials, the exact one-sided 95% recall lower bound is 0.05^(1/1359) = 0.9978. That is just below the 0.998 that 1,497 trials would give. Within-review clustering makes the pooled bound optimistic, so the cluster bootstrap stays co-primary.
3. **Labels.** Labels are high-confidence pooled trials only (AMENDMENT_v0.2 section 3). Medium- and low-confidence includes have `label: null` and are excluded from recall, and every report states how many.

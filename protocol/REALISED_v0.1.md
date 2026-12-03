# Protocol v0.1.0: what the rules produced

Written 2026-12-01, before any model output on any SYNERGY record. None of the v0.1.0 rules are changed here; this records what they produced.

- **Data:** synergy-dataset 2.2, classic set v1.0: 26 reviews, 169,288 records, 2,834 included. Abstracts are missing for 4,765 records (2.8%).
- **Split** (`splits_synergy.json`, hash rule unchanged):
  - Calibration: Jeyaraman_2020, Oud_2018, Walker_2018, Wolters_2018, van_Dis_2020, van_der_Waal_2022.
  - Test: the other 20 reviews.
- **Design classification** (`synergy_review_designs.csv`):
  - Source: each review's own abstract (OpenAlex record in the package's `metadata_publication.json`), because classic v1.0 carries no eligibility-criteria metadata.
  - Classifier: one person (the build agent), not checked independently. This is a limitation.
  - 4 of 26 reviews restrict design to randomised trials: Jeyaraman_2020, Muthu_2021, Oud_2018, van_Dis_2020.

## Consequence (stated before any result)
The hash rule placed 3 of the 4 RCT-only reviews in calibration. The primary test population is therefore one review, **Muthu_2021: 336 included out of 2,719 records**.

- With zero misses, the exact one-sided 95% lower recall bound is 0.05^(1/336) = 0.9911.
- **SYNERGY alone cannot demonstrate recall at or above 99.8%**, which needs at least 1,497 included records with zero misses.
- All results from one review are also maximally clustered.

The split is **not** re-drawn: changing the salt after seeing where reviews fell would be split-shopping. Instead, protocol v0.2 will add independent RCT-only test reviews before any test output exists (for example the internal-test split of the training corpus and CLEF TAR). Its rules will be fixed from these counts alone, without any model output.

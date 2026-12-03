# Third-party components and data: NOTICE

This repository contains code only. No model weights, no review text and no
abstracts are distributed here; models and datasets are fetched by the user
from their original sources under their own licences.

## Models (fine-tuned by the scripts in this repository; weights NOT included)

| Component | Source | Licence |
|---|---|---|
| BiomedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`) | Hugging Face Hub, Microsoft | MIT |
| BioLinkBERT (`michiyasunaga/BioLinkBERT-base`) | Hugging Face Hub, Yasunaga et al. | Apache-2.0 |
| RobotSearch RCT classifier (Marshall et al. 2018) | github.com/ijmarshall/robotsearch (commit baea95d8). `srs/layers/robotsearch_port.py` re-implements its inference path in numpy and loads the upstream weights, which are not included here. | GPL-3.0 (upstream). The two port files are therefore GPL-3.0 here too. |

## Datasets (not included; fetched or ingested locally by the user)

- **Chan et al. 2025 screening dataset** — CC BY 4.0, doi:10.17632/7sgmg89zb6.1
  (ingested by `scripts/ingest_chan.py`, which records the licence in its manifest).
- **Pairwise70** — the Cochrane-review-derived benchmark described in
  `docs/DATA_P70.md`; data derived from it lives only under `$SRS_DATA` and is never
  committed. Cochrane reviews are referred to by CD number / DOI only.
  No formal citation is recorded in this repository: see upstream.
- **SYNERGY** (classic v1.0, 26 reviews, 169,288 records), fetched with the
  `synergy-dataset` Python package by `scripts/fetch_synergy.py`.
  No citation or DOI is recorded in this repository: see upstream (the `synergy-dataset`
  package / ASReview project) for licence and citation.

`protocol/synergy_review_designs.csv` keeps each review's design label; the supporting
quotes from the reviews' published abstracts are removed in this public release.

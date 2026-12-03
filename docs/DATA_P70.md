# Pairwise70-derived data: shared contract

All of this data lives under `$SRS_DATA/processed/p70/` and is never committed to git. Every file is JSONL (UTF-8, one object per line) unless stated otherwise.

| File | Produced by | Content |
|---|---|---|
| `links.jsonl` | linker | One row per (review, Pairwise70 study label): `{review_id: "p70:CD000028", review_doi, study_label: "Carter 1970", study_year, pmid: str or null, confidence: "high"/"medium"/"low"/"none", method, evidence}`. **Every** distinct study label gets a row; an unlinked label has `pmid: null` and `confidence: "none"`. |
| `criteria.jsonl` | linker | One `srs.records.Criteria` per review. The PICO fields are **short structured paraphrases**, never copied review text. `design: "RCT"`. `source` = `"doi:<review doi>; paraphrased from published criteria"`. |
| `criteria_verbatim.jsonl` | linker | `{review_id, section, text, source_url}`: the review's published eligibility criteria, verbatim. This is **local-only**: never committed, never shown in the UI or exports, never sent to any cloud model. Only the local Gate 3 LLM may read it, and it is the text Gate 3's verbatim exclusion-rule quotes are checked against. |
| `landmarks.json` | linker | `{review_id: pmid}`, following AMENDMENT_v0.2 section 1: the included trial with the largest `Weight` in the first analysis; ties go to the larger total N. Only high-confidence links count. A review whose landmark is unlinked is listed under `"unlinked"`. |
| `pools/<review_id>.jsonl` | negatives builder | `srs.records.Record` candidates for one review. `source` is one of `"p70-include"`, `"pool:pubmed-query"`, `"cochrane-excluded"` or `"pool:ctgov-linked"`. `label`: 1 for a high-confidence include, 0 for a pool record not linked to an include. Includes linked at medium/low confidence are written with `label: null` and left out of the primary analyses. |
| `pools/manifest.json` | negatives builder | Per review: the query used, the retrieval date, counts by source, and how many includes the pool retrieved (an include not retrieved is added anyway and counted as `"include_not_in_pool"`). |

The realised split is `protocol/splits_p70.json`. It is written by `srs.bench.splits.p70_split` from `links.jsonl` (high confidence only) plus the SYNERGY PMIDs, and committed with its SHA before any model output on Pairwise70 records.

Network-heavy work (PubMed E-utilities, Europe PMC) runs on a local GPU-less machine: at most 3 requests/s without an API key, with cached responses.

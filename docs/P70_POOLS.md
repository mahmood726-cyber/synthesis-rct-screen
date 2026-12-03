# Pairwise70 candidate pools

```powershell
python scripts/p70_pools.py --criteria "$env:SRS_DATA/processed/p70/criteria.jsonl" --links "$env:SRS_DATA/processed/p70/links.jsonl" --out "$env:SRS_DATA/processed/p70"
```

The default cap is 3000 records per review (`--cap`). Population and intervention
terms are lowercased, deduplicated and sorted. Terms within each field are ORed;
the two fields are ANDed. Common filler words are removed. The title-derived
`Criteria.question` supplies terms for missing/empty P/I fields. The query adds
the RCT publication type or randomised/randomized in title/abstract, and a first
publication window from 1000-01-01 through December 31 of the review year.
This is a reconstructed search, not the review's original search.

`Criteria` has no year field. By default the builder looks up the review DOI from
`Criteria.source` or `links.review_doi` in Europe PMC and uses its publication
year. It never substitutes a linked trial's year or the current year. Missing or
ambiguous metadata is an error. Supply `--review-years years.json` (an object
mapping review IDs to integer publication years) or `--review-year 2018` to
override this lookup. `--only p70:CD000028` selects individual reviews.

Searches use Europe PMC core REST results with cursor paging. Successful
responses are cached by exact URL, including timestamps. A run uses at most two
Europe PMC requests per second and one NCBI request per second, including
retries. Failures retry four times with exponential backoff and numeric
Retry-After support. HTML, malformed JSON/XML and invalid response structures
are errors and are never cached. NCBI ESearch/EFetch is used only after Europe
PMC failure or a missing PMID; disable it with `--no-ncbi-fallback`. NCBI search
fallback supports caps up to 10000 and records the translated query separately.
Rate limits apply to this process; concurrent jobs have their own budgets.

All distinct linked PMIDs are reserved within the cap. Missing linked records
are fetched individually, including uncertain links. If necessary, injected
records displace the last unlinked query records. A cap smaller than the number
of distinct linked PMIDs fails explicitly; increase it. An unfetchable include
fails that review without committing an incomplete pool. High confidence wins
if multiple study labels link to the same PMID. High-confidence includes receive
label 1, medium/low receive null, and remaining candidates receive 0.
Unlinked study rows are counted separately. Missing abstracts remain null.

Files are `pools/<percent-encoded-review-id>.jsonl`, so `p70:CD000028` becomes
`pools/p70%3ACD000028.jsonl` on every OS (a colon is illegal in a Windows filename).
Record review IDs remain unchanged. `pools/manifest.json` contains a `reviews`
object keyed by original review ID, with each entry's relative `file` path,
exact Europe PMC query, executed fallback query if applicable, retrieval date,
response timestamps, publication window, source/label counts, cap, query counts,
unlinked counts, and content checksum. Source values are `p70-include` and
`pool:europepmc-query`, as required for this builder; the latter supersedes the
older source list in DATA_P70.md. The manifest's `provider` identifies a fallback
retrieval even though the source remains the reconstructed Europe PMC pool.

`include_not_in_pool` counts unique high-confidence PMIDs absent from the capped
query retrieval **before** injection. `includes_retrieved` and `query_recall`
use that same denominator; query recall is null when there are no high-confidence
PMIDs. Raw hit count, retrieved candidate count and displaced query-record count
are separate fields. The cap can reduce measured query recall.

Each completed review and manifest update is atomic. Re-running skips outputs
whose inputs/settings fingerprint and content checksum still match. Interrupted
reviews replay their cached pages; changed inputs rebuild the affected review.
The cache deliberately fixes the retrieved snapshot. To refresh bibliographic
data, use a fresh output/cache directory. The CLI prints aggregate counts only.

Pairwise70 positives are pooled trials only. Label-0 candidates can be true
included-but-not-pooled studies. No model cleans the negatives. Specificity is
a lower bound and recall an approximation, as stated in amendment v0.2 section 3;
this qualification is also stored in every review's manifest entry.

API references: [Europe PMC API reference](https://europepmc.org/docs/EBI_Europe_PMC_Web_Service_Reference.pdf)
and [NCBI E-utilities reference](https://www.ncbi.nlm.nih.gov/sites/books/NBK25499/).

## Known label noise (coordinator review)
- A query hit for an included study that carries no PMID, or a secondary report of an included trial, cannot match a link by PMID and is labelled 0. Pool negatives are therefore noisy upward-biased exclusions: measured specificity is a lower bound (AMENDMENT_v0.2 section 3).

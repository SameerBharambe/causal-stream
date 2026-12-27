# Dataset Licenses and Restrictions

Generated at 2026-12-24T06:16:56Z. This is an engineering record, not legal advice. Verify terms with the publisher before any redistribution or commercial use.

## Summary of flags

| Dataset ID | License | Commercial / revenue-bearing use | Redistribution | Claim policy |
|---|---|---|---|---|
| `movielens-32m` | GroupLens MovieLens usage license (research only) | Forbids commercial or revenue-bearing use without prior permission from GroupLens; acknowledgment of GroupLens required. | Do not redistribute raw ratings; keep raw archive out of the repository; cite the dataset and README terms. | NO commercial/revenue-bearing claims |
| `hetrec2011-lastfm-2k` | HetRec 2011 dataset terms (research use; cite the workshop paper and follow the bundled README) | Research-only terms as stated by the dataset README; no commercial claims without separate permission. | Do not redistribute raw files; cite the workshop paper. | NO commercial/revenue-bearing claims |
| `kuairec-v2` | Repository LICENSE is CC BY-SA 4.0; Zenodo API metadata lists CC BY 4.0 (discrepancy noted; treated conservatively as CC BY-SA 4.0) | CC BY-SA 4.0 permits commercial use with attribution and share-alike; the research program makes no commercial claims and treats the stricter repository license as controlling. | Attribution required; derivative data distributed under the same CC BY-SA 4.0 terms; raw archive is not committed. | Commercial claims allowed with attribution |
| `open-bandit-dataset-men-v1` | Open Bandit Dataset: CC BY 4.0 per the paper (ZOZO Research); code in zr-obp is Apache-2.0 | None stated under CC BY 4.0; attribution required; no production ZOZOTOWN claims. | Attribution required under CC BY 4.0; raw archive not committed. | Commercial claims allowed with attribution |
| `amazon-digital-music-2023` | No explicit license field in the Amazon Reviews 2023 README/dataset card at acquisition time | Unclear license; treat as research/evaluation terms only; no commercial or revenue-bearing claims; do not redistribute raw review text. | Do not redistribute raw review text or metadata; only derived aggregates and checksums are committed. | NO commercial/revenue-bearing claims |
| `amazon-gift-cards-2023` | No explicit license field in the Amazon Reviews 2023 README/dataset card at acquisition time | Unclear license; treat as research/evaluation terms only; no commercial or revenue-bearing claims; do not redistribute raw review text. | Do not redistribute raw review text or metadata; only derived aggregates and checksums are committed. | NO commercial/revenue-bearing claims |
| `amazon-magazine-subscriptions-2023` | No explicit license field in the Amazon Reviews 2023 README/dataset card at acquisition time | Unclear license; treat as research/evaluation terms only; no commercial or revenue-bearing claims; do not redistribute raw review text. | Do not redistribute raw review text or metadata; only derived aggregates and checksums are committed. | NO commercial/revenue-bearing claims |
| `amazon-subscription-boxes-2023` | No explicit license field in the Amazon Reviews 2023 README/dataset card at acquisition time | Unclear license; treat as research/evaluation terms only; no commercial or revenue-bearing claims; do not redistribute raw review text. | Do not redistribute raw review text or metadata; only derived aggregates and checksums are committed. | NO commercial/revenue-bearing claims |
| `criteo-1tb-shard-day2015-02-15` | cc-by-nc-sa-4.0 (per Hugging Face criteo/CriteoClickLogs dataset card) | Non-commercial use only; share-alike; no commercial claims may be derived. | Share-alike applies to derivatives; raw parquet not committed. | NO commercial/revenue-bearing claims |

## Flags that constrain this program

- **MovieLens 32M (GroupLens):** usage terms forbid commercial or revenue-bearing use without prior permission from GroupLens, and require acknowledgment. Treated as research-only; no commercial claims.
- **HetRec 2011 Last.fm 2K:** bundled README terms and workshop citation required; treated as research-only.
- **KuaiRec v2.0:** the repository `LICENSE` is CC BY-SA 4.0 while the Zenodo API metadata lists CC BY 4.0. This program records the discrepancy and treats CC BY-SA 4.0 as controlling (attribution + share-alike).
- **Amazon Reviews 2023:** no explicit license field was found in the README/dataset card at acquisition time. Treated as research/evaluation terms only, with no commercial claims and no raw-text redistribution.
- **Open Bandit Dataset:** CC BY 4.0 per the paper (ZOZO Research); attribution required; only the men campaign was used; no claims about production ZOZOTOWN policies.
- **Criteo 1TB (shard):** Hugging Face license `cc-by-nc-sa-4.0` (non-commercial, share-alike). Partial scope (one 93 MB shard of one day) and no commercial claims.
- **MIND (not acquired):** Microsoft Research License requires explicit acceptance; not accepted on the user's behalf and not downloaded.
- **Yelp (not acquired):** download returned HTTP 403; academic/usage terms; not pursued.
- **KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket, Netflix Prize (not acquired):** terms/registration/size were not pursued; no alternative or mirror was used.

## Rules applied

1. Every acquired raw archive was checksummed; README/usage terms were checked before running experiments.
2. No license agreement was accepted, no account was registered, and no restricted dataset was accessed on the user's behalf.
3. Raw datasets and processed arrays are not committed; only checksums and derived aggregate metrics are committed.
4. No dataset substitution was performed silently. Partial scopes (Criteo one shard, Open Bandit men campaign, four Amazon categories) are labeled in every artifact and report.
5. A dataset flagged `commercial_claim_allowed=false` cannot be used for commercial or revenue-bearing marketing claims, regardless of metric values.

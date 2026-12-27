# Dataset Coverage Report

Generated at 2026-12-24T07:23:01Z from `research/datasets/registry.yaml` and frozen artifacts.

## Summary

- Registered datasets: 17; acquired: 9; blocked/partial/not acquired records: 8.
- Acquired domains: movies (MovieLens 32M), music (Last.fm 2K), short video (KuaiRec v2.0), fashion e-commerce impressions with logged propensities (Open Bandit men campaign), e-commerce reviews across four Amazon categories, display-advertising CTR (Criteo one shard).
- Not covered: news recommendation (MIND blocked by MSR license), local-business reviews (Yelp blocked by 403/terms), full 24-day Criteo (size), KuaiRand/KuaiSAR/YOOCHOOSE/Retailrocket/Netflix (terms/registration/size), the other 29 Amazon categories (Amazon Reviews 2023 has 33 categories plus Unknown; 4 are used here).

## Coverage matrix

| Domain | Dataset | Task families | Scale | Seed/timestamp/exposure realities | License flag | Results artifact |
|---|---|---|---|---|---|---|
| movies / general recommendation | `movielens-32m` | general_recommendation, sequential_ranking, content_cold_start | 32,000,204 rows | Per-rating Unix timestamps (second resolution); No exposure log, no propensities, no randomized recommendations. Logged ratings are self-select | Research only; no commercial/revenue-bearing use without GroupLens permission; acknowledge Grou | `research/experiments/movielens32m-final-20261224/final.json` |
| music / social tagging | `hetrec2011-lastfm-2k` | general_recommendation, cold_start_content | 92,834 rows | No timestamps for listening events; No exposure log or propensities | Research terms only; cite HetRec 2011; no commercial claims. | `research/experiments/lastfm2k-final-20261224/final.json` |
| short video / micro-video recommendation | `kuairec-v2` | short_video_ranking, exposure_shift_dense_evaluation, watch_ratio_graded_ranking | 12,530,806 rows big_matrix + 4,676,570 rows small_matrix | Big matrix has complete numeric timestamps (no NaN). Small matrix has 181,992 NaN timestamps ou; Big matrix records natural logged exposure without propensities. Small matrix is near-complete  | CC BY-SA 4.0 (repository) vs CC BY 4.0 (Zenodo metadata): treated as CC BY-SA 4.0. | `research/experiments/kuairec-v2-final-20261224/final.json` |
| fashion e-commerce / off-policy evaluation | `open-bandit-dataset-men-v1` | off_policy_evaluation, counterfactual_policy_value | 452,949 rows random/men (evaluated); 4,077,727 rows bts/men (reference) | Complete; Known logged propensities: random/men = 1/34 for every action/position | CC BY 4.0 per paper; cite Saito et al. 2020; only the men campaign was used; bts/all avoided (6 | `research/experiments/open-bandit-men-final-20261224/final.json` |
| e-commerce reviews: Digital_Music | `amazon-digital-music-2023` | ecommerce_sessions, cross_domain_transfer, content_cold_start | 130,434 rows | Per-review Unix timestamps, complete in prepared files; No exposure log or propensities | No explicit license in README/dataset card; research terms only; no commercial claims. | `research/experiments/amazon-digital-music-2023-final-20261224/final.json` |
| e-commerce reviews: Gift_Cards | `amazon-gift-cards-2023` | ecommerce_sessions, cross_domain_transfer, content_cold_start | 152,410 rows | Per-review Unix timestamps, complete in prepared files; No exposure log or propensities | No explicit license in README/dataset card; research terms only; no commercial claims. | `research/experiments/amazon-gift-cards-2023-final-20261224/final.json` |
| e-commerce reviews: Magazine_Subscriptions | `amazon-magazine-subscriptions-2023` | ecommerce_sessions, cross_domain_transfer, content_cold_start | 71,497 rows | Per-review Unix timestamps, complete in prepared files; No exposure log or propensities | No explicit license in README/dataset card; research terms only; no commercial claims. | `research/experiments/amazon-magazine-subscriptions-2023-final-20261224/final.json` |
| e-commerce reviews: Subscription_Boxes | `amazon-subscription-boxes-2023` | ecommerce_sessions, cross_domain_transfer, content_cold_start | 16,216 rows | Per-review Unix timestamps, complete in prepared files; No exposure log or propensities | No explicit license in README/dataset card; research terms only; no commercial claims. | `research/experiments/amazon-subscription-boxes-2023-final-20261224/final.json` |
| display advertising / CTR prediction and calibration | `criteo-1tb-shard-day2015-02-15` | ctr_calibration, probability_calibration, tabular_click_prediction | 1,529,035 rows | No timestamp column. Row order is assumed to preserve chronological ordering as a proxy; No propensities or exposure metadata | CC BY-NC-SA 4.0; partial scope (one shard of one day); no full-dataset claims. | `research/experiments/criteo-shard-final-20261224/final.json` |

## Fields, timestamps and exposure by dataset

### `movielens-32m`

- Fields: ratings.csv: userId, movieId, rating (0.5-5.0), timestamp; movies.csv: movieId, title, genres; tags.csv, tag-genome scores available in raw archive.
- Timestamp quality: Per-rating Unix timestamps (second resolution); processed as int32 offset from 788,918,400; no missing timestamps observed in the prepared file.
- Exposure/propensity: No exposure log, no propensities, no randomized recommendations. Logged ratings are self-selected; not valid for OPE without additional assumptions.
- Missing data: Item metadata available for all 87,585 items in the prepared content file; rating values complete; no missing timestamps.
- Known biases: Self-selection and popularity bias; demographic skew; ratings are influenced by interface and community effects; non-random missingness.
- Official splits: ml-32m ships ratings.csv only with no official train/test split; our protocol uses per-user chronological three-band split with strict timestamp bands and a 600-user cohort (seed 7).

### `hetrec2011-lastfm-2k`

- Fields: user_artists.dat: userID, artistID, weight (listening count); artists.dat: id, name, url, pictureURL; tags.dat / user_taggedartists.dat / user_friends.dat available in raw archive.
- Timestamp quality: No timestamps for listening events; grouped non-temporal per-user 80/10/10 split is used (documented limitation).
- Exposure/propensity: No exposure log or propensities; listening counts are observational and self-selected.
- Missing data: No missing weights in user_artists.dat; artist tag coverage is partial in the archive and unused.
- Known biases: Popularity bias; social-network and tagging population skew; no negative feedback; static snapshot.
- Official splits: No official split; our protocol uses grouped non-temporal per-user 80/10/10 splits over 3 seeds with a fixed 1,200-user cohort.

### `kuairec-v2`

- Fields: user_id, item_id, timestamp, watch_ratio (play_duration/video_duration, clipped at 5 in processed file), play_duration, video_duration (small matrix); video categories and caption-derived category embeddings from kuairec_caption_category.csv (31 anonymous categories).
- Timestamp quality: Big matrix has complete numeric timestamps (no NaN). Small matrix has 181,992 NaN timestamps out of 4,676,570 rows (3.9%); small matrix is used only for the exposure-shift diagnostic, not timestamp-based splitting.
- Exposure/propensity: Big matrix records natural logged exposure without propensities. Small matrix is near-complete (99.6% dense) exposure for its user-item grid, making it suitable for exposure-shift diagnostics; it is not randomized.
- Missing data: Big matrix: no missing timestamps or watch_ratio. Small matrix: 181,992 missing timestamps; watch_ratio complete. Content categories cover 10,728 items with 1-4 categories per item.
- Known biases: Natural exposure bias in the big matrix; dense small matrix is a subset of users/items with near-complete exposure and may reflect collection-window artifacts; short-video popularity skew.
- Official splits: No official single split; KuaiRec papers use random-exposure and temporal protocols. This program uses global 80/90-percentile timestamp cutoffs with a 600-user cohort (seed 7) and a small-matrix dense diagnostic (seed 7).

### `open-bandit-dataset-men-v1`

- Fields: timestamp (impression id in seconds), position (1-3), item_id (0-33 action index), click (0/1), propensity_score (behavior policy probability). Raw logs also contain user/item context features not extracted by the prepared files.
- Timestamp quality: Complete; random/men spans 2019-11-23 to 2019-11-30; impression id = timestamp; 7 daily blocks.
- Exposure/propensity: Known logged propensities: random/men = 1/34 for every action/position; bts/men has small variable propensities (down to 1e-6). Random policy log is used for OPE; BTS log is used only for a descriptive on-policy CTR reference.
- Missing data: No missing fields in the extracted columns. Context features exist in the raw archive but were not used (reward model is context-free position-action).
- Known biases: Single campaign (men) and limited 7-day window; small click counts; synthetic-style target policies are not production policies; overlap depends on the target policy (empirical greedy policy has low ESS).
- Official splits: No official split; our protocol fits reward model and target policy on days 0-2 and evaluates OPE on days 3-6 of random/men, with impression-cluster bootstrap and day-block sensitivity.

### `amazon-digital-music-2023`

- Fields: Reviews JSONL: rating, title, text, images, asin (parent_asin), user_id, timestamp, verified_purchase, helpful_vote (raw archive); metadata JSONL: main_category, title, average_rating, rating_number, features, description, price, images, etc. Prepared arrays keep user_idx, item_idx, timestamp, rating, verified; content file keeps has_meta, avg_rating, rating_number, price, main_category, title_len.
- Timestamp quality: Per-review Unix timestamps, complete in prepared files; exact timestamp ties exist for a few users (reported in validation artifacts: tie users counted, zero temporal violations).
- Exposure/propensity: No exposure log or propensities; reviews are self-selected after purchase/use. Not valid for OPE.
- Missing data: Metadata fields (price, avg_rating, rating_number, title_len) are partially missing for some items; prepared content uses median imputation (single-category protocol) or source-category imputation (cross-category protocol) with a has_meta indicator.
- Known biases: Review selection and purchase bias; verified-purchase mix; category-specific popularity concentration; metadata snapshot includes post-split information (avg_rating/rating_number are full-snapshot aggregates).
- Official splits: No official split; our leave-one-out protocol deduplicates (user,item) keeping the latest review, keeps items with train support >= 5 (single-category protocol), and holds out each user's last two interactions (validation, test). Evaluation cohort up to 400 users (seed 7).

### `amazon-gift-cards-2023`

- Fields: Reviews JSONL: rating, title, text, images, asin (parent_asin), user_id, timestamp, verified_purchase, helpful_vote (raw archive); metadata JSONL: main_category, title, average_rating, rating_number, features, description, price, images, etc. Prepared arrays keep user_idx, item_idx, timestamp, rating, verified; content file keeps has_meta, avg_rating, rating_number, price, main_category, title_len.
- Timestamp quality: Per-review Unix timestamps, complete in prepared files; exact timestamp ties exist for a few users (reported in validation artifacts: tie users counted, zero temporal violations).
- Exposure/propensity: No exposure log or propensities; reviews are self-selected after purchase/use. Not valid for OPE.
- Missing data: Metadata fields (price, avg_rating, rating_number, title_len) are partially missing for some items; prepared content uses median imputation (single-category protocol) or source-category imputation (cross-category protocol) with a has_meta indicator.
- Known biases: Review selection and purchase bias; verified-purchase mix; category-specific popularity concentration; metadata snapshot includes post-split information (avg_rating/rating_number are full-snapshot aggregates).
- Official splits: No official split; our leave-one-out protocol deduplicates (user,item) keeping the latest review, keeps items with train support >= 5 (single-category protocol), and holds out each user's last two interactions (validation, test). Evaluation cohort up to 400 users (seed 7).

### `amazon-magazine-subscriptions-2023`

- Fields: Reviews JSONL: rating, title, text, images, asin (parent_asin), user_id, timestamp, verified_purchase, helpful_vote (raw archive); metadata JSONL: main_category, title, average_rating, rating_number, features, description, price, images, etc. Prepared arrays keep user_idx, item_idx, timestamp, rating, verified; content file keeps has_meta, avg_rating, rating_number, price, main_category, title_len.
- Timestamp quality: Per-review Unix timestamps, complete in prepared files; exact timestamp ties exist for a few users (reported in validation artifacts: tie users counted, zero temporal violations).
- Exposure/propensity: No exposure log or propensities; reviews are self-selected after purchase/use. Not valid for OPE.
- Missing data: Metadata fields (price, avg_rating, rating_number, title_len) are partially missing for some items; prepared content uses median imputation (single-category protocol) or source-category imputation (cross-category protocol) with a has_meta indicator.
- Known biases: Review selection and purchase bias; verified-purchase mix; category-specific popularity concentration; metadata snapshot includes post-split information (avg_rating/rating_number are full-snapshot aggregates).
- Official splits: No official split; our leave-one-out protocol deduplicates (user,item) keeping the latest review, keeps items with train support >= 5 (single-category protocol), and holds out each user's last two interactions (validation, test). Evaluation cohort up to 400 users (seed 7).

### `amazon-subscription-boxes-2023`

- Fields: Reviews JSONL: rating, title, text, images, asin (parent_asin), user_id, timestamp, verified_purchase, helpful_vote (raw archive); metadata JSONL: main_category, title, average_rating, rating_number, features, description, price, images, etc. Prepared arrays keep user_idx, item_idx, timestamp, rating, verified; content file keeps has_meta, avg_rating, rating_number, price, main_category, title_len.
- Timestamp quality: Per-review Unix timestamps, complete in prepared files; exact timestamp ties exist for a few users (reported in validation artifacts: tie users counted, zero temporal violations).
- Exposure/propensity: No exposure log or propensities; reviews are self-selected after purchase/use. Not valid for OPE.
- Missing data: Metadata fields (price, avg_rating, rating_number, title_len) are partially missing for some items; prepared content uses median imputation (single-category protocol) or source-category imputation (cross-category protocol) with a has_meta indicator.
- Known biases: Review selection and purchase bias; verified-purchase mix; category-specific popularity concentration; metadata snapshot includes post-split information (avg_rating/rating_number are full-snapshot aggregates).
- Official splits: No official split; our leave-one-out protocol deduplicates (user,item) keeping the latest review, keeps items with train support >= 5 (single-category protocol), and holds out each user's last two interactions (validation, test). Evaluation cohort up to 400 users (seed 7).

### `criteo-1tb-shard-day2015-02-15`

- Fields: label (click 0/1), 13 integer count features (integer_feature_1..13, missing values present), 26 categorical string features (categorical_feature_1..26, hashed with FNV-1a into 262,144 buckets in our runner). No timestamp column and no feature semantics are disclosed.
- Timestamp quality: No timestamp column. Row order is assumed to preserve chronological ordering as a proxy; this is not verifiable from the shard.
- Exposure/propensity: No propensities or exposure metadata; CTR prediction only, no policy-value claims.
- Missing data: Missing values occur in integer and categorical features; prepared numeric features add missing indicators and a categorical missing-count feature.
- Known biases: Single day, single shard, anonymized features, positive/negative subsampling documented by Criteo, possible unverified row ordering; not representative of full 1 TB results.
- Official splits: No official split for the 1 TB release; our protocol uses row-index 70/15/15 train/validation/test with fixed 2-3 epoch small models and validation-fit temperature scaling.

## Blocked, partial and not-acquired datasets

| Dataset ID | Status | Blocker | Next step to close |
|---|---|---|---|
| `mind-news-recommendation` | blocked_license_acceptance_required | Requires accepting the Microsoft Research License; accounts/agreements cannot be accepted on the user's behalf. | User must accept the Microsoft Research License; do not use unofficial mirrors. |
| `yelp-open-dataset` | blocked_http_403_and_terms | Download returned HTTP 403 and the dataset requires accepting Yelp's license/usage terms. | User must accept Yelp terms and obtain access through an authorized channel. |
| `criteo-1tb-full` | blocked_size_only_one_shard_acquired | Full dataset is ~1 TB; local disk could not hold it. One shard is acquired and reported separately. | Obtain sufficient storage (about 1 TB) and run a streaming multi-day protocol; current Criteo claim is shard-only. |
| `kuairand` | not_acquired_terms_and_size_not_pursued | Registration/terms and size were not pursued within the local budget. | Review KuaiRand terms/registration and size; useful for randomized-exposure validation. |
| `kuaisar` | not_acquired_terms_and_size_not_pursued | Not pursued within the local budget (terms/size). | Review terms/size if joint search+recommendation becomes in scope. |
| `yoochoose-recsys2015` | not_acquired_terms_not_pursued | Terms/registration and size not pursued within the local budget. | Review challenge terms/registration for session-based coverage. |
| `retailrocket-ecommerce` | not_acquired_account_required | Kaggle account/login required; not pursued. | Requires Kaggle account; optional e-commerce events coverage. |
| `netflix-prize` | not_acquired_account_and_terms_not_pursued | Account/terms not pursued; overlapping domain already covered. | Requires account/terms; lower priority because MovieLens 32M covers movie ratings. |

## Coverage gaps and their consequences

- **News recommendation**: no MIND run; no news-domain claim is possible.
- **Local business / POI**: no Yelp run; no local-reviews claim is possible.
- **Full-scale CTR**: only one Criteo shard; AUC/calibration values are shard-specific and must not be compared to published full-Criteo results.
- **Full Amazon catalog**: four categories only; cross-category transfer is limited to two target categories with viable shared-user overlap (25 and 66 users).
- **Randomized exposure**: KuaiRec small matrix is near-complete but not randomized; Open Bandit has real propensities for a logged policy but only for the men campaign. KuaiRand was not acquired, so no randomized-exposure benchmark exists here.
- **Search + recommendation, session-based**: KuaiSAR and YOOCHOOSE were not acquired.

## Real vs synthetic separation

All performance tables in this program come from real, checksummed datasets. Synthetic generators remain confined to unit tests, failure-injection/stress tests, and existing synthetic benchmark documentation; they are not mixed into the real-data tables and are not used to support generalization claims.

#!/usr/bin/env python3
"""Build the dataset registry, per-dataset manifests and registry documents.

Outputs (all deterministic from the local cache and metadata files):
  research/datasets/registry.yaml
  research/datasets/manifests/<dataset_id>.json
  research/datasets/DATASET_CATALOG.md
  research/datasets/DATASET_LICENSES.md
  research/datasets/DATASET_ACQUISITION.md

Raw and processed data stay in gitignored ``research/cache/``; only these
documents, manifests and YAML records are committed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "research" / "cache" / "raw"
PROCESSED = ROOT / "research" / "cache" / "processed"
DATASETS_DIR = ROOT / "research" / "datasets"
MANIFEST_DIR = DATASETS_DIR / "manifests"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_checksum(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    if not path.exists():
        return {"path": relative, "exists": False}
    return {
        "path": relative,
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _load(name: str) -> dict[str, Any]:
    return json.loads((PROCESSED / name).read_text())


def build_entries() -> list[dict[str, Any]]:
    ml = _load("movielens32m_meta.json")
    lfm = _load("lastfm2k_meta.json")
    kr = _load("kuairec_meta.json")
    obd = _load("open_bandit_meta.json")
    amazon = {cat: _load(f"amazon-{cat}-2023_meta.json") for cat in (
        "digital-music", "gift-cards", "magazine-subscriptions", "subscription-boxes"
    )}

    entries: list[dict[str, Any]] = []

    entries.append(
        {
            "dataset_id": "movielens-32m",
            "name": "MovieLens 32M",
            "publisher": "GroupLens Research, University of Minnesota",
            "paper": "Harper, F. M. and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4). DOI 10.1145/2827872 (dataset release ml-32m, 2023)",
            "official_page": "https://grouplens.org/datasets/movielens/32m/",
            "repository": "https://files.grouplens.org/datasets/movielens/ml-32m.zip",
            "release_version": "ml-32m (README dated 2023-10-13 bundle)",
            "collection_period": "Ratings timestamped (seconds since 1970 UTC in the original ratings.csv; processed file stores offset from 1995-01-01 = 788,918,400). See README for collection notes.",
            "domain": "movies / general recommendation",
            "task_families": ["general_recommendation", "sequential_ranking", "content_cold_start"],
            "scale": {
                "users": ml["n_users"],
                "items": ml["n_items"],
                "interactions": ml["n_interactions"],
                "extra": "2,000,072 tag applications and 585,384 tag genome values exist in the archive but were not used.",
            },
            "fields": "ratings.csv: userId, movieId, rating (0.5-5.0), timestamp; movies.csv: movieId, title, genres; tags.csv, tag-genome scores available in raw archive.",
            "event_types": "explicit 0.5-5.0 star ratings (binary implicit positive used for ranking in this program).",
            "timestamp_quality": "Per-rating Unix timestamps (second resolution); processed as int32 offset from 788,918,400; no missing timestamps observed in the prepared file.",
            "exposure_and_propensity": "No exposure log, no propensities, no randomized recommendations. Logged ratings are self-selected; not valid for OPE without additional assumptions.",
            "missing_data": "Item metadata available for all 87,585 items in the prepared content file; rating values complete; no missing timestamps.",
            "known_biases": "Self-selection and popularity bias; demographic skew; ratings are influenced by interface and community effects; non-random missingness.",
            "official_splits": "ml-32m ships ratings.csv only with no official train/test split; our protocol uses per-user chronological three-band split with strict timestamp bands and a 600-user cohort (seed 7).",
            "license": "GroupLens MovieLens usage license (research only)",
            "commercial_restrictions": "Forbids commercial or revenue-bearing use without prior permission from GroupLens; acknowledgment of GroupLens required.",
            "redistribution_restrictions": "Do not redistribute raw ratings; keep raw archive out of the repository; cite the dataset and README terms.",
            "citation": "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4 (2015). DOI: 10.1145/2827872",
            "checksums": {
                "raw": [_file_checksum("research/cache/raw/ml-32m.zip")],
                "processed": [
                    _file_checksum("research/cache/processed/movielens32m.npz"),
                    _file_checksum("research/cache/processed/movielens32m_content.npz"),
                ],
                "source_validation": {
                    "ratings_csv_md5_from_readme": ml.get("ratings_md5"),
                    "ratings_csv_md5_verified": "cf12b74f9ad4b94a011f079e26d4270a (verified against README during preparation)",
                },
            },
            "acquisition_status": "acquired_processed",
            "local_paths": {
                "raw": ["research/cache/raw/ml-32m.zip"],
                "processed": [
                    "research/cache/processed/movielens32m.npz",
                    "research/cache/processed/movielens32m_content.npz",
                    "research/cache/processed/movielens32m_meta.json",
                ],
            },
            "acquisition_commands": [
                "curl -L -o research/cache/raw/ml-32m.zip https://files.grouplens.org/datasets/movielens/ml-32m.zip",
                ".venv/bin/python research/datasets/scripts/prepare_datasets.py --only movielens",
            ],
            "license_flag": "Research only; no commercial/revenue-bearing use without GroupLens permission; acknowledge GroupLens.",
            "commercial_claim_allowed": False,
        }
    )

    entries.append(
        {
            "dataset_id": "hetrec2011-lastfm-2k",
            "name": "HetRec 2011 Last.fm 2K",
            "publisher": "GroupLens / HetRec 2011 workshop organizers (Cantador, Brusilovsky, Kuflik)",
            "paper": "Cantador, I., Brusilovsky, P., Kuflik, T. (2011). 2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011). RecSys 2011.",
            "official_page": "https://grouplens.org/datasets/hetrec-2011/",
            "repository": "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
            "release_version": "HetRec 2011 release (lastfm-2k)",
            "collection_period": "Not stated in files; no timestamps present.",
            "domain": "music / social tagging",
            "task_families": ["general_recommendation", "cold_start_content"],
            "scale": {
                "users": lfm["n_users"],
                "items": lfm["n_items"],
                "interactions": lfm["n_interactions"],
                "extra": "Original file lists 17,634 artists including artists without user_artists rows; 17,632 artists were kept after joining user_artists. Artist tags and friend relations exist in the archive but were not used by the validated protocol.",
            },
            "fields": "user_artists.dat: userID, artistID, weight (listening count); artists.dat: id, name, url, pictureURL; tags.dat / user_taggedartists.dat / user_friends.dat available in raw archive.",
            "event_types": "Implicit listening counts (weight) aggregated per user-artist pair; no per-event timestamps.",
            "timestamp_quality": "No timestamps for listening events; grouped non-temporal per-user 80/10/10 split is used (documented limitation).",
            "exposure_and_propensity": "No exposure log or propensities; listening counts are observational and self-selected.",
            "missing_data": "No missing weights in user_artists.dat; artist tag coverage is partial in the archive and unused.",
            "known_biases": "Popularity bias; social-network and tagging population skew; no negative feedback; static snapshot.",
            "official_splits": "No official split; our protocol uses grouped non-temporal per-user 80/10/10 splits over 3 seeds with a fixed 1,200-user cohort.",
            "license": "HetRec 2011 dataset terms (research use; cite the workshop paper and follow the bundled README)",
            "commercial_restrictions": "Research-only terms as stated by the dataset README; no commercial claims without separate permission.",
            "redistribution_restrictions": "Do not redistribute raw files; cite the workshop paper.",
            "citation": "I. Cantador, P. Brusilovsky, and T. Kuflik. 2011. Second Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec2011). In RecSys '11, pp. 387-388.",
            "checksums": {
                "raw": [_file_checksum("research/cache/raw/hetrec2011-lastfm-2k.zip")],
                "processed": [_file_checksum("research/cache/processed/lastfm2k.npz")],
            },
            "acquisition_status": "acquired_processed",
            "local_paths": {
                "raw": ["research/cache/raw/hetrec2011-lastfm-2k.zip"],
                "processed": ["research/cache/processed/lastfm2k.npz", "research/cache/processed/lastfm2k_meta.json"],
            },
            "acquisition_commands": [
                "curl -L -o research/cache/raw/hetrec2011-lastfm-2k.zip https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
                ".venv/bin/python research/datasets/scripts/prepare_datasets.py --only lastfm",
            ],
            "license_flag": "Research terms only; cite HetRec 2011; no commercial claims.",
            "commercial_claim_allowed": False,
        }
    )

    entries.append(
        {
            "dataset_id": "kuairec-v2",
            "name": "KuaiRec v2.0",
            "publisher": "Kuaishou Technology / Tsinghua University (KuaiRec authors)",
            "paper": "Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems. CIKM 2022. arXiv:2202.10842",
            "official_page": "https://kuairec.com/",
            "repository": "https://github.com/kuairec/KuaiRec (code and caption/category CSV); https://zenodo.org/records/18164998 (data archive)",
            "release_version": "KuaiRec v2.0 (Zenodo record 18164998; archive named KuaiRec.zip)",
            "collection_period": "Big matrix timestamps span 2020-06-23 to 2020-09-10 UTC (derived from the prepared timestamp column).",
            "domain": "short video / micro-video recommendation",
            "task_families": ["short_video_ranking", "exposure_shift_dense_evaluation", "watch_ratio_graded_ranking"],
            "scale": {
                "users": kr["n_users_union"],
                "items": kr["n_items_union"],
                "interactions": kr["big_rows"],
                "extra": f"big_matrix: {kr['big_rows']:,} rows, 7,176 users, 10,728 videos (16.3% dense; natural exposure); small_matrix: {kr['small_rows']:,} rows, 1,411 users, 3,327 videos (99.6% dense; near-complete exposure).",
            },
            "fields": "user_id, item_id, timestamp, watch_ratio (play_duration/video_duration, clipped at 5 in processed file), play_duration, video_duration (small matrix); video categories and caption-derived category embeddings from kuairec_caption_category.csv (31 anonymous categories).",
            "event_types": "Video impressions with watch_ratio; binary relevance label watch_ratio >= 2 (common KuaiRec convention) and graded gain min(watch_ratio, 5)/5.",
            "timestamp_quality": "Big matrix has complete numeric timestamps (no NaN). Small matrix has 181,992 NaN timestamps out of 4,676,570 rows (3.9%); small matrix is used only for the exposure-shift diagnostic, not timestamp-based splitting.",
            "exposure_and_propensity": "Big matrix records natural logged exposure without propensities. Small matrix is near-complete (99.6% dense) exposure for its user-item grid, making it suitable for exposure-shift diagnostics; it is not randomized.",
            "missing_data": "Big matrix: no missing timestamps or watch_ratio. Small matrix: 181,992 missing timestamps; watch_ratio complete. Content categories cover 10,728 items with 1-4 categories per item.",
            "known_biases": "Natural exposure bias in the big matrix; dense small matrix is a subset of users/items with near-complete exposure and may reflect collection-window artifacts; short-video popularity skew.",
            "official_splits": "No official single split; KuaiRec papers use random-exposure and temporal protocols. This program uses global 80/90-percentile timestamp cutoffs with a 600-user cohort (seed 7) and a small-matrix dense diagnostic (seed 7).",
            "license": "Repository LICENSE is CC BY-SA 4.0; Zenodo API metadata lists CC BY 4.0 (discrepancy noted; treated conservatively as CC BY-SA 4.0)",
            "commercial_restrictions": "CC BY-SA 4.0 permits commercial use with attribution and share-alike; the research program makes no commercial claims and treats the stricter repository license as controlling.",
            "redistribution_restrictions": "Attribution required; derivative data distributed under the same CC BY-SA 4.0 terms; raw archive is not committed.",
            "citation": "Chongming Gao, Shijun Li, Yuan Zhang, Jiawei Chen, Biao Li, Wenqiang Lei, Peng Jiang, Xiangnan He. 2022. KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems. CIKM 2022.",
            "checksums": {
                "raw": [
                    _file_checksum("research/cache/raw/KuaiRec.zip"),
                    _file_checksum("research/cache/raw/kuairec_caption_category.csv"),
                ],
                "processed": [
                    _file_checksum("research/cache/processed/kuairec_big.npz"),
                    _file_checksum("research/cache/processed/kuairec_small.npz"),
                    _file_checksum("research/cache/processed/kuairec_content.npz"),
                ],
            },
            "acquisition_status": "acquired_processed",
            "local_paths": {
                "raw": ["research/cache/raw/KuaiRec.zip", "research/cache/raw/kuairec_caption_category.csv"],
                "processed": [
                    "research/cache/processed/kuairec_big.npz",
                    "research/cache/processed/kuairec_small.npz",
                    "research/cache/processed/kuairec_content.npz",
                    "research/cache/processed/kuairec_meta.json",
                ],
            },
            "acquisition_commands": [
                "# KuaiRec.zip obtained from Zenodo record 18164998; caption/category CSV from the KuaiRec GitHub repository",
                ".venv/bin/python research/datasets/scripts/prepare_datasets.py --only kuairec",
            ],
            "license_flag": "CC BY-SA 4.0 (repository) vs CC BY 4.0 (Zenodo metadata): treated as CC BY-SA 4.0.",
            "commercial_claim_allowed": True,
        }
    )

    entries.append(
        {
            "dataset_id": "open-bandit-dataset-men-v1",
            "name": "Open Bandit Dataset (ZOZOTOWN, men campaign)",
            "publisher": "ZOZO Research / Saito et al.",
            "paper": "Saito, Y., Aihara, S., Matsutani, M., Narita, Y. (2020). Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. arXiv:2008.07146 (NeurIPS 2021 Datasets and Benchmarks Track).",
            "official_page": "https://research.zozo.com/data.html",
            "repository": "https://github.com/st-tech/zr-obp",
            "release_version": "Open Bandit Dataset v1 (7-day logs, 2019-11)",
            "collection_period": "7 consecutive days; processed timestamps span 2019-11-23 to 2019-11-30 UTC.",
            "domain": "fashion e-commerce / off-policy evaluation",
            "task_families": ["off_policy_evaluation", "counterfactual_policy_value"],
            "scale": {
                "users": "not exposed (anonymized session logs)",
                "items": 34,
                "interactions": 4077727,
                "extra": "Campaign men only: random/men 452,949 rows with 2,321 clicks (uniform behavior propensity 1/34 per position); bts/men 4,077,727 rows with 27,495 clicks. 3 positions, 34 actions per position, 129,920 unique random-policy impressions.",
            },
            "fields": "timestamp (impression id in seconds), position (1-3), item_id (0-33 action index), click (0/1), propensity_score (behavior policy probability). Raw logs also contain user/item context features not extracted by the prepared files.",
            "event_types": "Impression-level binary clicks logged under a known stochastic behavior policy.",
            "timestamp_quality": "Complete; random/men spans 2019-11-23 to 2019-11-30; impression id = timestamp; 7 daily blocks.",
            "exposure_and_propensity": "Known logged propensities: random/men = 1/34 for every action/position; bts/men has small variable propensities (down to 1e-6). Random policy log is used for OPE; BTS log is used only for a descriptive on-policy CTR reference.",
            "missing_data": "No missing fields in the extracted columns. Context features exist in the raw archive but were not used (reward model is context-free position-action).",
            "known_biases": "Single campaign (men) and limited 7-day window; small click counts; synthetic-style target policies are not production policies; overlap depends on the target policy (empirical greedy policy has low ESS).",
            "official_splits": "No official split; our protocol fits reward model and target policy on days 0-2 and evaluates OPE on days 3-6 of random/men, with impression-cluster bootstrap and day-block sensitivity.",
            "license": "Open Bandit Dataset: CC BY 4.0 per the paper (ZOZO Research); code in zr-obp is Apache-2.0",
            "commercial_restrictions": "None stated under CC BY 4.0; attribution required; no production ZOZOTOWN claims.",
            "redistribution_restrictions": "Attribution required under CC BY 4.0; raw archive not committed.",
            "citation": "Yuta Saito, Shunsuke Aihara, Megumi Matsutani, Yusuke Narita. 2020. Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. arXiv:2008.07146.",
            "checksums": {
                "raw": [_file_checksum("research/cache/raw/open_bandit_dataset.zip")],
                "processed": [
                    _file_checksum("research/cache/processed/obd_random_men.npz"),
                    _file_checksum("research/cache/processed/obd_bts_men.npz"),
                    _file_checksum("research/cache/processed/obd_item_context.npz"),
                ],
            },
            "acquisition_status": "acquired_processed",
            "local_paths": {
                "raw": ["research/cache/raw/open_bandit_dataset.zip"],
                "processed": [
                    "research/cache/processed/obd_random_men.npz",
                    "research/cache/processed/obd_bts_men.npz",
                    "research/cache/processed/obd_item_context.npz",
                    "research/cache/processed/open_bandit_meta.json",
                ],
            },
            "acquisition_commands": [
                "# Archive obtained from the official ZOZO Research data page (research.zozo.com/data.html)",
                ".venv/bin/python research/datasets/scripts/prepare_datasets.py --only open_bandit",
            ],
            "license_flag": "CC BY 4.0 per paper; cite Saito et al. 2020; only the men campaign was used; bts/all avoided (6.3 GB uncompressed).",
            "commercial_claim_allowed": True,
        }
    )

    amazon_specs = [
        (
            "digital-music",
            "Amazon Reviews 2023 - Digital_Music",
            "Digital_Music",
            "Electronic games/software? No: Digital Music (digital music purchases); see raw metadata category.",
            True,
        ),
        ("gift-cards", "Amazon Reviews 2023 - Gift_Cards", "Gift_Cards", "Gift cards e-commerce reviews.", True),
        (
            "magazine-subscriptions",
            "Amazon Reviews 2023 - Magazine_Subscriptions",
            "Magazine_Subscriptions",
            "Magazine subscriptions e-commerce reviews.",
            True,
        ),
        (
            "subscription-boxes",
            "Amazon Reviews 2023 - Subscription_Boxes",
            "Subscription_Boxes",
            "Subscription box e-commerce reviews.",
            False,
        ),
    ]
    for slug, name, label, domain_note, transfer_source in amazon_specs:
        meta = amazon[slug]
        raw_jsonl = f"research/cache/raw/Amazon_{label}.jsonl"
        raw_meta = f"research/cache/raw/Amazon_meta_{label}.jsonl"
        entries.append(
            {
                "dataset_id": f"amazon-{slug}-2023",
                "name": name,
                "publisher": "McAuley Lab, University of California San Diego (Amazon Reviews 2023)",
                "paper": "Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. (2024). Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952 (Amazon Reviews 2023).",
                "official_page": "https://amazon-reviews-2023.github.io/",
                "repository": "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023",
                "release_version": "Amazon Reviews 2023 release (Hugging Face dataset McAuley-Lab/Amazon-Reviews-2023)",
                "collection_period": "Review timestamps present per interaction (Unix seconds in processed file); see dataset card for collection details.",
                "domain": f"e-commerce reviews: {label}",
                "task_families": ["ecommerce_sessions", "cross_domain_transfer", "content_cold_start"],
                "scale": {
                    "users": meta["n_users"],
                    "items": meta["n_items"],
                    "interactions": meta["n_interactions"],
                    "extra": f"items_with_metadata={meta.get('items_with_metadata', 'n/a')}; duplicate (user,item) rows exist in raw reviews and are collapsed to the latest review in the leave-one-out protocol.",
                },
                "fields": "Reviews JSONL: rating, title, text, images, asin (parent_asin), user_id, timestamp, verified_purchase, helpful_vote (raw archive); metadata JSONL: main_category, title, average_rating, rating_number, features, description, price, images, etc. Prepared arrays keep user_idx, item_idx, timestamp, rating, verified; content file keeps has_meta, avg_rating, rating_number, price, main_category, title_len.",
                "event_types": "Product reviews with 1-5 star ratings and verified-purchase flags; implicit positives = any review.",
                "timestamp_quality": "Per-review Unix timestamps, complete in prepared files; exact timestamp ties exist for a few users (reported in validation artifacts: tie users counted, zero temporal violations).",
                "exposure_and_propensity": "No exposure log or propensities; reviews are self-selected after purchase/use. Not valid for OPE.",
                "missing_data": "Metadata fields (price, avg_rating, rating_number, title_len) are partially missing for some items; prepared content uses median imputation (single-category protocol) or source-category imputation (cross-category protocol) with a has_meta indicator.",
                "known_biases": "Review selection and purchase bias; verified-purchase mix; category-specific popularity concentration; metadata snapshot includes post-split information (avg_rating/rating_number are full-snapshot aggregates).",
                "official_splits": "No official split; our leave-one-out protocol deduplicates (user,item) keeping the latest review, keeps items with train support >= 5 (single-category protocol), and holds out each user's last two interactions (validation, test). Evaluation cohort up to 400 users (seed 7).",
                "license": "No explicit license field in the Amazon Reviews 2023 README/dataset card at acquisition time",
                "commercial_restrictions": "Unclear license; treat as research/evaluation terms only; no commercial or revenue-bearing claims; do not redistribute raw review text.",
                "redistribution_restrictions": "Do not redistribute raw review text or metadata; only derived aggregates and checksums are committed.",
                "citation": "Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiaming Chen, Julian McAuley. 2024. Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952.",
                "checksums": {
                    "raw": [_file_checksum(raw_jsonl), _file_checksum(raw_meta)],
                    "processed": [
                        _file_checksum(f"research/cache/processed/amazon-{slug}-2023.npz"),
                        _file_checksum(f"research/cache/processed/amazon-{slug}-2023_content.npz"),
                    ],
                },
                "acquisition_status": "acquired_processed",
                "local_paths": {
                    "raw": [raw_jsonl, raw_meta],
                    "processed": [
                        f"research/cache/processed/amazon-{slug}-2023.npz",
                        f"research/cache/processed/amazon-{slug}-2023_content.npz",
                        f"research/cache/processed/amazon-{slug}-2023_meta.json",
                    ],
                },
                "acquisition_commands": [
                    f"# Files Amazon_{label}.jsonl and Amazon_meta_{label}.jsonl downloaded from Hugging Face McAuley-Lab/Amazon-Reviews-2023",
                    ".venv/bin/python research/datasets/scripts/prepare_datasets.py --only amazon",
                ],
                "license_flag": "No explicit license in README/dataset card; research terms only; no commercial claims.",
                "commercial_claim_allowed": False,
                "role_in_program": "cross-category transfer source" if transfer_source else "within-category evaluation and cross-category overlap check (insufficient overlap for user-level transfer)",
            }
        )

    entries.append(
        {
            "dataset_id": "criteo-1tb-shard-day2015-02-15",
            "name": "Criteo 1TB Click Logs - one shard (day 2015-02-15, part-00015)",
            "publisher": "Criteo AI Lab",
            "paper": "Criteo AI Lab (2014). Display Advertising Challenge / Criteo 1TB Click Logs dataset description.",
            "official_page": "https://ailab.criteo.com/download-criteo-1tb-click-logs/",
            "repository": "https://huggingface.co/datasets/criteo/CriteoClickLogs",
            "release_version": "Criteo 1TB (24 daily files, 2015-02-15 is the sample day); one parquet shard day2015-02-15_shard000.parquet",
            "collection_period": "Day 2015-02-15 only (one day of 24 in the full release).",
            "domain": "display advertising / CTR prediction and calibration",
            "task_families": ["ctr_calibration", "probability_calibration", "tabular_click_prediction"],
            "scale": {
                "users": "not identified (anonymized impressions)",
                "items": "not applicable (ad impressions)",
                "interactions": 1529035,
                "extra": "PARTIAL SCOPE: 1,529,035 rows of one 93 MB shard; the full dataset is ~1 TB and was not acquired (local disk constraint).",
            },
            "fields": "label (click 0/1), 13 integer count features (integer_feature_1..13, missing values present), 26 categorical string features (categorical_feature_1..26, hashed with FNV-1a into 262,144 buckets in our runner). No timestamp column and no feature semantics are disclosed.",
            "event_types": "Ad impression with binary click label.",
            "timestamp_quality": "No timestamp column. Row order is assumed to preserve chronological ordering as a proxy; this is not verifiable from the shard.",
            "exposure_and_propensity": "No propensities or exposure metadata; CTR prediction only, no policy-value claims.",
            "missing_data": "Missing values occur in integer and categorical features; prepared numeric features add missing indicators and a categorical missing-count feature.",
            "known_biases": "Single day, single shard, anonymized features, positive/negative subsampling documented by Criteo, possible unverified row ordering; not representative of full 1 TB results.",
            "official_splits": "No official split for the 1 TB release; our protocol uses row-index 70/15/15 train/validation/test with fixed 2-3 epoch small models and validation-fit temperature scaling.",
            "license": "cc-by-nc-sa-4.0 (per Hugging Face criteo/CriteoClickLogs dataset card)",
            "commercial_restrictions": "Non-commercial use only; share-alike; no commercial claims may be derived.",
            "redistribution_restrictions": "Share-alike applies to derivatives; raw parquet not committed.",
            "citation": "Criteo 1TB Click Logs dataset, Criteo AI Lab. https://ailab.criteo.com/download-criteo-1tb-click-logs/",
            "checksums": {
                "raw": [_file_checksum("research/cache/raw/criteo/day2015-02-15_shard000.parquet")],
                "processed": [],
            },
            "acquisition_status": "acquired_partial_one_shard",
            "local_paths": {
                "raw": ["research/cache/raw/criteo/day2015-02-15_shard000.parquet"],
                "processed": [],
            },
            "acquisition_commands": [
                "# One parquet shard obtained from Hugging Face criteo/CriteoClickLogs (day 2015-02-15 shard 000); full 1 TB not downloaded",
            ],
            "license_flag": "CC BY-NC-SA 4.0; partial scope (one shard of one day); no full-dataset claims.",
            "commercial_claim_allowed": False,
        }
    )

    # Not acquired / blocked datasets keep explicit records so coverage gaps are auditable.
    entries.extend(
        [
            {
                "dataset_id": "mind-news-recommendation",
                "name": "MIND (Microsoft News Dataset)",
                "publisher": "Microsoft Research",
                "paper": "Wu, F. et al. (2020). MIND: A Large-scale Dataset for News Recommendation. ACL 2020. arXiv:2006.06599",
                "official_page": "https://msnews.github.io/",
                "repository": "https://github.com/msnews/msnews.github.io",
                "release_version": "MIND large / small (not downloaded)",
                "collection_period": "Not acquired",
                "domain": "news recommendation",
                "task_families": ["news_recommendation", "cold_start"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "News metadata, impression logs, click labels (per paper).",
                "event_types": "Impression and click logs.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "Logged impressions; propensities not provided.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown (not acquired).",
                "official_splits": "Official train/dev/test splits exist in the release (not used).",
                "license": "Microsoft Research License Terms (requires explicit acceptance)",
                "commercial_restrictions": "Requires accepting Microsoft Research License; non-commercial/research restrictions.",
                "redistribution_restrictions": "Do not redistribute; requires license acceptance.",
                "citation": "Fangzhao Wu et al. 2020. MIND: A Large-scale Dataset for News Recommendation. ACL 2020.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "blocked_license_acceptance_required",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "MSR license requires acceptance by the user; not bypassed. The GitHub page links an unofficial Hugging Face mirror which was not used.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Requires accepting the Microsoft Research License; accounts/agreements cannot be accepted on the user's behalf.",
            },
            {
                "dataset_id": "yelp-open-dataset",
                "name": "Yelp Open Dataset / Yelp Dataset Challenge",
                "publisher": "Yelp Inc.",
                "paper": "Yelp Dataset Challenge (company dataset; no peer-reviewed dataset paper)",
                "official_page": "https://www.yelp.com/dataset",
                "repository": "https://www.yelp.com/dataset/download",
                "release_version": "Current release (not downloaded)",
                "collection_period": "Not acquired",
                "domain": "local business reviews / recommendation",
                "task_families": ["recommendation", "review_ranking"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "Reviews, users, businesses, check-ins, tips (per dataset page).",
                "event_types": "Reviews with star ratings, tips and check-ins.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "No exposure log or propensities.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown (not acquired).",
                "official_splits": "None used.",
                "license": "Yelp Dataset License Agreement / academic and research terms",
                "commercial_restrictions": "Restricted academic/research use.",
                "redistribution_restrictions": "Do not redistribute without agreement.",
                "citation": "Yelp Open Dataset, https://www.yelp.com/dataset",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "blocked_http_403_and_terms",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Yelp academic/usage terms and automated download returned HTTP 403; not pursued.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Download returned HTTP 403 and the dataset requires accepting Yelp's license/usage terms.",
            },
            {
                "dataset_id": "criteo-1tb-full",
                "name": "Criteo 1TB Click Logs (full 24-day dataset)",
                "publisher": "Criteo AI Lab",
                "paper": "Criteo AI Lab (2014). Criteo 1TB Click Logs dataset description.",
                "official_page": "https://ailab.criteo.com/download-criteo-1tb-click-logs/",
                "repository": "https://huggingface.co/datasets/criteo/CriteoClickLogs",
                "release_version": "Full 1 TB, 24 daily files",
                "collection_period": "24 days (full release)",
                "domain": "display advertising / CTR",
                "task_families": ["ctr_calibration"],
                "scale": {"users": "not identified", "items": "not applicable", "interactions": "~4.4 billion rows (full 1 TB)"},
                "fields": "Same 40 columns as the acquired shard.",
                "event_types": "Ad impressions with clicks.",
                "timestamp_quality": "No timestamp column.",
                "exposure_and_propensity": "No propensities.",
                "missing_data": "Missing values in features.",
                "known_biases": "Anonymized features; subsampling documented by Criteo.",
                "official_splits": "No official split; full release not used.",
                "license": "cc-by-nc-sa-4.0",
                "commercial_restrictions": "Non-commercial only; share-alike.",
                "redistribution_restrictions": "Share-alike; do not commit raw data.",
                "citation": "Criteo 1TB Click Logs dataset, Criteo AI Lab.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "blocked_size_only_one_shard_acquired",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Full 1 TB exceeds local disk (~5 GB free at acquisition start); only one 93 MB shard was acquired and every Criteo result is labeled partial.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Full dataset is ~1 TB; local disk could not hold it. One shard is acquired and reported separately.",
            },
            {
                "dataset_id": "kuairand",
                "name": "KuaiRand (short video, randomized exposure)",
                "publisher": "Kuaishou Technology / KuaiRand authors",
                "paper": "Gao, C. et al. (2022). KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. CIKM 2022. arXiv:2206.08753",
                "official_page": "https://kuairand.com/",
                "repository": "https://github.com/KuaiRand/KuaiRand",
                "release_version": "Not downloaded",
                "collection_period": "Not acquired",
                "domain": "short video",
                "task_families": ["short_video_ranking", "randomized_exposure"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "Video logs with randomized exposure flags (per paper).",
                "event_types": "Video impressions and interactions.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "Randomized exposure subset exists in the release; not used here.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown.",
                "official_splits": "Unknown.",
                "license": "KuaiRand dataset terms (see official page; registration/agreement)",
                "commercial_restrictions": "Unknown; registration/terms.",
                "redistribution_restrictions": "Do not redistribute.",
                "citation": "Chongming Gao et al. 2022. KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. CIKM 2022.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "not_acquired_terms_and_size_not_pursued",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Download requires registration/terms acceptance; not pursued.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Registration/terms and size were not pursued within the local budget.",
            },
            {
                "dataset_id": "kuaisar",
                "name": "KuaiSAR (search and recommendation unified)",
                "publisher": "Kuaishou Technology / KuaiSAR authors",
                "paper": "Sun, Z. et al. (2023). KuaiSAR: A Unified Search And Recommendation Dataset. CIKM 2023.",
                "official_page": "https://github.com/xiangyu-mm/KuaiSAR",
                "repository": "https://github.com/xiangyu-mm/KuaiSAR",
                "release_version": "Not downloaded",
                "collection_period": "Not acquired",
                "domain": "short video / search+recommendation",
                "task_families": ["search_recommendation_joint"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "Search and recommendation logs (per paper).",
                "event_types": "Search queries, impressions, clicks.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "Unknown.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown.",
                "official_splits": "Unknown.",
                "license": "KuaiSAR terms (see repository)",
                "commercial_restrictions": "Unknown; terms required.",
                "redistribution_restrictions": "Do not redistribute.",
                "citation": "Zhongxiang Sun et al. 2023. KuaiSAR: A Unified Search And Recommendation Dataset. CIKM 2023.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "not_acquired_terms_and_size_not_pursued",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Terms/size not pursued within the local budget.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Not pursued within the local budget (terms/size).",
            },
            {
                "dataset_id": "yoochoose-recsys2015",
                "name": "YOOCHOOSE RecSys 2015 Challenge",
                "publisher": "YOOCHOOSE GmbH / ACM RecSys 2015",
                "paper": "RecSys 2015 Challenge dataset (Brodnicki et al.); see challenge page",
                "official_page": "https://recsys.acm.org/recsys15/challenge/",
                "repository": "https://recsys.acm.org/recsys15/challenge/",
                "release_version": "Not downloaded",
                "collection_period": "Not acquired",
                "domain": "e-commerce sessions / session-based recommendation",
                "task_families": ["session_based_recommendation"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "Session clicks (per challenge page).",
                "event_types": "Clicks in sessions.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "None.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown.",
                "official_splits": "Unknown.",
                "license": "Challenge terms / registration",
                "commercial_restrictions": "Unknown.",
                "redistribution_restrictions": "Do not redistribute.",
                "citation": "YOOCHOOSE RecSys 2015 Challenge dataset.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "not_acquired_terms_not_pursued",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Challenge terms/registration; not pursued.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Terms/registration and size not pursued within the local budget.",
            },
            {
                "dataset_id": "retailrocket-ecommerce",
                "name": "RetailRocket E-commerce Dataset",
                "publisher": "RetailRocket (Kaggle)",
                "paper": "No peer-reviewed dataset paper; Kaggle dataset description",
                "official_page": "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset",
                "repository": "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset",
                "release_version": "Not downloaded",
                "collection_period": "Not acquired",
                "domain": "e-commerce events",
                "task_families": ["ecommerce_sessions"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "Events (view, addtocart, transaction), item properties (per Kaggle description).",
                "event_types": "View / add-to-cart / transaction.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "None.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown.",
                "official_splits": "Unknown.",
                "license": "Kaggle dataset terms (requires Kaggle account)",
                "commercial_restrictions": "Unknown; Kaggle terms.",
                "redistribution_restrictions": "Do not redistribute.",
                "citation": "RetailRocket E-commerce Dataset, Kaggle.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "not_acquired_account_required",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Requires Kaggle account/login; not pursued.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Kaggle account/login required; not pursued.",
            },
            {
                "dataset_id": "netflix-prize",
                "name": "Netflix Prize Dataset",
                "publisher": "Netflix",
                "paper": "Bennett, J., Lanning, S. (2007). The Netflix Prize. KDD Cup and Workshop 2007.",
                "official_page": "https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data",
                "repository": "https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data",
                "release_version": "Not downloaded",
                "collection_period": "Not acquired",
                "domain": "movies / explicit ratings",
                "task_families": ["general_recommendation"],
                "scale": {"users": "unknown", "items": "unknown", "interactions": "unknown"},
                "fields": "User-movie ratings with dates (per dataset card).",
                "event_types": "Explicit 1-5 star ratings.",
                "timestamp_quality": "Unknown (not acquired).",
                "exposure_and_propensity": "None.",
                "missing_data": "Unknown.",
                "known_biases": "Unknown.",
                "official_splits": "Unknown.",
                "license": "Netflix Prize data terms (Kaggle distribution)",
                "commercial_restrictions": "Research/competition terms; no commercial claims.",
                "redistribution_restrictions": "Do not redistribute.",
                "citation": "J. Bennett and S. Lanning. 2007. The Netflix Prize. KDD Cup and Workshop 2007.",
                "checksums": {"raw": [], "processed": []},
                "acquisition_status": "not_acquired_account_and_terms_not_pursued",
                "local_paths": {"raw": [], "processed": []},
                "acquisition_commands": [],
                "license_flag": "Account/terms and size not pursued; MovieLens-32M already covers movie ratings.",
                "commercial_claim_allowed": False,
                "blocked_reason": "Account/terms not pursued; overlapping domain already covered.",
            },
        ]
    )
    return entries


def write_outputs(entries: list[dict[str, Any]]) -> dict[str, Any]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    acquired = [entry for entry in entries if entry["acquisition_status"].startswith("acquired")]
    blocked = [entry for entry in entries if not entry["acquisition_status"].startswith("acquired")]

    registry = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "generator": "research/datasets/scripts/build_registry.py",
        "policy": {
            "performance_claims": "Only real published/lawfully obtained datasets may support performance claims; synthetic data is limited to tests, failure injection, debugging, stress and explicit simulations and is kept separate.",
            "verification": "Each acquired dataset was checksummed locally; official READMEs/pages were checked for license and known restrictions before use.",
            "license_acceptance": "No license agreement was accepted, no account was registered, and no restricted dataset was accessed on the user's behalf.",
            "raw_data": "Raw archives and processed arrays remain in gitignored research/cache/ and are not committed.",
            "commercial_claims": "Datasets flagged commercial_claim_allowed=false must not be used in commercial or revenue-bearing marketing claims.",
            "partial_scopes": "Partial scopes (e.g., one Criteo shard, one Open Bandit campaign, four Amazon categories) are labeled explicitly and never presented as full-dataset results.",
        },
        "required_fields": [
            "publisher",
            "paper",
            "official_page",
            "repository",
            "release_version",
            "collection_period",
            "domain",
            "task_families",
            "scale",
            "fields",
            "event_types",
            "timestamp_quality",
            "exposure_and_propensity",
            "missing_data",
            "known_biases",
            "official_splits",
            "license",
            "commercial_restrictions",
            "redistribution_restrictions",
            "citation",
            "checksums",
            "acquisition_status",
            "local_paths",
            "acquisition_commands",
            "license_flag",
            "commercial_claim_allowed",
        ],
        "datasets": entries,
        "summary": {
            "acquired": [entry["dataset_id"] for entry in acquired],
            "blocked_or_partial_not_acquired": [entry["dataset_id"] for entry in blocked],
            "counts": {"acquired": len(acquired), "blocked_or_not_acquired": len(blocked), "total": len(entries)},
        },
    }
    (DATASETS_DIR / "registry.yaml").write_text(
        yaml.safe_dump(registry, sort_keys=False, allow_unicode=True, width=110)
    )

    for entry in entries:
        manifest = {
            "dataset_id": entry["dataset_id"],
            "name": entry["name"],
            "generated_at_utc": generated_at,
            "acquisition_status": entry["acquisition_status"],
            "license": entry["license"],
            "license_flag": entry["license_flag"],
            "commercial_claim_allowed": entry["commercial_claim_allowed"],
            "publisher": entry["publisher"],
            "official_page": entry["official_page"],
            "citation": entry["citation"],
            "scale": entry["scale"],
            "checksums": entry["checksums"],
            "local_paths": entry["local_paths"],
            "acquisition_commands": entry["acquisition_commands"],
            "blocked_reason": entry.get("blocked_reason"),
            "raw_data_committed": False,
        }
        (MANIFEST_DIR / f"{entry['dataset_id']}.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )

    # DATASET_CATALOG.md
    catalog_lines = [
        "# Dataset Catalog",
        "",
        f"Generated by `research/datasets/scripts/build_registry.py` at {generated_at}.",
        "The machine-readable source is [`registry.yaml`](registry.yaml); per-dataset checksums are in [`manifests/`](manifests/).",
        "Raw archives and processed arrays live in gitignored `research/cache/` and are **not** committed.",
        "",
        "## Acquired datasets (real data)",
        "",
        "| Dataset ID | Domain | Scale | Timestamps | Exposure / propensity | License flag | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in acquired:
        scale = entry["scale"]
        scale_text = f"{scale.get('interactions', 'n/a')} interactions"
        if isinstance(scale.get("interactions"), int):
            scale_text = f"{scale['interactions']:,} interactions"
        ts = entry["timestamp_quality"].split(";")[0]
        expo = entry["exposure_and_propensity"].split(";")[0]
        catalog_lines.append(
            "| `{id}` | {domain} | {scale} | {ts} | {expo} | {lic} | {status} |".format(
                id=entry["dataset_id"],
                domain=entry["domain"],
                scale=scale_text,
                ts=ts[:90],
                expo=expo[:110],
                lic=entry["license_flag"][:90],
                status=entry["acquisition_status"],
            )
        )
    catalog_lines += [
        "",
        "## Dataset details",
        "",
    ]
    for entry in acquired:
        catalog_lines += [
            f"### `{entry['dataset_id']}` - {entry['name']}",
            "",
            f"- **Publisher:** {entry['publisher']}",
            f"- **Paper:** {entry['paper']}",
            f"- **Official page:** {entry['official_page']}",
            f"- **Repository / mirror:** {entry['repository']}",
            f"- **Release version:** {entry['release_version']}",
            f"- **Collection period:** {entry['collection_period']}",
            f"- **Domain:** {entry['domain']}",
            f"- **Task families:** {', '.join(entry['task_families'])}",
            f"- **Scale:** users={entry['scale']['users']}, items={entry['scale']['items']}, interactions={entry['scale']['interactions']}. {entry['scale'].get('extra', '')}",
            f"- **Fields:** {entry['fields']}",
            f"- **Event types:** {entry['event_types']}",
            f"- **Timestamp quality:** {entry['timestamp_quality']}",
            f"- **Exposure / propensity:** {entry['exposure_and_propensity']}",
            f"- **Missing data:** {entry['missing_data']}",
            f"- **Known biases:** {entry['known_biases']}",
            f"- **Official splits:** {entry['official_splits']}",
            f"- **License:** {entry['license']}",
            f"- **Commercial restrictions:** {entry['commercial_restrictions']}",
            f"- **Redistribution restrictions:** {entry['redistribution_restrictions']}",
            f"- **Citation:** {entry['citation']}",
            f"- **Acquisition status:** `{entry['acquisition_status']}`",
            "- **Checksums:**",
        ]
        for section in ("raw", "processed"):
            for item in entry["checksums"].get(section, []):
                if item.get("exists"):
                    catalog_lines.append(f"  - {section}: `{item['path']}` - {item['bytes']:,} bytes, SHA-256 `{item['sha256']}`")
                else:
                    catalog_lines.append(f"  - {section}: `{item['path']}` - missing")
        catalog_lines.append("- **Acquisition commands:**")
        for command in entry["acquisition_commands"]:
            catalog_lines.append(f"  - `{command}`")
        catalog_lines.append("")
    catalog_lines += [
        "## Blocked, partial or not-acquired datasets",
        "",
        "| Dataset ID | Domain | Status | License flag / blocker |",
        "|---|---|---|---|",
    ]
    for entry in blocked:
        catalog_lines.append(
            f"| `{entry['dataset_id']}` | {entry['domain']} | {entry['acquisition_status']} | {entry['license_flag']} {entry.get('blocked_reason') or ''} |"
        )
    catalog_lines += [
        "",
        "These datasets are listed so the coverage gap is explicit. No agreement was accepted and no restricted download was bypassed.",
        "",
    ]
    (DATASETS_DIR / "DATASET_CATALOG.md").write_text("\n".join(catalog_lines))

    # DATASET_LICENSES.md
    license_lines = [
        "# Dataset Licenses and Restrictions",
        "",
        f"Generated at {generated_at}. This is an engineering record, not legal advice. Verify terms with the publisher before any redistribution or commercial use.",
        "",
        "## Summary of flags",
        "",
        "| Dataset ID | License | Commercial / revenue-bearing use | Redistribution | Claim policy |",
        "|---|---|---|---|---|",
    ]
    for entry in entries:
        if not entry["acquisition_status"].startswith("acquired"):
            continue
        claim = "Commercial claims allowed with attribution" if entry["commercial_claim_allowed"] else "NO commercial/revenue-bearing claims"
        license_lines.append(
            f"| `{entry['dataset_id']}` | {entry['license']} | {entry['commercial_restrictions']} | {entry['redistribution_restrictions']} | {claim} |"
        )
    license_lines += [
        "",
        "## Flags that constrain this program",
        "",
        "- **MovieLens 32M (GroupLens):** usage terms forbid commercial or revenue-bearing use without prior permission from GroupLens, and require acknowledgment. Treated as research-only; no commercial claims.",
        "- **HetRec 2011 Last.fm 2K:** bundled README terms and workshop citation required; treated as research-only.",
        "- **KuaiRec v2.0:** the repository `LICENSE` is CC BY-SA 4.0 while the Zenodo API metadata lists CC BY 4.0. This program records the discrepancy and treats CC BY-SA 4.0 as controlling (attribution + share-alike).",
        "- **Amazon Reviews 2023:** no explicit license field was found in the README/dataset card at acquisition time. Treated as research/evaluation terms only, with no commercial claims and no raw-text redistribution.",
        "- **Open Bandit Dataset:** CC BY 4.0 per the paper (ZOZO Research); attribution required; only the men campaign was used; no claims about production ZOZOTOWN policies.",
        "- **Criteo 1TB (shard):** Hugging Face license `cc-by-nc-sa-4.0` (non-commercial, share-alike). Partial scope (one 93 MB shard of one day) and no commercial claims.",
        "- **MIND (not acquired):** Microsoft Research License requires explicit acceptance; not accepted on the user's behalf and not downloaded.",
        "- **Yelp (not acquired):** download returned HTTP 403; academic/usage terms; not pursued.",
        "- **KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket, Netflix Prize (not acquired):** terms/registration/size were not pursued; no alternative or mirror was used.",
        "",
        "## Rules applied",
        "",
        "1. Every acquired raw archive was checksummed; README/usage terms were checked before running experiments.",
        "2. No license agreement was accepted, no account was registered, and no restricted dataset was accessed on the user's behalf.",
        "3. Raw datasets and processed arrays are not committed; only checksums and derived aggregate metrics are committed.",
        "4. No dataset substitution was performed silently. Partial scopes (Criteo one shard, Open Bandit men campaign, four Amazon categories) are labeled in every artifact and report.",
        "5. A dataset flagged `commercial_claim_allowed=false` cannot be used for commercial or revenue-bearing marketing claims, regardless of metric values.",
        "",
    ]
    (DATASETS_DIR / "DATASET_LICENSES.md").write_text("\n".join(license_lines))

    # DATASET_ACQUISITION.md
    acquisition_lines = [
        "# Dataset Acquisition and Verification Log",
        "",
        f"Generated at {generated_at}.",
        "",
        "## Acquisition outcomes",
        "",
        "| Dataset ID | Status | Raw files verified (SHA-256) | Blocker / note |",
        "|---|---|---|---|",
    ]
    for entry in entries:
        verified = [item for item in entry["checksums"].get("raw", []) if item.get("exists")]
        verified_text = ", ".join(f"`{Path(item['path']).name}`" for item in verified) or "none"
        note = entry.get("blocked_reason") or "Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`."
        acquisition_lines.append(
            f"| `{entry['dataset_id']}` | {entry['acquisition_status']} | {verified_text} | {note} |"
        )
    acquisition_lines += [
        "",
        "## Commands and provenance",
        "",
    ]
    for entry in entries:
        acquisition_lines += [
            f"### `{entry['dataset_id']}`",
            "",
            f"- Official page: {entry['official_page']}",
            f"- Repository / mirror: {entry['repository']}",
            f"- Status: `{entry['acquisition_status']}`",
            f"- License flag: {entry['license_flag']}",
        ]
        if entry["acquisition_commands"]:
            acquisition_lines.append("- Fetch / prepare commands:")
            for command in entry["acquisition_commands"]:
                acquisition_lines.append(f"  - `{command}`")
        acquisition_lines.append("- Local paths (gitignored):")
        for path in entry["local_paths"].get("raw", []):
            acquisition_lines.append(f"  - raw: `{path}`")
        for path in entry["local_paths"].get("processed", []):
            acquisition_lines.append(f"  - processed: `{path}`")
        for section in ("raw", "processed"):
            for item in entry["checksums"].get(section, []):
                if item.get("exists"):
                    acquisition_lines.append(
                        f"  - {section} checksum: `{item['path']}` {item['bytes']:,} bytes SHA-256 `{item['sha256']}`"
                    )
        acquisition_lines.append("")
    acquisition_lines += [
        "## Environment limitations observed during acquisition",
        "",
        "- Local disk free space was about 5 GB at the start; the full Criteo 1 TB release could not fit, so one shard was acquired and labeled partial.",
        "- Open Bandit `bts/all` is about 6.3 GB uncompressed; the `men` campaign (`random/men` 452,949 rows, `bts/men` 4,077,727 rows) was used instead and labeled.",
        "- MIND requires accepting Microsoft Research License terms; the GitHub page links an unofficial Hugging Face mirror that was **not** used.",
        "- Yelp download returned HTTP 403 and requires accepting usage terms; not pursued.",
        "- The Criteo shard has one row group of 1,529,035 rows; reading it all at once exceeded memory once (exit 137), so the runner streams with `iter_batches(batch_size=50000)`.",
        "",
    ]
    (DATASETS_DIR / "DATASET_ACQUISITION.md").write_text("\n".join(acquisition_lines))

    return {
        "generated_at_utc": generated_at,
        "entries": len(entries),
        "acquired": len(acquired),
        "blocked": len(blocked),
    }


def main() -> int:
    entries = build_entries()
    summary = write_outputs(entries)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Dataset Acquisition and Verification Log

Generated at 2026-12-24T06:16:56Z.

## Acquisition outcomes

| Dataset ID | Status | Raw files verified (SHA-256) | Blocker / note |
|---|---|---|---|
| `movielens-32m` | acquired_processed | `ml-32m.zip` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `hetrec2011-lastfm-2k` | acquired_processed | `hetrec2011-lastfm-2k.zip` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `kuairec-v2` | acquired_processed | `KuaiRec.zip`, `kuairec_caption_category.csv` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `open-bandit-dataset-men-v1` | acquired_processed | `open_bandit_dataset.zip` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `amazon-digital-music-2023` | acquired_processed | `Amazon_Digital_Music.jsonl`, `Amazon_meta_Digital_Music.jsonl` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `amazon-gift-cards-2023` | acquired_processed | `Amazon_Gift_Cards.jsonl`, `Amazon_meta_Gift_Cards.jsonl` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `amazon-magazine-subscriptions-2023` | acquired_processed | `Amazon_Magazine_Subscriptions.jsonl`, `Amazon_meta_Magazine_Subscriptions.jsonl` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `amazon-subscription-boxes-2023` | acquired_processed | `Amazon_Subscription_Boxes.jsonl`, `Amazon_meta_Subscription_Boxes.jsonl` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `criteo-1tb-shard-day2015-02-15` | acquired_partial_one_shard | `day2015-02-15_shard000.parquet` | Acquired into gitignored `research/cache/raw/`; prepared into `research/cache/processed/`. |
| `mind-news-recommendation` | blocked_license_acceptance_required | none | Requires accepting the Microsoft Research License; accounts/agreements cannot be accepted on the user's behalf. |
| `yelp-open-dataset` | blocked_http_403_and_terms | none | Download returned HTTP 403 and the dataset requires accepting Yelp's license/usage terms. |
| `criteo-1tb-full` | blocked_size_only_one_shard_acquired | none | Full dataset is ~1 TB; local disk could not hold it. One shard is acquired and reported separately. |
| `kuairand` | not_acquired_terms_and_size_not_pursued | none | Registration/terms and size were not pursued within the local budget. |
| `kuaisar` | not_acquired_terms_and_size_not_pursued | none | Not pursued within the local budget (terms/size). |
| `yoochoose-recsys2015` | not_acquired_terms_not_pursued | none | Terms/registration and size not pursued within the local budget. |
| `retailrocket-ecommerce` | not_acquired_account_required | none | Kaggle account/login required; not pursued. |
| `netflix-prize` | not_acquired_account_and_terms_not_pursued | none | Account/terms not pursued; overlapping domain already covered. |

## Commands and provenance

### `movielens-32m`

- Official page: https://grouplens.org/datasets/movielens/32m/
- Repository / mirror: https://files.grouplens.org/datasets/movielens/ml-32m.zip
- Status: `acquired_processed`
- License flag: Research only; no commercial/revenue-bearing use without GroupLens permission; acknowledge GroupLens.
- Fetch / prepare commands:
  - `curl -L -o research/cache/raw/ml-32m.zip https://files.grouplens.org/datasets/movielens/ml-32m.zip`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only movielens`
- Local paths (gitignored):
  - raw: `research/cache/raw/ml-32m.zip`
  - processed: `research/cache/processed/movielens32m.npz`
  - processed: `research/cache/processed/movielens32m_content.npz`
  - processed: `research/cache/processed/movielens32m_meta.json`
  - raw checksum: `research/cache/raw/ml-32m.zip` 238,950,008 bytes SHA-256 `e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee`
  - processed checksum: `research/cache/processed/movielens32m.npz` 418,312,804 bytes SHA-256 `fe7bf548a7b9ae7e5dce261ae020418697543bf65a1726dc31d0cf1d5ee14c5c`
  - processed checksum: `research/cache/processed/movielens32m_content.npz` 17,868,962 bytes SHA-256 `ab0ce3c74a565fc6177ef805056eb7e919f34f520c833d16eea710001c1e74f4`

### `hetrec2011-lastfm-2k`

- Official page: https://grouplens.org/datasets/hetrec-2011/
- Repository / mirror: https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip
- Status: `acquired_processed`
- License flag: Research terms only; cite HetRec 2011; no commercial claims.
- Fetch / prepare commands:
  - `curl -L -o research/cache/raw/hetrec2011-lastfm-2k.zip https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only lastfm`
- Local paths (gitignored):
  - raw: `research/cache/raw/hetrec2011-lastfm-2k.zip`
  - processed: `research/cache/processed/lastfm2k.npz`
  - processed: `research/cache/processed/lastfm2k_meta.json`
  - raw checksum: `research/cache/raw/hetrec2011-lastfm-2k.zip` 2,589,075 bytes SHA-256 `6738f48195667ff03caaab4d32ca9a3133d8cc026b7c3cdaf6ce1010e913c59c`
  - processed checksum: `research/cache/processed/lastfm2k.npz` 5,785,506 bytes SHA-256 `ac0a17cd298461899bf1e785ae8e85807c77a41631e2e77e80c9cd99271bd0a8`

### `kuairec-v2`

- Official page: https://kuairec.com/
- Repository / mirror: https://github.com/kuairec/KuaiRec (code and caption/category CSV); https://zenodo.org/records/18164998 (data archive)
- Status: `acquired_processed`
- License flag: CC BY-SA 4.0 (repository) vs CC BY 4.0 (Zenodo metadata): treated as CC BY-SA 4.0.
- Fetch / prepare commands:
  - `# KuaiRec.zip obtained from Zenodo record 18164998; caption/category CSV from the KuaiRec GitHub repository`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only kuairec`
- Local paths (gitignored):
  - raw: `research/cache/raw/KuaiRec.zip`
  - raw: `research/cache/raw/kuairec_caption_category.csv`
  - processed: `research/cache/processed/kuairec_big.npz`
  - processed: `research/cache/processed/kuairec_small.npz`
  - processed: `research/cache/processed/kuairec_content.npz`
  - processed: `research/cache/processed/kuairec_meta.json`
  - raw checksum: `research/cache/raw/KuaiRec.zip` 431,964,858 bytes SHA-256 `c23f211cf109c7a060a25a4afe9e8c681b1ccbbc816cca921d87ad37dd11c70c`
  - raw checksum: `research/cache/raw/kuairec_caption_category.csv` 1,964,578 bytes SHA-256 `08f6ec40059c5a7ecdcebf615d080d9cf8f59f9497f6d66e8d5ccabdc7cab2d9`
  - processed checksum: `research/cache/processed/kuairec_big.npz` 250,760,870 bytes SHA-256 `7b752087df4b56d86b4ea7eec87e3cade87e9952520a7adefde015f6034f72f6`
  - processed checksum: `research/cache/processed/kuairec_small.npz` 130,983,900 bytes SHA-256 `70a267c3cd08a526682d6488f94a92d54c8b3ac47ca13bafa003dddfc364e895`
  - processed checksum: `research/cache/processed/kuairec_content.npz` 2,061,320 bytes SHA-256 `2d1db661e46c761b00b8f90ddb63129ec2752b9dc1850ab1deb9136e4dad52ce`

### `open-bandit-dataset-men-v1`

- Official page: https://research.zozo.com/data.html
- Repository / mirror: https://github.com/st-tech/zr-obp
- Status: `acquired_processed`
- License flag: CC BY 4.0 per paper; cite Saito et al. 2020; only the men campaign was used; bts/all avoided (6.3 GB uncompressed).
- Fetch / prepare commands:
  - `# Archive obtained from the official ZOZO Research data page (research.zozo.com/data.html)`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only open_bandit`
- Local paths (gitignored):
  - raw: `research/cache/raw/open_bandit_dataset.zip`
  - processed: `research/cache/processed/obd_random_men.npz`
  - processed: `research/cache/processed/obd_bts_men.npz`
  - processed: `research/cache/processed/obd_item_context.npz`
  - processed: `research/cache/processed/open_bandit_meta.json`
  - raw checksum: `research/cache/raw/open_bandit_dataset.zip` 412,931,917 bytes SHA-256 `e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78`
  - processed checksum: `research/cache/processed/obd_random_men.npz` 7,248,456 bytes SHA-256 `7ede858bd1ea536eebf648dfd7a1585a2e2e7ee043d0d75a548acc4551bcd019`
  - processed checksum: `research/cache/processed/obd_bts_men.npz` 65,244,904 bytes SHA-256 `54aaf2253703f5578642645453f6955e9d693058fc835ae963d5d990177d82ae`
  - processed checksum: `research/cache/processed/obd_item_context.npz` 27,086 bytes SHA-256 `2f78b6d584cbef13699dfd12f695812c40e49f97059b55b3c282e555e63e1a69`

### `amazon-digital-music-2023`

- Official page: https://amazon-reviews-2023.github.io/
- Repository / mirror: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Status: `acquired_processed`
- License flag: No explicit license in README/dataset card; research terms only; no commercial claims.
- Fetch / prepare commands:
  - `# Files Amazon_Digital_Music.jsonl and Amazon_meta_Digital_Music.jsonl downloaded from Hugging Face McAuley-Lab/Amazon-Reviews-2023`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only amazon`
- Local paths (gitignored):
  - raw: `research/cache/raw/Amazon_Digital_Music.jsonl`
  - raw: `research/cache/raw/Amazon_meta_Digital_Music.jsonl`
  - processed: `research/cache/processed/amazon-digital-music-2023.npz`
  - processed: `research/cache/processed/amazon-digital-music-2023_content.npz`
  - processed: `research/cache/processed/amazon-digital-music-2023_meta.json`
  - raw checksum: `research/cache/raw/Amazon_Digital_Music.jsonl` 78,823,304 bytes SHA-256 `9ac137137e55e34fce290670fdf44acee5afa2ffae541f4f3b366a835930a7c3`
  - raw checksum: `research/cache/raw/Amazon_meta_Digital_Music.jsonl` 67,097,002 bytes SHA-256 `7f5387e99b70631d919c87005269c555e8886ae9a60c4c59a9b6ed7881acbbec`
  - processed checksum: `research/cache/processed/amazon-digital-music-2023.npz` 24,296,832 bytes SHA-256 `eb37766cf683b2f06a5b9a46ae076cbef51086b93cc297b79a9a3efa81aa7022`
  - processed checksum: `research/cache/processed/amazon-digital-music-2023_content.npz` 10,225,625 bytes SHA-256 `a5934b645350b32a9e257a3a1e33fd4917768249e6c0f1ca9cae4446b29d2c82`

### `amazon-gift-cards-2023`

- Official page: https://amazon-reviews-2023.github.io/
- Repository / mirror: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Status: `acquired_processed`
- License flag: No explicit license in README/dataset card; research terms only; no commercial claims.
- Fetch / prepare commands:
  - `# Files Amazon_Gift_Cards.jsonl and Amazon_meta_Gift_Cards.jsonl downloaded from Hugging Face McAuley-Lab/Amazon-Reviews-2023`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only amazon`
- Local paths (gitignored):
  - raw: `research/cache/raw/Amazon_Gift_Cards.jsonl`
  - raw: `research/cache/raw/Amazon_meta_Gift_Cards.jsonl`
  - processed: `research/cache/processed/amazon-gift-cards-2023.npz`
  - processed: `research/cache/processed/amazon-gift-cards-2023_content.npz`
  - processed: `research/cache/processed/amazon-gift-cards-2023_meta.json`
  - raw checksum: `research/cache/raw/Amazon_Gift_Cards.jsonl` 50,231,035 bytes SHA-256 `b7ceead0dd6378eebfc6f4736402f85cc08e8dcb328f813c95ca68fc62d9544e`
  - raw checksum: `research/cache/raw/Amazon_meta_Gift_Cards.jsonl` 2,038,189 bytes SHA-256 `7909903c85f0690b4ff653981724af1ea6473e7b21a7e32c7adae5026240808f`
  - processed checksum: `research/cache/processed/amazon-gift-cards-2023.npz` 19,880,368 bytes SHA-256 `1f2c76d30a211c5ff0ac2481e957bfda624a50a950a091b644c746ef6c596e0f`
  - processed checksum: `research/cache/processed/amazon-gift-cards-2023_content.npz` 166,395 bytes SHA-256 `b165325c1af8a7d3584f0ec709d1a2eec6bb361e84dfa078f8f77f2d191ca49a`

### `amazon-magazine-subscriptions-2023`

- Official page: https://amazon-reviews-2023.github.io/
- Repository / mirror: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Status: `acquired_processed`
- License flag: No explicit license in README/dataset card; research terms only; no commercial claims.
- Fetch / prepare commands:
  - `# Files Amazon_Magazine_Subscriptions.jsonl and Amazon_meta_Magazine_Subscriptions.jsonl downloaded from Hugging Face McAuley-Lab/Amazon-Reviews-2023`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only amazon`
- Local paths (gitignored):
  - raw: `research/cache/raw/Amazon_Magazine_Subscriptions.jsonl`
  - raw: `research/cache/raw/Amazon_meta_Magazine_Subscriptions.jsonl`
  - processed: `research/cache/processed/amazon-magazine-subscriptions-2023.npz`
  - processed: `research/cache/processed/amazon-magazine-subscriptions-2023_content.npz`
  - processed: `research/cache/processed/amazon-magazine-subscriptions-2023_meta.json`
  - raw checksum: `research/cache/raw/Amazon_Magazine_Subscriptions.jsonl` 33,297,013 bytes SHA-256 `bf36b04bbfb41f43c49b4adbdc13969014311ffb2344f706d13c35cdea5662da`
  - raw checksum: `research/cache/raw/Amazon_meta_Magazine_Subscriptions.jsonl` 4,096,541 bytes SHA-256 `b325bc690a4b705338dfc3dd45ace5ec643dc6212cbb0c614a9b05f236ec12ab`
  - processed checksum: `research/cache/processed/amazon-magazine-subscriptions-2023.npz` 9,421,182 bytes SHA-256 `61f6b898f8d26122bd1233550962d6a26cf724b299e0c09a694c6fe12cf920db`
  - processed checksum: `research/cache/processed/amazon-magazine-subscriptions-2023_content.npz` 493,225 bytes SHA-256 `55e869a8140b0bcda386820f1a42fa7aee3d4ddc0763d3d1cdaa71cb8952ff01`

### `amazon-subscription-boxes-2023`

- Official page: https://amazon-reviews-2023.github.io/
- Repository / mirror: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Status: `acquired_processed`
- License flag: No explicit license in README/dataset card; research terms only; no commercial claims.
- Fetch / prepare commands:
  - `# Files Amazon_Subscription_Boxes.jsonl and Amazon_meta_Subscription_Boxes.jsonl downloaded from Hugging Face McAuley-Lab/Amazon-Reviews-2023`
  - `.venv/bin/python research/datasets/scripts/prepare_datasets.py --only amazon`
- Local paths (gitignored):
  - raw: `research/cache/raw/Amazon_Subscription_Boxes.jsonl`
  - raw: `research/cache/raw/Amazon_meta_Subscription_Boxes.jsonl`
  - processed: `research/cache/processed/amazon-subscription-boxes-2023.npz`
  - processed: `research/cache/processed/amazon-subscription-boxes-2023_content.npz`
  - processed: `research/cache/processed/amazon-subscription-boxes-2023_meta.json`
  - raw checksum: `research/cache/raw/Amazon_Subscription_Boxes.jsonl` 8,953,020 bytes SHA-256 `52e08112faa2b8769b35d364cbd3b8ac674ddd56621b171e7531a5a2071f460f`
  - raw checksum: `research/cache/raw/Amazon_meta_Subscription_Boxes.jsonl` 1,399,864 bytes SHA-256 `b29c7bb1e3ad1419c33142c76d39782a9b8ae2fcbe27641186b88a10e1f31575`
  - processed checksum: `research/cache/processed/amazon-subscription-boxes-2023.npz` 2,326,028 bytes SHA-256 `89fcbea80d4ca4cc30f0c7c2d35c0103124b9b8a3e3c86d1b0c02d7b3306c96e`
  - processed checksum: `research/cache/processed/amazon-subscription-boxes-2023_content.npz` 94,475 bytes SHA-256 `99383f2e0c69b30d091bfe0fc7fa36c6f6a402005088d29156a86ca06ebf23cd`

### `criteo-1tb-shard-day2015-02-15`

- Official page: https://ailab.criteo.com/download-criteo-1tb-click-logs/
- Repository / mirror: https://huggingface.co/datasets/criteo/CriteoClickLogs
- Status: `acquired_partial_one_shard`
- License flag: CC BY-NC-SA 4.0; partial scope (one shard of one day); no full-dataset claims.
- Fetch / prepare commands:
  - `# One parquet shard obtained from Hugging Face criteo/CriteoClickLogs (day 2015-02-15 shard 000); full 1 TB not downloaded`
- Local paths (gitignored):
  - raw: `research/cache/raw/criteo/day2015-02-15_shard000.parquet`
  - raw checksum: `research/cache/raw/criteo/day2015-02-15_shard000.parquet` 97,084,253 bytes SHA-256 `28e364447b86a1430431fe042a005effabd856348fe29c82ef4700f6ae8ceccc`

### `mind-news-recommendation`

- Official page: https://msnews.github.io/
- Repository / mirror: https://github.com/msnews/msnews.github.io
- Status: `blocked_license_acceptance_required`
- License flag: MSR license requires acceptance by the user; not bypassed. The GitHub page links an unofficial Hugging Face mirror which was not used.
- Local paths (gitignored):

### `yelp-open-dataset`

- Official page: https://www.yelp.com/dataset
- Repository / mirror: https://www.yelp.com/dataset/download
- Status: `blocked_http_403_and_terms`
- License flag: Yelp academic/usage terms and automated download returned HTTP 403; not pursued.
- Local paths (gitignored):

### `criteo-1tb-full`

- Official page: https://ailab.criteo.com/download-criteo-1tb-click-logs/
- Repository / mirror: https://huggingface.co/datasets/criteo/CriteoClickLogs
- Status: `blocked_size_only_one_shard_acquired`
- License flag: Full 1 TB exceeds local disk (~5 GB free at acquisition start); only one 93 MB shard was acquired and every Criteo result is labeled partial.
- Local paths (gitignored):

### `kuairand`

- Official page: https://kuairand.com/
- Repository / mirror: https://github.com/KuaiRand/KuaiRand
- Status: `not_acquired_terms_and_size_not_pursued`
- License flag: Download requires registration/terms acceptance; not pursued.
- Local paths (gitignored):

### `kuaisar`

- Official page: https://github.com/xiangyu-mm/KuaiSAR
- Repository / mirror: https://github.com/xiangyu-mm/KuaiSAR
- Status: `not_acquired_terms_and_size_not_pursued`
- License flag: Terms/size not pursued within the local budget.
- Local paths (gitignored):

### `yoochoose-recsys2015`

- Official page: https://recsys.acm.org/recsys15/challenge/
- Repository / mirror: https://recsys.acm.org/recsys15/challenge/
- Status: `not_acquired_terms_not_pursued`
- License flag: Challenge terms/registration; not pursued.
- Local paths (gitignored):

### `retailrocket-ecommerce`

- Official page: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
- Repository / mirror: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
- Status: `not_acquired_account_required`
- License flag: Requires Kaggle account/login; not pursued.
- Local paths (gitignored):

### `netflix-prize`

- Official page: https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data
- Repository / mirror: https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data
- Status: `not_acquired_account_and_terms_not_pursued`
- License flag: Account/terms and size not pursued; MovieLens-32M already covers movie ratings.
- Local paths (gitignored):

## Environment limitations observed during acquisition

- Local disk free space was about 5 GB at the start; the full Criteo 1 TB release could not fit, so one shard was acquired and labeled partial.
- Open Bandit `bts/all` is about 6.3 GB uncompressed; the `men` campaign (`random/men` 452,949 rows, `bts/men` 4,077,727 rows) was used instead and labeled.
- MIND requires accepting Microsoft Research License terms; the GitHub page links an unofficial Hugging Face mirror that was **not** used.
- Yelp download returned HTTP 403 and requires accepting usage terms; not pursued.
- The Criteo shard has one row group of 1,529,035 rows; reading it all at once exceeded memory once (exit 137), so the runner streams with `iter_batches(batch_size=50000)`.

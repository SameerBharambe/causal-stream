# Publication and Reproducibility Report

Generated at 2026-12-24T07:23:01Z by `research/benchmarks/build_reports.py`.

## Environment observed during the recorded runs

- Python 3.12.3; platform `Linux-7.0.0-38-generic-x86_64-with-glibc2.39`; CPU count 4; RAM 7.8 GiB.
- numpy 2.5.5; torch 2.16.0+cpu (CUDA available: False); device: CPU only.
- No paid compute, no GPU, no external service was used. Raw data and processed arrays stay in gitignored `research/cache/`.
- The cloud runner restarted once during the program; no final artifact was lost (one MovieLens final attempt was OOM-killed during seed 13 and rerun after a memory-release fix; the ledger was only consumed by the successful rerun).

## Final-test ledger (global, content-addressed, append-only)

Ledger: `research/manifests/final_test_ledger.json`; entries: 10.

| Seq | Dataset ID | Protocol ID | Key (first 16) | Entry hash (first 16) | Artifact SHA-256 (first 16) | Experiment |
|---|---|---|---|---|---|---|
| 1 | `hetrec2011-lastfm-2k` | `lastfm2k-group-holdout-full-v1` | `9f0da9523c270ae3` | `6e34324da3f24d9e` | `b1883946d83942f3` | `lastfm2k-final-20261224` |
| 2 | `amazon-reviews-2023-cross-category` | `amazon-cross-category-zeroshot-v1` | `8fc61ae8563fdc51` | `69cd1ddbb0677514` | `f6ff6b12701d669a` | `amazon-cross-category-final-20261224` |
| 3 | `open-bandit-dataset-men-v1` | `obd-men-offpolicy-v1` | `aeeab93fcb2c8d6d` | `2b426bd71eafda9c` | `2e60f0f45346a2c7` | `open-bandit-men-final-20261224` |
| 4 | `amazon-subscription-boxes-2023` | `amazon-2023-category-loo-v1` | `467a9aaf5920ca93` | `ff3f5d3fbe4775d8` | `878f2d4fd4e52820` | `amazon-subscription-boxes-2023-final-20261224` |
| 5 | `amazon-gift-cards-2023` | `amazon-2023-category-loo-v1` | `4770671dd3d063c5` | `3ae0be13b577a245` | `2dcf303bae8905cf` | `amazon-gift-cards-2023-final-20261224` |
| 6 | `amazon-magazine-subscriptions-2023` | `amazon-2023-category-loo-v1` | `4cccf249c0e3aadd` | `cb21f1fcc9b87467` | `b9ff54873fdbd737` | `amazon-magazine-subscriptions-2023-final-20261224` |
| 7 | `amazon-digital-music-2023` | `amazon-2023-category-loo-v1` | `403c9c81a87fef2c` | `fe21c536aec3beb0` | `2a32185c4e758152` | `amazon-digital-music-2023-final-20261224` |
| 8 | `kuairec-v2` | `kuairec-v2-big-temporal-cohort-v1` | `6bd284b24bbcb11b` | `b1f7ec49e3001596` | `9c78841546ae15d6` | `kuairec-v2-final-20261224` |
| 9 | `criteo-1tb-shard-day2015-02-15` | `criteo-shard-roworder-70-15-15-v1` | `1dd84535210e3655` | `f37706d1501a1753` | `c6baadd5128a5d00` | `criteo-shard-final-20261224` |
| 10 | `movielens-32m` | `movielens32m-per-user-temporal-cohort-v1` | `b933f31550d0a3b5` | `57c242f4f983b7a2` | `c01ae110af59f7e2` | `movielens32m-final-20261224` |

Rules enforced by `research/benchmarks/csbench/lock.py` and verified by tests:

- Key = canonical SHA-256 over dataset id, dataset SHA-256, protocol id, split SHA-256, benchmark family, version and stage.
- Consuming a key twice is refused regardless of experiment id or output path (tested in `tests_core.py`).
- Validation runs never touch the ledger (tested in `tests_core.py`).
- Manifests are immutable once written; a differing manifest for the same experiment id raises `ManifestMismatchError`.
- `write_experiment_artifact` serializes the ledger read-check-append across processes with a POSIX file lock (tested with three concurrent writers). Direct `FinalTestRegistry.consume` callers do not take that lock and must serialize externally.
- Scope limits (new runner code; the frozen artifacts predate it): the final-test key is reserved in the hash-chained ledger and the manifest is frozen and pinned before protected evaluation; train-only preparation (split construction, Open Bandit reward table, cross-category source ridge prior) finishes before reservation, and all scoring runs after it. `benchmarks/run_canonical_eval.py` still uses only a per-output-path file lock and is not routed through the global ledger. See 'Known reproducibility gaps'.

## Artifact inventory

| Dataset / protocol | Stage | Result file | Artifact SHA-256 (first 16) | Lock seq | Runtime (s) |
|---|---|---|---|---|---|
| `lastfm` | final | `research/experiments/lastfm2k-final-20261224/final.json` | `b1883946d83942f3` | 1 | 307.6 |
| `lastfm` | validation | `research/experiments/lastfm2k-validation-20261224/validation.json` | `107f19eebf145623` | - | 315.2 |
| `movielens` | final | `research/experiments/movielens32m-final-20261224/final.json` | `c01ae110af59f7e2` | 10 | 797.7 |
| `movielens` | validation | `research/experiments/movielens32m-validation-20261224/validation.json` | `e5874ac27014c735` | - | 1491.2 |
| `kuairec` | final | `research/experiments/kuairec-v2-final-20261224/final.json` | `9c78841546ae15d6` | 8 | 313.3 |
| `kuairec` | validation | `research/experiments/kuairec-v2-validation-20261224/validation.json` | `82af2e1cb05bf574` | - | 308.8 |
| `cross_category` | final | `research/experiments/amazon-cross-category-final-20261224/final.json` | `f6ff6b12701d669a` | 2 | 9.5 |
| `cross_category` | validation | `research/experiments/amazon-cross-category-validation-20261224/validation.json` | `d3c7ad5d61acb13f` | - | 7.6 |
| `open_bandit` | final | `research/experiments/open-bandit-men-final-20261224/final.json` | `2e60f0f45346a2c7` | 3 | 10.0 |
| `open_bandit` | validation | `research/experiments/open-bandit-men-validation-20261224/validation.json` | `f6da7dfb0e1d23df` | - | 6.6 |
| `criteo` | final | `research/experiments/criteo-shard-final-20261224/final.json` | `c6baadd5128a5d00` | 9 | 54.9 |
| `criteo` | validation | `research/experiments/criteo-shard-validation-20261224/validation.json` | `aff57089c80cc19f` | - | 169.7 |
| `amazon_digital_music` | final | `research/experiments/amazon-digital-music-2023-final-20261224/final.json` | `2a32185c4e758152` | 7 | 410.6 |
| `amazon_digital_music` | validation | `research/experiments/amazon-digital-music-2023-validation-20261224/validation.json` | `d75ff7213f567d64` | - | 44.3 |
| `amazon_gift_cards` | final | `research/experiments/amazon-gift-cards-2023-final-20261224/final.json` | `2dcf303bae8905cf` | 5 | 84.0 |
| `amazon_gift_cards` | validation | `research/experiments/amazon-gift-cards-2023-validation-20261224/validation.json` | `403b2422707658c1` | - | 43.2 |
| `amazon_magazine_subscriptions` | final | `research/experiments/amazon-magazine-subscriptions-2023-final-20261224/final.json` | `b9ff54873fdbd737` | 6 | 142.3 |
| `amazon_magazine_subscriptions` | validation | `research/experiments/amazon-magazine-subscriptions-2023-validation-20261224/validation.json` | `7478a97426831815` | - | 38.5 |
| `amazon_subscription_boxes` | final | `research/experiments/amazon-subscription-boxes-2023-final-20261224/final.json` | `878f2d4fd4e52820` | 4 | 206.5 |
| `amazon_subscription_boxes` | validation | `research/experiments/amazon-subscription-boxes-2023-validation-20261224/validation.json` | `4b75f04c3f37ecad` | - | 33.3 |

Every experiment directory also contains `manifest.json` with code hashes, dataset hashes, protocol/split hashes, seeds, commands and notes. The artifact hash recorded in the ledger is computed before the lock receipt is attached.

## Reproduction commands

```bash
# Environment (project virtualenv already contains numpy/torch/pyarrow/pyyaml)
.venv/bin/python research/benchmarks/csbench/tests_core.py  # via pytest, see below
.venv/bin/python -m pytest -q research/benchmarks/csbench/tests_core.py

# Data preparation (raw archives are not committed; fetch from official pages listed in research/datasets/DATASET_ACQUISITION.md)
.venv/bin/python research/datasets/scripts/prepare_datasets.py
.venv/bin/python research/datasets/scripts/build_registry.py

# Validation dry runs (no ledger writes)
.venv/bin/python research/benchmarks/run_lastfm.py --stage validation
.venv/bin/python research/benchmarks/run_movielens.py --stage validation
.venv/bin/python research/benchmarks/run_kuairec.py --stage validation
.venv/bin/python research/benchmarks/run_amazon.py --category Gift_Cards --stage validation
.venv/bin/python research/benchmarks/run_cross_category.py --stage validation
.venv/bin/python research/benchmarks/run_open_bandit.py --stage validation
.venv/bin/python research/benchmarks/run_criteo.py --stage validation

# Final runs (each consumes one global ledger key; rerunning is refused)
.venv/bin/python research/benchmarks/run_lastfm.py --stage final
.venv/bin/python research/benchmarks/run_movielens.py --stage final
.venv/bin/python research/benchmarks/run_kuairec.py --stage final
.venv/bin/python research/benchmarks/run_amazon.py --category Subscription_Boxes --stage final
.venv/bin/python research/benchmarks/run_amazon.py --category Gift_Cards --stage final
.venv/bin/python research/benchmarks/run_amazon.py --category Magazine_Subscriptions --stage final
.venv/bin/python research/benchmarks/run_amazon.py --category Digital_Music --stage final
.venv/bin/python research/benchmarks/run_cross_category.py --stage final
.venv/bin/python research/benchmarks/run_open_bandit.py --stage final
.venv/bin/python research/benchmarks/run_criteo.py --stage final

# Independent local verification (read-only)
.venv/bin/python research/benchmarks/verify_artifacts.py

# Reports
.venv/bin/python research/benchmarks/build_reports.py
```

## Leakage and protocol checks enforced by runners

- MovieLens: strict per-user timestamp bands; history/truth item overlap asserted zero; fit events strictly before the stage cutoff.
- Last.fm: grouped non-temporal 80/10/10 per-user split; history/truth overlap asserted zero; exposure bias noted because no timestamps exist.
- KuaiRec: global timestamp cutoffs at the 80th/90th percentiles; repeat exposures collapsed to the latest train row; truth items already seen in history removed and verified; validation uses the validation band, final uses the test band.
- Amazon categories: duplicate (user, item) rows collapsed to the latest review; last two unique items held out (validation, test); items with train support below 5 removed; leakage count asserted zero in artifacts.
- Cross-category: source history excludes the latest source item; target history excludes the target test item; target popularity uses target train history only; content scaler uses source statistics only. The recorded `total_leakage: 0` flag is a literal, not a separate recomputed overlap assertion; the manifest config also retains a legacy `min_train_support: 5` entry although no item-support filter is applied.
- Open Bandit: reward model and empirical target policy fit on days 0-2; evaluation on days 3-6; support floor, overlap and unique-timestamp cluster diagnostics reported. This is a train/eval window guarantee, not an item-overlap assertion.
- Criteo: 70/15/15 row-index split; temperature scaling fit on validation only; no test labels used for fitting; row-order split caveat reported. This is a split-window guarantee, not an item-overlap assertion.

Note: MovieLens and KuaiRec leakage booleans stored in artifact JSON are recorded literals; their split builders raise on history/truth overlap and band overlap before scoring. Last.fm and Amazon runners assert zero history/truth overlap explicitly.

## Verification status

- Unit tests: `research/benchmarks/csbench/tests_core.py` covers NDCG/calibration metrics, cluster bootstrap, hierarchical seed bootstrap, Holm correction, the global final-test registry, writer-level refusal of final reuse across output paths, and multi-process serialization of concurrent final writers (last run: 10 passed).
- Independent local verifier: `.venv/bin/python research/benchmarks/verify_artifacts.py` exits 0. It recomputes the ledger hash chain, each final artifact's canonical SHA-256 against the ledger and receipt, each key from `key_payload`, recorded dataset file hashes (34 verified), and manifest code hashes (139 matching). The only code drift is the disclosed MovieLens validation `run_movielens.py` change; 8 dataset hashes recorded without a path in manifests (raw archive hashes and auxiliary files not stored in manifests) cannot be file-checked and are reported as such. A third party should still run this verifier independently before citing results.
- Every final artifact stores `artifact_sha256_pre_lock`; the matching ledger entry stores the same hash. The MovieLens validation dry run preceded a memory-only change to `run_movielens.py` (freeing per-seed arrays before ItemKNN and `malloc_trim`), so its manifest code hash differs from the current file; the MovieLens final artifact matches the current runner.
- **Independent third-party reproduction has not been performed** (category E). This report records what was run locally, not an external audit.
- Raw datasets are not redistributed; reproducibility depends on public dataset availability/terms listed in the registry.
- Per-user metric arrays under experiment `_per_user/` directories are gitignored and regenerate with the runners.

## Known reproducibility gaps

- Dataset acquisition requires external downloads and license checks; blocked datasets (MIND, Yelp, full Criteo, KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket, Netflix) cannot be reproduced from this repository alone.
- Compact baselines are implemented in the research toolkit, not vendored external libraries; the reported baseline numbers are for these implementations, not for official leaderboard code.
- Wall-clock runtimes depend on the runner CPU; seeds, hashes and split definitions are the stable reproducibility contract.
- Three seeds dominate hierarchical seed-bootstrap intervals; more seeds would narrow seed-level uncertainty.
- Ledger timing (new runner code; the frozen artifacts predate it): the real-data runners reserve the key and freeze the manifest before protected evaluation, then finalize with the artifact hash and a manifest-digest check; finalization copies metadata from the ledger reservation. Open Bandit fits its train-only reward table and cross-category fits its source-only ridge prior before reserving, because their split payloads depend on those train-fit values; all protected scoring happens after reservation. `benchmarks/run_canonical_eval.py` remains on a per-output-path lock and is not routed through the global ledger; that gap is an open acceptance blocker for a future protocol revision.
- Key coverage: `EvaluationKey` hashes the primary processed dataset file plus protocol id, split hash, family, version and stage. Auxiliary inputs are outside the key: KuaiRec small-matrix file, OBD reference log and cross-category files are recorded in manifests and verified, raw archive hashes are recorded without paths, and content-feature matrices for MovieLens/Amazon/KuaiRec are neither in the key nor in those manifests.
- Manifest legacy fields: cross-category manifest config contains an unused `min_train_support: 5` field and its docstring mentions a validation band, while the implemented protocol applies no item-support filter and has no separate target validation holdout (the validation dry run uses an 80-user subset and seed 7).

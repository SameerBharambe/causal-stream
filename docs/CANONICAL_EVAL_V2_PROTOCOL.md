# Canonical Temporal Evaluation Protocol v2

Date: 2026-12-25. Status: **implemented, run and verified**. Scope: synthetic canonical temporal recommendation evaluation only. It is not customer or production evidence.

## 1. Why v2 exists (M5 closure)

Protocol v1 (`benchmarks/run_canonical_eval.py`) used a per-output-path file lock. A reviewer could bypass its final-test guard by choosing another output path. The v1 manifest, validation artifact and final artifact are historical evidence and must never be regenerated or edited.

Protocol v2 keeps v1's data, split and scoring code, but adds a distinct protocol version and routes final-test use through the global hash-chained ledger (`research/manifests/final_test_ledger.json`). Historical v1 and new v2 artifacts coexist under separate paths and are both checked by `research/benchmarks/verify_artifacts.py`.

## 2. Immutable historical v1 evidence

These files were not edited, regenerated or moved. `verify_artifacts.py` pins their file hashes and the v1 manifest digest:

| Item | Path | SHA-256 / digest |
| :--- | :--- | :--- |
| v1 manifest file | `benchmarks/results/canonical_eval_manifest.json` | file `51fece4e60cb790fb3f4e6100dae1fe96fc69981e0fa5a8a5297488ff0046c43`; canonical digest `2b8e747b4486e897472431611d3bb2b9eaeebd4a916739405b6111ed239b9853` |
| v1 final artifact | `benchmarks/results/canonical_eval_2026-12-24.json` | file `61e83417b06eef777b1c210073a654549b31a2b342d625899982a4bf9e755cdc` |
| v1 validation artifact | `benchmarks/results/canonical_eval_validation.json` | file `6f062d636105d72ae366d2a660fbb72b774f731042d14666ac6f6b70435b6b9d` |

The verifier allows only one disclosed v1 code-hash drift entry (`src/causal_stream/recommendation.py`, changed after the frozen run for optional retrieval sources and additive repetition policies). The historical manifest and artifacts were not rewritten; v2 records current code hashes. The v1 final test remains consumed once and was not rerun.

## 3. Protocol v2 definition

- Runner: `benchmarks/run_canonical_eval_v2.py` (imports v1 data, split and scoring helpers unchanged).
- `protocol`: `causalstream-canonical-temporal-eval-v2`; `protocol_version`: `"2"`; `schema_version`: `2`.
- Benchmark family: `canonical_temporal_recommendation_synthetic`; dataset ID `synthetic-canonical-recommendation`, dataset version `v1`, preprocessing version `global-temporal-split-v1`.
- Seeds: `7,13,42,101,2024`; 60 users, 120 items; global temporal cutoffs with strict `event_ts < cutoff` histories; shared candidate lists; full-truth NDCG.
- Manifest code paths are hashed: v2 runner, v1 runner, recommendation/recsys/canonical benchmark runners, `recommendation.py`, `retrieval.py`, `neural_ranker.py`, `csbench/lock.py`, `csbench/experiment.py`. The manifest also records the historical v1 reference hashes and the `git_commit` / `git_dirty` state.
- Artifacts live under `research/experiments/<experiment-id>/`: `manifest.json` plus `validation.json` for validation-only runs or `final.json` for final-test runs. v2 final artifacts must be under a ledger-linked `research/experiments/canonical-eval-v2-*` path; unledgered canonical final artifacts are rejected by the verifier.

## 4. Final-test governance flow

1. **Preflight:** the experiment ID must match `^canonical-eval-v2-[a-z0-9][a-z0-9-]{0,79}$`; non-canonical IDs are refused before manifest creation or scoring. The CLI accepts only `--experiment-id` (no `--artifact-root` or `--ledger-path` overrides). For repository-root runs, final-test execution requires the repository global ledger; an alternate ledger path raises `ValueError` before scoring. The `run_protocol(...)` parameters remain available for internal callers and tests, but repository-root final runs refuse a custom ledger or artifact root; the normal production path uses `artifact_root=ROOT` with the repository ledger.
2. **Manifest freeze:** the runner builds `manifest.json`, then calls `reserve_final_test(...)` which freezes the manifest on disk and pins its canonical SHA-256 in the reservation.
3. **Reserve before scoring:** the global ledger entry (`event: reserved`) is written before any validation or final-test scoring starts. A key already reserved for a different experiment/output path is refused; a rerun of the same experiment ID for final test is refused after completion.
4. **Score:** validation and protected final-test metrics are computed. Validation-only runs never write to the ledger.
5. **Finalize:** `write_experiment_artifact(...)` writes `final.json` with the ledger receipt (`final_test_lock`), completion entry and artifact hash. Completion metadata is copied from the reservation; the manifest digest must match.
6. **Verify:** `research/benchmarks/verify_artifacts.py` recomputes the ledger hash chain, artifact hashes, receipts, manifest digests, v2 ledger links, v1 pins and code hashes. It scans **every** `research/experiments/*/final.json` and `*/validation.json` for v2 artifacts (not only the `canonical-eval-v2-*` prefix), rejects non-canonical experiment directory names, requires a ledger completion for every v2 final, checks protocol/version/schema/stage, manifest copy and digest binding, historical reference, and receipt sequence/entry/artifact/manifest fields. Invalid JSON in any experiment final/validation artifact is a failure, and numeric `protocol_version: 2` is classified as v2 and flagged where protocol fields do not match.

Tests in `tests/test_canonical_eval_v2.py` cover historical hashes, validation without ledger writes, reserve-before-scoring ordering, receipt/ledger consistency, refusal of non-canonical experiment IDs, alternate ledger/repository-root overrides, CLI override flags, reruns, manifest mismatch and verifier detection of unledgered v2 finals under unlisted experiment directories.

**Post-run hardening disclosure:** the official v2 artifacts were generated at commit `7bd7a42`. A later independent audit found that the original v2 runner exposed `--artifact-root`/`--ledger-path` CLI overrides and accepted arbitrary experiment IDs, and that the verifier scanned only `canonical-eval-v2-*` directories. The hardening above was applied after the official run without modifying either official artifact; `verify_artifacts.py` therefore discloses post-run code drift for `benchmarks/run_canonical_eval_v2.py` on both 2026-12-25 v2 manifests (2 entries). Their frozen manifests, ledger reservation 11 / completion 12, receipt and artifact hashes still bind the run to commit `7bd7a42`, and verification passes.

## 5. Official 2026-12-25 run

Both runs started from clean commit `7bd7a420bcc973cd5b49763b476f631cafce7492`.

| Stage | Experiment ID | Ledger | Manifest SHA-256 | Artifact / receipt |
| :--- | :--- | :--- | :--- | :--- |
| Validation-only | `canonical-eval-v2-validation-20261225` | No entry written | `55ce81cf02cfd9b77adfefe2c7910360b8baba7684f70c959d866cb833d1893d` | `research/experiments/canonical-eval-v2-validation-20261225/validation.json` (`git_dirty: false`; file SHA-256 `4e609e87ea305d90bd21504880f7dcd81f1ba3d0b5a027244fdf2798c9889a0b`) |
| Final test | `canonical-eval-v2-final-20261225` | Reserved sequence **11**, completed sequence **12** (`key` `5d1a4d062938aed22e47d397b3ceec955339ef58e34538b4a91d554bc85a0c40`) | `79a79b1747be032530dee86e5daf5027b158efbe6d0ee71bbe3b4fec3c1198f1` | `research/experiments/canonical-eval-v2-final-20261225/final.json` (`final_test_lock.sequence: 12`, `artifact_sha256` `b3375eb0a035d1c386b428ce20444ffa83df28f76399e0e642a0891672c639ac`; file SHA-256 `56f57667ef88a212dbd421700c5de6efe74607b9d26e20bddd4f9e9d1c30af1a`) |

Provenance note: the final artifact records `git_dirty: true`. The only worktree delta at final-run time was the untracked validation-only output directory produced by the previous command (`research/experiments/canonical-eval-v2-validation-20261225/`). All protected code paths in the manifest matched clean commit `7bd7a42`. After the audit hardening, the verifier reports 98 matching code hashes, 60 disclosed drift entries (58 legacy + 2 v2 hardening) and zero failures. To make future final artifacts record `git_dirty: false`, commit the validation artifact before running the final-test command.

### Results (synthetic, NDCG@10 / recall@10)

Validation and final point estimates match v1 because v2 changes governance, not the data or scoring functions.

| Model | Validation NDCG@10 | Validation recall | Final NDCG@10 | Final recall |
| :--- | ---: | ---: | ---: | ---: |
| popularity | 0.0339 | 0.0667 | 0.0408 | 0.0694 |
| cosine | 0.1251 | 0.2600 | 0.1879 | 0.3117 |
| item_item | 0.1101 | 0.2200 | 0.1691 | 0.2467 |
| matrix_factorization | 0.0964 | 0.2033 | 0.1551 | 0.2483 |
| two_tower | 0.0601 | 0.1300 | 0.0532 | 0.0897 |
| hybrid | 0.1400 | 0.2833 | 0.1955 | 0.3028 |
| gbdt | 0.1421 | 0.2967 | 0.1778 | 0.2700 |
| mmoe | 0.0460 | 0.0900 | 0.0465 | 0.0800 |
| engine_rank | 0.1702 | 0.3767 | 0.2081 | 0.3411 |
| engine_rank_relevance | 0.1410 | 0.3467 | 0.2309 | 0.3969 |
| engine_full_pipeline | 0.1694 | 0.3633 | 0.1975 | 0.3228 |

Limitations are unchanged from v1: synthetic dataset; pooled bootstrap 95% CIs ignore seed clustering; shared candidate-list consistency is asserted by construction; binary holdout labels; single recorded final test. This is not a competitive win claim and not production evidence.

## 6. Independent verification

`verify_artifacts.py` (run after the official v2 final, exit 0, `failures: []`) reported:

- Ledger chain valid, 12 entries: 11 checked artifacts / 11 expected, 1 v2 reservation linked to 1 completion, 2 v2 manifest-digest checks.
- Historical v1: `verified: true`, manifest digest and pinned files unchanged, 5 matching code paths with the disclosed `recommendation.py` drift.
- Canonical v2: 1 reservation, 1 completion, 1 final artifact, 1 validation artifact, 0 unledgered final artifacts.
- 22 manifests parsed; 34 dataset hashes verified (8 dataset items have no manifest path); 98 code hashes matching; 60 disclosed post-run drift entries (58 on legacy 2026-12-24 artifacts + 2 for post-run v2 runner hardening); 0 failures.

Evidence log: `docs/acceptance/final-completion-20261225/verify_artifacts.log`.

## 7. Migration and compatibility

- Keep v1 files untouched. Do not regenerate their hashes or remake the v1 protocol into v2.
- Use v2 for every new canonical final-test run. Validation-only runs use the v2 runner with no ledger mutation.
- Any future scoring/data change requires a new protocol version (v3) with new code hashing, its own manifest/dataset/preprocessing identifiers, and updated verifier rules; do not silently change v2.
- The v2 CLI deliberately refuses non-canonical experiment IDs, artifact-root/ledger-path overrides and reruns of a consumed key; repository-root final runs are bound to the repository ledger and artifact root. Custom `run_protocol` overrides remain for isolated unit tests. The ledger is local tamper-evident accounting, not an external service.
- Legacy real-data artifacts remain frozen and ledger-linked as recorded on 2026-12-24; this pass did not rerun them.

## 8. M5 acceptance status

M5 is closed for the canonical protocol after audit follow-up: a versioned protocol exists, v1 evidence and hashes are preserved, v2 artifacts are separate and ledger-linked, final-test keys are reserved before scoring, the CLI refuses non-canonical IDs and ledger/artifact-root overrides, repository final runs are bound to the global ledger, the verifier scans all experiment directories for v2 artifacts and checks manifest/receipt binding, hashes and provenance are verified independently, and compatibility/bypass tests exist. Residual limits (synthetic data, local ledger, pooled bootstrap ignoring seed clusters, and the disclosed post-run runner-hardening drift) are documented and do not reopen the bypass defect.

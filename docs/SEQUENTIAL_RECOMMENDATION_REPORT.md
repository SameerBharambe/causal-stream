# Sequential Recommendation Report (2026-12-24)

Validation-only comparison of compact sequential reference models on real
timestamped interaction sequences (one seed, 7).

## Implemented research adapters

- **GRU4Rec** (`csbench.advanced_models.GRU4Rec`): item embedding + GRU encoder,
  sampled-softmax next-item training, full-catalog scoring in batches.
- **BERT4Rec** (`csbench.advanced_models.BERT4Rec`): one bidirectional
  transformer block, Cloze-style masked-position training (last position and
  random earlier positions), trailing mask token for next-item inference.
- Existing **SASRec** compact baseline (`csbench.models.SASRecBaseline`) remains
  unchanged; its frozen KuaiRec final artifact reports NDCG@10 0.0810 on shared
  sampled candidates (see `docs/COMPETITIVE_BENCHMARK_REPORT.md`).

All three are compact CPU references, not tuned reproductions of the papers.

## MovieLens-32M validation (600 users, sequences from train band only)

| Model / fusion | Recall@50 | Recall@100 | Recall@500 | NDCG@10 | Train s | Score s/user |
| --- | --- | --- | --- | --- | --- | --- |
| gru4rec | 0.0026 | 0.0077 | 0.0304 | 0.0010 | 9.8 | 0.001 |
| bert4rec | 0.0088 | 0.0198 | 0.0637 | 0.0006 | 9.9 | 0.002 |
| rrf_hybrid | 0.1917 | 0.2906 | 0.5583 | 0.0695 | n/a | 0.007 |

- GRU4Rec and BERT4Rec use train-band sequences from all users (up to 200k
  sequences), one epoch of 150 sampled steps, dim 32, maxlen 30, 32 sampled
  negatives. Histories are truncated to the most recent 50 items.

## KuaiRec v2 validation (600 users, sequences from train band only)

| Model / fusion | Recall@50 | Recall@100 | Recall@500 | NDCG@10 | Train s | Score s/user |
| --- | --- | --- | --- | --- | --- | --- |
| gru4rec | 0.0083 | 0.0133 | 0.0701 | 0.0043 | 17.4 | 0.001 |
| bert4rec | 0.0132 | 0.0210 | 0.0866 | 0.0041 | 22.5 | 0.001 |
| rrf_hybrid | 0.0215 | 0.0349 | 0.0921 | 0.0076 | n/a | 0.010 |

## Findings and limits

- Compare these full-catalog numbers with popularity and ItemKNN in
  `RETRIEVAL_ENGINE_EVALUATION.md`. **Negative result:** on MovieLens-32M
  validation full-catalog Recall@100 was 0.0077 for GRU4Rec and
  0.0198 for BERT4Rec, far below ItemKNN
  (0.3248) and RRF (0.2906); on KuaiRec,
  GRU4Rec (0.0133) and BERT4Rec (0.0210) were below
  time-aware popularity (0.0377). These compact sequential
  adapters are not retained as default retrievers under this evidence. Sequence
  models are useful only where they beat non-sequential retrievers under the
  same eligibility; these tables do not show that here.
- **Not measured:** sequence-length sensitivity, new-session performance,
  user-history-length sensitivity, and MRR/HR at multiple cutoffs for the new
  adapters. These are open gaps, not claimed results.
- Sequential models should not be used where event order or timestamps are
  unreliable. The Amazon Reviews 2023 and Criteo shard experiments rely on
  timestamps/sparse features and were not given sequential models; the
  timestamp quality of each dataset is documented in its dataset manifest.
- Training used sampled negatives and full-catalog top-K evaluation excludes
  training history for all models.

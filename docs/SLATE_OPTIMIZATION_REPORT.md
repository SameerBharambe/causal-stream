# Slate Optimization Report (2026-12-24)

## What changed

- `RerankConfig` now supports an explicit repetition policy:
  - `suppress_recent` (default, backward compatible): suppress the recent
    positive profile window.
  - `suppress_consumed`: suppress every positive consumption event
    (`view`, `click`, `add_to_cart`, `conversion`, `purchase`) within an
    optional `repetition_window_s`. Impressions never suppress.
  - `decay`: never hide a consumed item; subtract
    `repetition_penalty * 2^(-age / repetition_decay_half_life_s)` from its
    score so recent consumption is down-ranked and older items can re-enter.
  - `allow`: no repetition handling.
- Hard constraints (availability, eligibility, price range, blocked
  categories/sellers, sponsor cap, max per category/seller) remain enforced
  before diversity selection. MMR and xQuAD remain configurable diversity modes.
- The API persists the new policy fields in recommendation experiences. Studio's
  Methods & Retrieval tab lists the supported repetition policies read-only; it
  does not provide an editor for repetition or diversity settings (configure
  them through the recommendation-experience API).

## Measured repetition outcomes (validation, 50 users, K=10, seed 7)

| Dataset / scope | Policy | All-time repetition violations | Rate | Slate positions |
| --- | --- | --- | --- | --- |
| MovieLens-32M validation | prior (suppress_recent) | 140 | 28.00% | 500 |
| MovieLens-32M validation | upgraded (suppress_consumed) | 0 | 0.00% | 500 |
| KuaiRec v2 validation | prior (suppress_recent) | 301 | 60.20% | 500 |
| KuaiRec v2 validation | upgraded (suppress_consumed) | 0 | 0.00% | 500 |

- Both upgraded runs used `repetition_policy=suppress_consumed` with
  `diversity_mode=mmr`, `diversity_lambda=0.15`, and sources
  two_tower/item_item/session/time_aware popularity/cold_start. Repetition was
  zero on these slates; fallback users were 0 (MovieLens) and
  0 (KuaiRec).
- **Not blind exclusion:** the runtime does not force one policy. `decay` keeps
  repeat candidates available with a recency penalty (unit-tested with a
  half-life and window), and `allow` exists for products where repeats are the
  desired behavior (for example consumables). Suppression applies only to
  consumption events; impressions are never treated as consumption.
- Unit tests in `tests/test_advanced_platform.py` cover windowed suppression,
  decay ordering and reasons, allow, disabled suppression, impression
  non-suppression, and the fallback when all candidates were consumed.

## Constraint and slate observability

- `RecommendationResult` exposes `constraints_applied`, `source_contributions`
  (generated, retrieved and selected counts per candidate source), `funnel`,
  `retrieval_index_version`, per-item components/contributions/rerank_adjustment,
  and reasons including `diversity_penalty`, `novelty_bonus` and
  `repetition_penalty`. Existing offline evaluation reports diversity, novelty,
  serendipity, catalog coverage, long-tail exposure, popularity bias and
  repetition quality metrics.
- The upgraded engine validation measured repetition, NDCG@10, retrieval recall
  and latency; it did **not** measure per-constraint satisfaction deltas,
  long-term re-exposure, or Pareto tradeoffs between objectives on real data.
  Those remain open evaluations; no diversity/novelty numbers are claimed here.

## Limitations

- All-time repetition is measured against the user's full training history; in
  media domains that is the correct notion of already consumed. For repeatable
  purchases, product-specific windows and decay parameters need online or
  longer-horizon validation.
- Decay is a heuristic exposure control, not a causal model of repeat
  satisfaction or long-term value.
- Slate-level optimization is greedy (MMR/xQuAD), not a global slate optimizer.
- No online experiment was run; all evidence is offline validation.

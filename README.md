# AvitoTechRankingMLCup2026


Reranking model for marketplace feeds: given a user's interaction history and a set of
candidate items, predict which candidates will get a target action. Metric: **NDCG@30**.

**Result: 0.3814 public NDCG@30** over 2 weeks of solo development.
Final submission: 7-member ensemble, rank-mean fusion.
Best single model: 0.3758.

https://ods.ai/competitions/avitotechrecsys2026

## Final solution

### Architecture

DIN-style transformer reranker (PyTorch + Lightning):

- **Feature embedding block** per input group (candidate / user / history) with an
  optional **DCN-v2 cross layer** (low-rank, zero-init projection) for explicit
  feature crossing.
- **History encoder**: Transformer (1 layer) or **Conformer block** (Macaron FFN +
  MHSA + ConvModule with GroupNorm) over padded history tokens, with a learnable
  `[EMPTY_HIST]` token for cold users and zero-init positional embeddings.
- **Cross-decoder (DIN-style)**: candidates attend over encoded history
  (cross-attention). In one variant, attention receives an **interest-guided
  additive bias**: each candidate selects its closest of K user interests and the
  attention logits are biased toward history items assigned to that interest.
- **Candidate self-attention** over the feed for listwise context (user token prepended).
- **Siamese scoring head**: `[cand, user, cand * user, |cand - user|]` → MLP → logits.

### Features (the biggest single source of gains)

- **Hard overlap** (candidate × history): category / item-id match counts, rates,
  recency (`1 / rank`), `log1p`-compressed.
- **Soft embedding match** (candidate × history, cosine): `max`, `mean`, and
  **recency-weighted max** — the largest single improvement late in the competition.
- **User × candidate** embedding similarity: cosine + `sign · log1p(|dot|)` —
  features that the organizers' CatBoost baseline already used as explicit inputs.
- Multi-interest: K learnable queries attend over history (MIND/ComiRec-style,
  no capsule routing — candidates are fixed); candidate–interest similarities enter
  the scoring head as 2 extra features, with diversity + assignment-sharpness losses.

Not implemented (planned, cut for time): item/user CTR target statistics with
time-snapshot windows, stacking (GBDT meta-ranker over member scores), TTA.

### Training

- **IterableDataset** streaming pipeline (Polars for ETL) — constant memory, no
  full-dataset materialization.
- Losses per member: **BCE**, **LambdaLoss** (ΔNDCG-weighted pairwise), **ListNet**
  (KL, label smoothing), BCE+Lambda, BCE+ListNet. Loss-annealing experiments
  degraded results and were dropped.

### Ensemble

7 members (architectural / loss / feature diversity), fused by **mean of
per-feed ranks** (higher fused rank = better):

| Stage | Public NDCG@30 |
|---|---|
| First working single | 0.3699 |
| + Conformer history encoder | 0.3723 (single) |
| + Multi-interest v1 | 0.3736 (single) / 0.3771 (ens) |
| + Soft embedding match | 0.3758 (single) / 0.3796 (ens) |
| + Recency-weighted soft match | 0.3809 (ens) |
| + Interest-guided attention bias | 0.3814 (ens, **final**) |

Fusion experiments: RRF (k=5..60) and weighted fusion were tested against rank-mean
using **offline top-30 churn analysis** on submitted predictions; rank-mean retained.

## Key learnings

1. **Explicit features > architecture.** Match features (soft cosine similarity,
   recency weighting) delivered more than every architectural change combined.
2. **Weak members dilute the ensemble.** A member needs to be both decorrelated
   (pairwise rank-corr ≤ ~0.91) *and* not weaker than the pool top. Two add-member
   experiments with weaker singles (0.365 / 0.368) degraded the ensemble.
3. **Rank-mean is robust for homogeneous ensembles.** All pairwise correlations were
   0.90–0.94; leave-one-out churn was ~1.5% of top-30 slots per member.
4. **Zero-init every additive branch** (DCN projection, conv residuals, interest
   bias): new components start as identity, training stability is preserved and
   ablations become clean flag-flips.
5. **Validate the ensemble offline before burning submissions.** Churn analysis +
   correlation matrices over submitted predictions caught a broken fusion
   implementation (sign inversion) before it distorted conclusions.
6. **Target statistics must be computed from the past only.** Global CTR statistics
   leak the future into training rows; time-snapshot (expanding-window) tables are
   the correct form if used.

## Requirements

```
PyTorch, PyTorch Lightning, Polars, CatBoost (baselines), TensorBoard.
```
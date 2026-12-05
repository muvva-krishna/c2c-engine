# `c2c-engine` — C2C Unifying Retrieval, Semantic ID & Pricing Engine

`c2c-engine` is a modular ML systems prototype for consumer-to-consumer (C2C) and recommerce marketplaces. It unifies **multi-view hybrid retrieval**, **3-level RQ-VAE Semantic IDs**, **sold-out substitute recovery**, and **split-conformal comparable pricing** behind strict immutable contracts and a single Qdrant vector index.

---

## Why C2C Marketplaces Need a Dedicated Engine

Unlike traditional B2C e-commerce catalogs, C2C marketplaces are characterized by:
1. **High sold-out churn:** Most listings are 1-of-1 items. Naive post-filtering on top-K vector search drops valid results when sold items crowd the top of the index, and sold product pages cause buyer bounce.
2. **Compound metadata filters:** Buyers routinely stack `city`, `category`, `brand`, `status=active`, and `asking_price <= budget` simultaneously.
3. **Sparse, noisy seller uploads:** Titles lack standardized SKUs, descriptions are short or missing, and many listings have only a single thumbnail photo.
4. **Uncalibrated pricing:** Category averages ignore condition, defects, and visual similarity, while point estimates without confidence bounds mislead sellers on thin comps.

`c2c-engine` addresses all four through a single, protocol-driven pipeline.

---

## System Architecture

```text
Raw Marketplace Feeds (JSONL / CSV + Images + optional schema_map.yaml)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 1. Ingestion & Normalization (MarketplaceAdapter)                         │
│    CircleStoreAdapter / MerRecAdapter / GenericTabularAdapter             │
│    • Immutable CanonicalListing (Pydantic v2)                             │
│    • Currency cleanup, condition grading, defect & facet extraction       │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 2. Multi-View Encoding (MultiViewEncoder + BM25SparseEncoder)             │
│    • SigLIP 2 (768-dim): primary_img, secondary_img, text (+ .npz cache)  │
│    • BM25 Sparse Lexical: exact brand, model, and SKU tokens              │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 3. Semantic ID Quantization (RQVAEQuantizer)                              │
│    • Fuses (primary_img, secondary_img, text) -> L2-normalized 768-dim    │
│    • 3-level Residual Vector Quantizer (EMA + commitment loss)            │
│    • Assigns hierarchical discrete Semantic IDs: (c1, c2, c3)             │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 4. Unified Qdrant Hybrid Index (QdrantAdaptiveIndex)                      │
│    • Named dense vectors: primary_img, secondary_img, text (Cosine)       │
│    • Sparse vector: lexical (BM25)                                        │
│    • Payload indexes: city, category, brand, condition, status,           │
│      asking_price, sem_c1, sem_c2, sem_c3                                 │
└───────┬───────────────────────────┬───────────────────────────┬───────────┘
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────────┐   ┌───────────────────────┐   ┌───────────────────────┐
│ Hybrid Search     │   │ Sold-Out Recovery     │   │ Comparable Pricing    │
│ (c2c search)      │   │ (SoldOutCascade)      │   │ (LLPCompPricer)       │
│ • Adaptive planner│   │ • Category-scoped     │   │ • (c1,c2) -> cat comps│
│   (filterable_hnsw│   │   (c1,c2) -> (c1)     │   │ • Monotonic condition │
│   / ACORN-1)      │   │   prefix cascade      │   │   multipliers +       │
│ • 4-way RRF fusion│   │ • Visual k-NN         │   │   defect penalties    │
│   + true cosine   │   │   fallback if empty   │   │ • Split-conformal     │
│   view_scores     │   │ • Active-only filter  │   │   [low, high] band    │
│                   │   │                       │   │ • Abstention gate ->  │
│                   │   │                       │   │   seller evidence ask │
└───────────────────┘   └───────────────────────┘   └───────────────────────┘
```

---

## Core Components & Design Choices

### 1. Frozen Contracts & Protocols ([`src/c2c_engine/contracts.py`](src/c2c_engine/contracts.py))
- All data models (`CanonicalListing`, `EncodedListing`, `SearchQuery`, `SearchHit`, `CompPricingResult`, `BenchmarkReport`) use **frozen Pydantic v2** schemas.
- All subsystems implement `@runtime_checkable` Protocols (`MarketplaceAdapter`, `MultiViewEncoder`, `SemanticIDQuantizer`, `HybridVectorIndex`, `CompPricer`), allowing components (e.g., `MockEncoder` vs. `SigLIP2Encoder`) to be swapped cleanly without changing downstream code.

### 2. Marketplace Adapters ([`src/c2c_engine/adapters/`](src/c2c_engine/adapters/))
- **`GenericTabularAdapter`**: Schema-mapped CSV/JSONL/NDJSON loader with configurable `schema_map.yaml`.
- **`CircleStoreAdapter` & `MerRecAdapter`**: Domain presets with INR/currency normalization, condition-grade mapping (`like_new`, `good`, `fair`, `needs_repair`), and regex-based defect/brand extraction.

### 3. Multi-View & Lexical Encoders ([`src/c2c_engine/encoders/`](src/c2c_engine/encoders/))
- **`SigLIP2Encoder`**: Encodes `primary_img`, `secondary_img`, and `text` into 768-dim L2-normalized embeddings using `google/siglip2-base-patch16-256` with disk `.npz` caching.
- **`BM25SparseEncoder`**: Fits an IDF-weighted sparse vocabulary over listing text to preserve exact brand, model, and SKU matches that dense vision-language models often blur.
- **`MockEncoder`**: Deterministic hash-based 768-dim encoder for fast CI tests and offline runs.

### 4. 3-Level RQ-VAE Semantic IDs ([`src/c2c_engine/quantizer/rqvae.py`](src/c2c_engine/quantizer/rqvae.py))
- Fuses multi-view embeddings (`0.4 * primary_img + 0.2 * secondary_img + 0.4 * text`), passes through a PyTorch MLP encoder, and quantizes residuals across 3 hierarchical codebooks using **EMA codebook updates** and a straight-through estimator.
- Produces `(c1, c2, c3)` discrete Semantic IDs persisted in `.pt` checkpoints and indexed in Qdrant payloads (`sem_c1`, `sem_c2`, `sem_c3`).

### 5. Adaptive Hybrid Index & Sold-Out Cascade ([`src/c2c_engine/retrieval/qdrant_index.py`](src/c2c_engine/retrieval/qdrant_index.py))
- **Adaptive Query Planner**: Automatically routes queries between `filterable_hnsw` and **ACORN-1** (`AcornSearchParams`) based on active filter cardinality and index sold-churn ratio, while also supporting `post_filter`, `post_filter_5x`, `bm25_only`, and `plain_hnsw` modes for ablation.
- **4-Way RRF + True Cosine Scoring**: Prefetches across `primary_img`, `secondary_img`, `text`, and `lexical` with Reciprocal Rank Fusion (`Fusion.RRF`), and computes true cosine similarity on returned points (`view_scores["cosine"]`) for downstream uncertainty estimation.
- **`SoldOutCascade`**: When an item is sold, retrieves active substitutes by cascading through category-scoped `(c1, c2)` → `(c1,)` Semantic ID prefixes ranked by visual similarity, with a same-category visual k-NN fallback.

### 6. Comparable Pricing & Abstention Gate ([`src/c2c_engine/pricing/llp_pricer.py`](src/c2c_engine/pricing/llp_pricer.py))
- **Comparable Retrieval**: Prioritizes category-matched `(c1, c2)` peers before broadening to category-level hybrid search.
- **Condition & Defect Adjustments**: Fits monotonic condition multipliers relative to `good` via shrinkage toward priors, and applies bounded keyword-based defect penalties.
- **Split-Conformal Calibration**: Calibrates a finite-sample nonconformity quantile `q_hat` on held-out listings to emit `[predicted_low, predicted_median, predicted_high]` bands scaled by local comparable IQR.
- **Actionable Abstention**: Combines comparable distance, IQR spread, comp scarcity, and missing metadata/photos into an uncertainty score. High-uncertainty listings return `ABSTAIN_REQUEST_EVIDENCE` with concrete seller prompts (e.g., *"Upload secondary close-up showing condition/defects"*, *"Specify item brand"*) or `ABSTAIN_HUMAN_QA`.

### 7. Automated 3-Suite Evaluation Harness ([`src/c2c_engine/eval/harness.py`](src/c2c_engine/eval/harness.py))
- **Suite A (Retrieval & Filter Stress):** Compares `post_filter`, `post_filter_5x`, `bm25_only`, `plain_hnsw`, `filterable_hnsw`, and `acorn` on Recall@5, MRR@5, Zero-Result Rate, and P50/P95 latency.
- **Suite B (Cold-Start Substitution):** Masks 20% of active listings as sold and compares `rqvae_sold_out_cascade` against `same_category_visual_knn` and `raw_visual_knn`.
- **Suite C (Pricing & Conformal Calibration):** Benchmarks `LLPCompPricer` against `category_median`, `category_condition_median`, and `raw_knn_median` on the same calibration/test split, plus a Risk-Coverage curve.

---

## Project Layout

```text
c2c-engine/
├── pyproject.toml
├── scripts/
│   └── generate_synthetic_c2c.py   # 300-item synthetic C2C generator
├── src/c2c_engine/
│   ├── contracts.py                # Frozen Pydantic v2 models & Protocols
│   ├── config.py                   # Qdrant, Encoder, Quantizer, Pricing configs
│   ├── cli.py                      # Typer CLI (ingest, search, price, bench, run-all)
│   ├── adapters/                   # GenericTabular, CircleStore, MerRec, normalizers
│   ├── encoders/                   # SigLIP2Encoder, BM25SparseEncoder, MockEncoder
│   ├── quantizer/                  # 3-level RQVAEQuantizer (.pt checkpoints)
│   ├── retrieval/                  # QdrantAdaptiveIndex + SoldOutCascade
│   ├── pricing/                    # LLPCompPricer + split-conformal calibration
│   └── eval/                       # 3-suite EvaluationHarness & report exporter
└── tests/                          # Unit & E2E tests (21 tests)
```

---

## Quickstart

### Setup

```bash
uv venv .venv
uv pip install -e ".[dev]"
```

### 1. Generate the Synthetic C2C Dataset (or use your own inbox)

```bash
.venv/bin/python scripts/generate_synthetic_c2c.py --out data/inbox/synthetic_c2c
```

Or place your own `.jsonl` / `.csv` + `images/` folder (with optional `schema_map.yaml`) under `data/inbox/<source>/`.

### 2. Run the End-to-End Pipeline (`c2c run-all`)

Fast offline run with `MockEncoder`:

```bash
.venv/bin/c2c run-all \
  --source synthetic_c2c \
  --input data/inbox/synthetic_c2c \
  --encoder mock \
  --out reports/
```

With **SigLIP 2** (`google/siglip2-base-patch16-256`) and a local Qdrant server (`docker run -p 6333:6333 qdrant/qdrant:latest`):

```bash
.venv/bin/c2c run-all \
  --source circlestore \
  --adapter circlestore \
  --input data/inbox/circlestore \
  --encoder siglip2 \
  --qdrant-url http://localhost:6333 \
  --out reports/
```

### 3. Individual CLI Commands

```bash
# Ingest listings into Qdrant and save quantizer/BM25 artifacts
.venv/bin/c2c ingest --source custom --input data/inbox/synthetic_c2c --encoder mock --qdrant-path .cache/qdrant

# Compound-filtered hybrid search
.venv/bin/c2c search --source custom --text "ergonomic chair" --filter city=Bengaluru --filter status=active --qdrant-path .cache/qdrant

# Comparable price check with abstention gate
.venv/bin/c2c price --source custom --title "Ergonomic Mesh Office Chair" --category chairs --asking-price 5500 --qdrant-path .cache/qdrant
```

---

## Verification

```bash
.venv/bin/ruff check src/ tests/
.venv/bin/mypy src/
.venv/bin/pytest -q
```

---

## Sample Offline Evaluation

As a reference sanity check, running `c2c run-all` in local `:memory:` Qdrant on the 300-item synthetic C2C dataset (`mock` encoder) and a 120-item scraped CircleStore sample (`siglip2` encoder) produced:

- **Filtered Retrieval:** Eliminated compound-filter zero-result failures (`0.6667` / `0.4583` under naive `post_filter` → `0.0000` with pre-filtered hybrid RRF).
- **Sold-Out Substitution:** `SoldOutCascade` achieved `1.0000` Category@5 with `0.0000` zero-result rate on both datasets (vs. `0.8250` and `0.5905` for unfiltered `raw_visual_knn`).
- **Comparable Pricing:** On the 300-item synthetic benchmark, `LLPCompPricer` achieved `1698.35` MAE (`74.64%` within-20% accuracy, `95.65%` empirical interval coverage) vs. `3486.74` MAE (`31.88%`) for `raw_knn_median` and `8416.05` MAE (`13.04%`) for `category_median`.

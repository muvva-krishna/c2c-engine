"""Unit tests for RQVAEQuantizer, QdrantAdaptiveIndex, and SoldOutCascade."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from c2c_engine.config import QdrantConfig, QuantizerConfig
from c2c_engine.contracts import (
    CanonicalListing,
    ConditionGrade,
    EncodedListing,
    HybridVectorIndex,
    ListingStatus,
    SearchQuery,
    SemanticIDQuantizer,
)
from c2c_engine.quantizer.rqvae import RQVAEQuantizer, fuse_multiview_vectors
from c2c_engine.retrieval.qdrant_index import QdrantAdaptiveIndex, SoldOutCascade

DIM = 768


def _unit_vec(seed: int, dim: int = DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def _basis_vec(axis: int, dim: int = DIM, noise_seed: int | None = None) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    vec[axis % dim] = 1.0
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        vec += 0.05 * rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def _make_listing(
    listing_id: str,
    *,
    city: str = "Austin",
    category: str = "cameras",
    brand: str | None = "Canon",
    condition: ConditionGrade = ConditionGrade.GOOD,
    status: ListingStatus = ListingStatus.ACTIVE,
    asking_price: float = 150.0,
) -> CanonicalListing:
    return CanonicalListing(
        listing_id=listing_id,
        source="test_market",
        title=f"Item {listing_id}",
        description=f"Description for {listing_id}",
        images=[f"{listing_id}_1.jpg", f"{listing_id}_2.jpg"],
        asking_price=asking_price,
        currency="USD",
        city=city,
        category=category,
        brand=brand,
        condition=condition,
        status=status,
        created_at=datetime(2026, 2, 1, 10, 0, tzinfo=UTC),
    )


def test_rqvae_quantizer_fit_encode_checkpoint_and_prefix_index(tmp_path: Path) -> None:
    cfg = QuantizerConfig(codebook_size=16, num_levels=3, random_state=7)
    quantizer = RQVAEQuantizer(config=cfg, epochs=15, batch_size=32)
    assert isinstance(quantizer, SemanticIDQuantizer)

    vectors = [_unit_vec(i) for i in range(64)]
    t0 = time.perf_counter()
    quantizer.fit(vectors)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0
    assert quantizer.is_fitted

    sem_ids = quantizer.encode_batch(vectors[:10])
    assert len(sem_ids) == 10
    for c1, c2, c3 in sem_ids:
        assert 0 <= c1 < 16
        assert 0 <= c2 < 16
        assert 0 <= c3 < 16

    single_id = quantizer.encode(vectors[0])
    assert single_id == sem_ids[0]

    items = [(f"item-{i}", sem_id) for i, sem_id in enumerate(sem_ids)]
    quantizer.build_prefix_index(items)
    c1, c2, _ = sem_ids[0]
    assert "item-0" in quantizer.lookup_prefix((c1,))
    assert "item-0" in quantizer.lookup_prefix((c1, c2))

    ckpt = tmp_path / "rqvae.pt"
    quantizer.save(ckpt)
    loaded = RQVAEQuantizer.load(ckpt)
    assert loaded.is_fitted
    assert loaded.encode(vectors[0]) == single_id
    assert "item-0" in loaded.lookup_prefix((c1, c2))

    fused = fuse_multiview_vectors(vectors[0], vectors[1], vectors[2])
    assert len(fused) == DIM
    assert np.linalg.norm(fused) == pytest.approx(1.0, abs=1e-4)


def test_qdrant_hybrid_rrf_ranking() -> None:
    index = QdrantAdaptiveIndex(QdrantConfig(path=":memory:", collection_name="rrf_test"))
    assert isinstance(index, HybridVectorIndex)
    index.ensure_collection()

    target_img = _basis_vec(0)
    target_txt = _basis_vec(1)
    orth_vec = _basis_vec(50)

    listings = [
        _make_listing("multi-match"),
        _make_listing("img-only"),
        _make_listing("txt-only"),
        _make_listing("lexical-only"),
    ]
    encoded = [
        EncodedListing(
            listing_id="multi-match",
            primary_image_vec=target_img,
            secondary_image_vec=target_img,
            text_vec=target_txt,
            sparse_indices=[10, 20],
            sparse_values=[1.0, 1.0],
            semantic_id=(1, 2, 3),
        ),
        EncodedListing(
            listing_id="img-only",
            primary_image_vec=target_img,
            secondary_image_vec=orth_vec,
            text_vec=orth_vec,
            sparse_indices=[99],
            sparse_values=[1.0],
            semantic_id=(1, 2, 4),
        ),
        EncodedListing(
            listing_id="txt-only",
            primary_image_vec=orth_vec,
            secondary_image_vec=orth_vec,
            text_vec=target_txt,
            sparse_indices=[99],
            sparse_values=[1.0],
            semantic_id=(1, 3, 4),
        ),
        EncodedListing(
            listing_id="lexical-only",
            primary_image_vec=orth_vec,
            secondary_image_vec=orth_vec,
            text_vec=orth_vec,
            sparse_indices=[10, 20],
            sparse_values=[1.0, 1.0],
            semantic_id=(2, 1, 1),
        ),
    ]
    index.upsert(listings, encoded)

    hits = index.search(
        SearchQuery(top_k=4, retrieval_mode="filterable_hnsw"),
        query_text_vec=target_txt,
        query_image_vec=target_img,
        sparse_indices=[10, 20],
        sparse_values=[1.0, 1.0],
    )
    assert len(hits) == 4
    assert hits[0].listing.listing_id == "multi-match"
    assert hits[0].semantic_id == (1, 2, 3)
    assert hits[0].rank == 1


def test_post_filter_zero_results_vs_filterable_and_acorn_recovery() -> None:
    index = QdrantAdaptiveIndex(QdrantConfig(path=":memory:", collection_name="filter_test"))
    index.ensure_collection()

    query_vec = _basis_vec(0)
    # 10 distractors that are close to query_vec but in Austin / sold
    listings: list[CanonicalListing] = []
    encoded: list[EncodedListing] = []
    for i in range(10):
        lid = f"distractor-{i}"
        listings.append(
            _make_listing(
                lid,
                city="Austin",
                category="bikes",
                status=ListingStatus.SOLD,
            )
        )
        near_vec = _basis_vec(0, noise_seed=100 + i)
        encoded.append(
            EncodedListing(
                listing_id=lid,
                primary_image_vec=near_vec,
                secondary_image_vec=near_vec,
                text_vec=near_vec,
                sparse_indices=[1],
                sparse_values=[1.0],
                semantic_id=(0, 0, i % 16),
            )
        )

    # 2 target items further from query_vec that match the selective compound filter
    for i, axis in enumerate((10, 11)):
        lid = f"target-{i}"
        listings.append(
            _make_listing(
                lid,
                city="Seattle",
                category="cameras",
                status=ListingStatus.ACTIVE,
            )
        )
        far_vec = _basis_vec(axis)
        encoded.append(
            EncodedListing(
                listing_id=lid,
                primary_image_vec=far_vec,
                secondary_image_vec=far_vec,
                text_vec=far_vec,
                sparse_indices=[5],
                sparse_values=[1.0],
                semantic_id=(3, 4, i),
            )
        )

    index.upsert(listings, encoded)

    selective_filters = {
        "city": "Seattle",
        "category": "cameras",
        "status": ListingStatus.ACTIVE,
    }

    # post_filter fetches top_k=5 unfiltered -> all 5 are distractors -> 0 results!
    post_hits = index.search(
        SearchQuery(filters=selective_filters, top_k=5, retrieval_mode="post_filter"),
        query_text_vec=query_vec,
        query_image_vec=query_vec,
    )
    assert post_hits == []

    # filterable_hnsw and acorn pre-filter and recover both target items
    fh_hits = index.search(
        SearchQuery(filters=selective_filters, top_k=5, retrieval_mode="filterable_hnsw"),
        query_text_vec=query_vec,
        query_image_vec=query_vec,
        sparse_indices=[5],
        sparse_values=[1.0],
    )
    acorn_hits = index.search(
        SearchQuery(filters=selective_filters, top_k=5, retrieval_mode="acorn"),
        query_text_vec=query_vec,
        query_image_vec=query_vec,
        sparse_indices=[5],
        sparse_values=[1.0],
    )
    assert {h.listing.listing_id for h in fh_hits} == {"target-0", "target-1"}
    assert {h.listing.listing_id for h in acorn_hits} == {"target-0", "target-1"}
    assert all(0.0 <= h.view_scores.get("cosine", -1.0) <= 1.0 for h in fh_hits)

    # post_filter_5x overfetches 5*5=25 (>12 total points) and recovers targets
    pf5_hits = index.search(
        SearchQuery(filters=selective_filters, top_k=5, retrieval_mode="post_filter_5x"),
        query_text_vec=query_vec,
        query_image_vec=query_vec,
    )
    assert {h.listing.listing_id for h in pf5_hits} == {"target-0", "target-1"}

    # bm25_only filters + uses sparse lexical vector
    bm25_hits = index.search(
        SearchQuery(filters=selective_filters, top_k=5, retrieval_mode="bm25_only"),
        sparse_indices=[5],
        sparse_values=[1.0],
    )
    assert {h.listing.listing_id for h in bm25_hits} == {"target-0", "target-1"}


def test_auto_planner_routing() -> None:
    low_churn_idx = QdrantAdaptiveIndex(
        QdrantConfig(path=":memory:", collection_name="auto_low")
    )
    low_churn_idx.upsert(
        [_make_listing("a1", status=ListingStatus.ACTIVE)],
        [
            EncodedListing(
                listing_id="a1",
                primary_image_vec=_basis_vec(0),
                secondary_image_vec=_basis_vec(0),
                text_vec=_basis_vec(0),
            )
        ],
    )
    assert low_churn_idx.select_retrieval_mode(SearchQuery(filters={"city": "Austin"})) == (
        "filterable_hnsw"
    )
    assert (
        low_churn_idx.select_retrieval_mode(
            SearchQuery(filters={"city": "Austin", "category": "cameras"})
        )
        == "acorn"
    )

    high_churn_idx = QdrantAdaptiveIndex(
        QdrantConfig(path=":memory:", collection_name="auto_high")
    )
    high_churn_idx.upsert(
        [_make_listing("s1", status=ListingStatus.SOLD)],
        [
            EncodedListing(
                listing_id="s1",
                primary_image_vec=_basis_vec(0),
                secondary_image_vec=_basis_vec(0),
                text_vec=_basis_vec(0),
            )
        ],
    )
    assert high_churn_idx.select_retrieval_mode(SearchQuery(filters={"city": "Austin"})) == (
        "acorn"
    )


def test_sold_out_cascade_precision_and_c1_fallback() -> None:
    index = QdrantAdaptiveIndex(QdrantConfig(path=":memory:", collection_name="cascade_test"))
    index.ensure_collection()

    sold_vec = _basis_vec(0)
    near_vec = _basis_vec(0, noise_seed=1)
    far_vec = _basis_vec(20)

    listings = [
        _make_listing("sold-item", status=ListingStatus.SOLD),
        _make_listing("sold-same-prefix", status=ListingStatus.SOLD),
        _make_listing("active-exact-far", status=ListingStatus.ACTIVE),
        _make_listing("active-exact-near", status=ListingStatus.ACTIVE),
        _make_listing("active-c1-only", status=ListingStatus.ACTIVE),
        _make_listing("sold-c1-only", status=ListingStatus.SOLD),
    ]
    encoded = [
        EncodedListing(
            listing_id="sold-item",
            primary_image_vec=sold_vec,
            secondary_image_vec=sold_vec,
            text_vec=sold_vec,
            semantic_id=(4, 7, 1),
        ),
        EncodedListing(
            listing_id="sold-same-prefix",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(4, 7, 2),
        ),
        EncodedListing(
            listing_id="active-exact-far",
            primary_image_vec=far_vec,
            secondary_image_vec=far_vec,
            text_vec=far_vec,
            semantic_id=(4, 7, 3),
        ),
        EncodedListing(
            listing_id="active-exact-near",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(4, 7, 4),
        ),
        EncodedListing(
            listing_id="active-c1-only",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(9, 2, 1),
        ),
        EncodedListing(
            listing_id="sold-c1-only",
            primary_image_vec=sold_vec,
            secondary_image_vec=sold_vec,
            text_vec=sold_vec,
            semantic_id=(9, 5, 1),
        ),
    ]
    index.upsert(listings, encoded)

    cascade = SoldOutCascade(index)
    # Primary (c1, c2) match ranked by visual cosine distance, excluding sold items
    subs = cascade.find_substitutes("sold-item", top_k=5)
    assert [h.listing.listing_id for h in subs] == [
        "active-exact-near",
        "active-exact-far",
    ]
    assert all(h.listing.status == ListingStatus.ACTIVE for h in subs)

    # Fallback to (c1,) when no active listing shares (c1, c2) = (9, 5)
    fallback_subs = cascade.find_substitutes("sold-c1-only", top_k=5)
    assert [h.listing.listing_id for h in fallback_subs] == ["active-c1-only"]


def test_sold_out_cascade_backfills_and_visual_fallback() -> None:
    index = QdrantAdaptiveIndex(QdrantConfig(path=":memory:", collection_name="cascade_backfill"))
    index.ensure_collection()

    sold_vec = _basis_vec(0)
    near_vec = _basis_vec(0, noise_seed=2)

    listings = [
        _make_listing("sold-target", category="cameras", status=ListingStatus.SOLD),
        _make_listing("active-exact", category="cameras", status=ListingStatus.ACTIVE),
        _make_listing("active-c1-a", category="cameras", status=ListingStatus.ACTIVE),
        _make_listing("active-c1-b", category="cameras", status=ListingStatus.ACTIVE),
        _make_listing("sold-isolated", category="bikes", status=ListingStatus.SOLD),
        _make_listing("active-bike", category="bikes", status=ListingStatus.ACTIVE),
    ]
    encoded = [
        EncodedListing(
            listing_id="sold-target",
            primary_image_vec=sold_vec,
            secondary_image_vec=sold_vec,
            text_vec=sold_vec,
            semantic_id=(1, 1, 0),
        ),
        EncodedListing(
            listing_id="active-exact",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(1, 1, 1),
        ),
        EncodedListing(
            listing_id="active-c1-a",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(1, 2, 0),
        ),
        EncodedListing(
            listing_id="active-c1-b",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(1, 3, 0),
        ),
        EncodedListing(
            listing_id="sold-isolated",
            primary_image_vec=sold_vec,
            secondary_image_vec=sold_vec,
            text_vec=sold_vec,
            semantic_id=(7, 7, 0),
        ),
        EncodedListing(
            listing_id="active-bike",
            primary_image_vec=near_vec,
            secondary_image_vec=near_vec,
            text_vec=near_vec,
            semantic_id=(8, 8, 0),
        ),
    ]
    index.upsert(listings, encoded)

    cascade = SoldOutCascade(index)
    # (1, 1) has 1 hit -> backfills from (1,) to reach 3 hits
    backfilled = cascade.find_substitutes("sold-target", top_k=3)
    assert [h.listing.listing_id for h in backfilled][0] == "active-exact"
    assert set(h.listing.listing_id for h in backfilled) == {
        "active-exact",
        "active-c1-a",
        "active-c1-b",
    }
    assert [h.rank for h in backfilled] == [1, 2, 3]

    # (7, 7) and (7,) have 0 hits -> falls back to active same-category visual k-NN
    vis_fallback = cascade.find_substitutes("sold-isolated", top_k=2)
    assert [h.listing.listing_id for h in vis_fallback] == ["active-bike"]

"""Tests for canonical immutable contracts and configuration models."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from c2c_engine.config import EngineConfig
from c2c_engine.contracts import (
    BenchmarkReport,
    CanonicalListing,
    CompPricer,
    CompPricingResult,
    ConditionGrade,
    EncodedListing,
    HybridVectorIndex,
    ListingStatus,
    MarketplaceAdapter,
    MultiViewEncoder,
    SearchHit,
    SearchQuery,
    SemanticIDQuantizer,
)


def _sample_listing() -> CanonicalListing:
    return CanonicalListing(
        listing_id="item-001",
        source="sample_market",
        title="Vintage 35mm Camera",
        description="Clean body with 50mm lens",
        images=["img1.jpg", "img2.jpg"],
        asking_price=185.0,
        currency="USD",
        city="Austin",
        category="cameras",
        brand="Canon",
        condition=ConditionGrade.GOOD,
        status=ListingStatus.ACTIVE,
        facets={"mount": "FD"},
        created_at=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
    )


def test_enums_and_listing_immutability() -> None:
    assert ListingStatus.ACTIVE == "active"
    assert ListingStatus.SOLD == "sold"
    assert ListingStatus.RESERVED == "reserved"
    assert ConditionGrade.LIKE_NEW == "like_new"
    assert ConditionGrade.GOOD == "good"
    assert ConditionGrade.FAIR == "fair"
    assert ConditionGrade.NEEDS_REPAIR == "needs_repair"

    listing = _sample_listing()
    with pytest.raises(ValidationError):
        listing.asking_price = 200.0  # type: ignore[misc]


def test_encoded_query_hit_pricing_and_report_contracts() -> None:
    listing = _sample_listing()
    encoded = EncodedListing(
        listing_id=listing.listing_id,
        primary_image_vec=[0.1, 0.2],
        secondary_image_vec=[0.3, 0.4],
        text_vec=[0.5, 0.6],
        sparse_indices=[1, 4],
        sparse_values=[0.8, 0.2],
        semantic_id=(12, 45, 7),
    )
    assert encoded.semantic_id == (12, 45, 7)

    query = SearchQuery(text="canon 35mm", filters={"city": "Austin"}, retrieval_mode="acorn")
    assert query.top_k == 10
    assert query.retrieval_mode == "acorn"

    hit = SearchHit(listing=listing, score=0.92, rank=1, semantic_id=encoded.semantic_id)
    assert hit.score == pytest.approx(0.92)

    pricing = CompPricingResult(
        predicted_low=160.0,
        predicted_median=180.0,
        predicted_high=205.0,
        confidence_score=0.84,
        decision="AUTO_PRICE",
        requested_evidence=[],
        comp_ids=["item-001"],
        condition_delta_notes=["Matches good condition comps"],
    )
    assert pricing.decision == "AUTO_PRICE"

    report = BenchmarkReport(
        benchmark_name="smoke",
        total_queries=25,
        retrieval_mode="acorn",
        metrics={"recall@10": 0.96},
        latency_ms_p50=4.2,
        latency_ms_p95=8.9,
    )
    assert report.metrics["recall@10"] == pytest.approx(0.96)


def test_runtime_checkable_protocols() -> None:
    class _StubAdapter:
        @property
        def source_name(self) -> str:
            return "stub"

        def load_listings(self, path_or_uri: str) -> list[CanonicalListing]:
            return [_sample_listing()]

        def normalize(self, raw_record: dict[str, Any]) -> CanonicalListing:
            return _sample_listing()

    class _StubEncoder:
        def encode_listing(self, listing: CanonicalListing) -> EncodedListing:
            return EncodedListing(
                listing_id=listing.listing_id,
                primary_image_vec=[1.0],
                secondary_image_vec=[1.0],
                text_vec=[1.0],
            )

        def encode_batch(self, listings: Sequence[CanonicalListing]) -> list[EncodedListing]:
            return [self.encode_listing(item) for item in listings]

        def encode_text(self, text: str) -> list[float]:
            return [1.0]

        def encode_image(self, image_path: str) -> list[float]:
            return [1.0]

    class _StubQuantizer:
        def fit(self, vectors: Sequence[Sequence[float]]) -> None:
            return None

        def encode(self, vector: Sequence[float]) -> tuple[int, int, int]:
            return (0, 0, 0)

        def encode_batch(self, vectors: Sequence[Sequence[float]]) -> list[tuple[int, int, int]]:
            return [(0, 0, 0) for _ in vectors]

    class _StubIndex:
        def ensure_collection(self) -> None:
            return None

        def upsert(
            self,
            listings: Sequence[CanonicalListing],
            encoded: Sequence[EncodedListing],
        ) -> None:
            return None

        def search(
            self,
            query: SearchQuery,
            query_text_vec: list[float] | None = None,
            query_image_vec: list[float] | None = None,
            sparse_indices: list[int] | None = None,
            sparse_values: list[float] | None = None,
        ) -> list[SearchHit]:
            return []

    class _StubPricer:
        def price(
            self,
            target: CanonicalListing,
            comps: Sequence[SearchHit],
        ) -> CompPricingResult:
            return CompPricingResult(
                predicted_low=100.0,
                predicted_median=120.0,
                predicted_high=140.0,
                confidence_score=0.5,
                decision="ABSTAIN_REQUEST_EVIDENCE",
            )

    assert isinstance(_StubAdapter(), MarketplaceAdapter)
    assert isinstance(_StubEncoder(), MultiViewEncoder)
    assert isinstance(_StubQuantizer(), SemanticIDQuantizer)
    assert isinstance(_StubIndex(), HybridVectorIndex)
    assert isinstance(_StubPricer(), CompPricer)


def test_engine_config_defaults_and_yaml(tmp_path: Path) -> None:
    default_cfg = EngineConfig()
    assert default_cfg.qdrant.path == ":memory:"
    assert default_cfg.qdrant.full_scan_threshold == 10
    assert default_cfg.encoder.model_name == "google/siglip2-base-patch16-256"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "qdrant:\n  collection_name: custom_items\nencoder:\n  use_mock: true\n",
        encoding="utf-8",
    )
    loaded = EngineConfig.from_yaml(cfg_path)
    assert loaded.qdrant.collection_name == "custom_items"
    assert loaded.encoder.use_mock is True

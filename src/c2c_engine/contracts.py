"""Canonical immutable contracts and runtime-checkable protocols for c2c_engine."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ListingStatus(StrEnum):
    """Lifecycle status of a C2C marketplace listing."""

    ACTIVE = "active"
    SOLD = "sold"
    RESERVED = "reserved"


class ConditionGrade(StrEnum):
    """Normalized physical condition grade for a C2C item."""

    LIKE_NEW = "like_new"
    GOOD = "good"
    FAIR = "fair"
    NEEDS_REPAIR = "needs_repair"


class CanonicalListing(BaseModel):
    """Normalized representation of a listing from any C2C marketplace."""

    model_config = ConfigDict(frozen=True)

    listing_id: str
    source: str
    title: str
    description: str
    images: list[str] = Field(default_factory=list)
    asking_price: float = Field(ge=0.0)
    currency: str
    city: str
    category: str
    brand: str | None = None
    condition: ConditionGrade
    status: ListingStatus
    facets: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EncodedListing(BaseModel):
    """Multi-view dense, sparse, and semantic-ID representations of a listing."""

    model_config = ConfigDict(frozen=True)

    listing_id: str
    primary_image_vec: list[float]
    secondary_image_vec: list[float]
    text_vec: list[float]
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)
    semantic_id: tuple[int, int, int] | None = None


class SearchQuery(BaseModel):
    """Structured query for hybrid multi-view C2C retrieval."""

    model_config = ConfigDict(frozen=True)

    text: str | None = None
    image_path: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1)
    retrieval_mode: Literal[
        "auto",
        "plain_hnsw",
        "post_filter",
        "post_filter_5x",
        "bm25_only",
        "filterable_hnsw",
        "acorn",
    ] = "auto"


class SearchHit(BaseModel):
    """Single ranked retrieval result returned by a HybridVectorIndex."""

    model_config = ConfigDict(frozen=True)

    listing: CanonicalListing
    score: float
    rank: int = Field(default=1, ge=1)
    semantic_id: tuple[int, int, int] | None = None
    view_scores: dict[str, float] = Field(default_factory=dict)


class CompPricingResult(BaseModel):
    """Comparable-based price estimate with abstention decision and rationale."""

    model_config = ConfigDict(frozen=True)

    predicted_low: float = Field(ge=0.0)
    predicted_median: float = Field(ge=0.0)
    predicted_high: float = Field(ge=0.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    decision: Literal[
        "AUTO_PRICE",
        "ABSTAIN_REQUEST_EVIDENCE",
        "ABSTAIN_HUMAN_QA",
    ]
    requested_evidence: list[str] = Field(default_factory=list)
    comp_ids: list[str] = Field(default_factory=list)
    condition_delta_notes: list[str] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    """Summary metrics and latency measurements for an evaluation run."""

    model_config = ConfigDict(frozen=True)

    benchmark_name: str
    total_queries: int = Field(ge=0)
    retrieval_mode: str
    metrics: dict[str, float] = Field(default_factory=dict)
    latency_ms_p50: float = Field(default=0.0, ge=0.0)
    latency_ms_p95: float = Field(default=0.0, ge=0.0)
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@runtime_checkable
class MarketplaceAdapter(Protocol):
    """Protocol for normalizing marketplace-specific records into CanonicalListing."""

    @property
    def source_name(self) -> str: ...

    def load_listings(self, path_or_uri: str) -> list[CanonicalListing]: ...

    def normalize(self, raw_record: dict[str, Any]) -> CanonicalListing: ...


@runtime_checkable
class MultiViewEncoder(Protocol):
    """Protocol for encoding listings and queries into multi-view vectors."""

    def encode_listing(self, listing: CanonicalListing) -> EncodedListing: ...

    def encode_batch(self, listings: Sequence[CanonicalListing]) -> list[EncodedListing]: ...

    def encode_text(self, text: str) -> list[float]: ...

    def encode_image(self, image_path: str) -> list[float]: ...


@runtime_checkable
class SemanticIDQuantizer(Protocol):
    """Protocol for 3-level residual quantization into discrete semantic IDs."""

    def fit(self, vectors: Sequence[Sequence[float]]) -> None: ...

    def encode(self, vector: Sequence[float]) -> tuple[int, int, int]: ...

    def encode_batch(self, vectors: Sequence[Sequence[float]]) -> list[tuple[int, int, int]]: ...


@runtime_checkable
class HybridVectorIndex(Protocol):
    """Protocol for Qdrant-backed hybrid vector indexing and retrieval."""

    def ensure_collection(self) -> None: ...

    def upsert(
        self,
        listings: Sequence[CanonicalListing],
        encoded: Sequence[EncodedListing],
    ) -> None: ...

    def search(
        self,
        query: SearchQuery,
        query_text_vec: list[float] | None = None,
        query_image_vec: list[float] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> list[SearchHit]: ...


@runtime_checkable
class CompPricer(Protocol):
    """Protocol for comparable-based pricing and abstention decisions."""

    def price(
        self,
        target: CanonicalListing,
        comps: Sequence[SearchHit],
    ) -> CompPricingResult: ...

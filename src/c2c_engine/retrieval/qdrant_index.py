"""Qdrant adaptive hybrid vector index with ACORN-1 pre-filtering and SoldOutCascade."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from qdrant_client import QdrantClient, models

from c2c_engine.config import QdrantConfig
from c2c_engine.contracts import (
    CanonicalListing,
    EncodedListing,
    ListingStatus,
    SearchHit,
    SearchQuery,
)

RetrievalMode = Literal[
    "plain_hnsw",
    "post_filter",
    "post_filter_5x",
    "bm25_only",
    "filterable_hnsw",
    "acorn",
]

_PAYLOAD_INDEX_SCHEMA: dict[str, models.PayloadSchemaType] = {
    "city": models.PayloadSchemaType.KEYWORD,
    "category": models.PayloadSchemaType.KEYWORD,
    "brand": models.PayloadSchemaType.KEYWORD,
    "condition": models.PayloadSchemaType.KEYWORD,
    "status": models.PayloadSchemaType.KEYWORD,
    "asking_price": models.PayloadSchemaType.FLOAT,
    "sem_c1": models.PayloadSchemaType.INTEGER,
    "sem_c2": models.PayloadSchemaType.INTEGER,
    "sem_c3": models.PayloadSchemaType.INTEGER,
}


def listing_point_id(listing_id: str) -> str:
    """Deterministically map an arbitrary listing_id string to a Qdrant UUID string."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, listing_id))


def _normalize_filter_value(value: Any) -> Any:
    if isinstance(value, StrEnum):
        return value.value
    return value


def _build_qdrant_filter(filters: dict[str, Any]) -> models.Filter | None:
    """Convert a filter dictionary into a Qdrant Filter."""
    if not filters:
        return None

    must_conditions: list[models.Condition] = []
    for key, raw_val in filters.items():
        if raw_val is None:
            continue
        val = _normalize_filter_value(raw_val)
        if isinstance(val, dict):
            must_conditions.append(
                models.FieldCondition(
                    key=key,
                    range=models.Range(
                        gte=val.get("gte"),
                        lte=val.get("lte"),
                        gt=val.get("gt"),
                        lt=val.get("lt"),
                    ),
                )
            )
        elif isinstance(val, (list, tuple, set)):
            normalized = [_normalize_filter_value(item) for item in val]
            must_conditions.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchAny(any=normalized),
                )
            )
        else:
            must_conditions.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchValue(value=val),
                )
            )

    if not must_conditions:
        return None
    return models.Filter(must=must_conditions)


def _matches_filters(
    payload: dict[str, Any],
    filters: dict[str, Any],
) -> bool:
    """Evaluate filter predicates in Python for post_filter mode."""
    for key, raw_val in filters.items():
        if raw_val is None:
            continue
        actual = payload.get(key)
        val = _normalize_filter_value(raw_val)
        if isinstance(val, dict):
            if actual is None:
                return False
            num = float(actual)
            if "gte" in val and val["gte"] is not None and num < float(val["gte"]):
                return False
            if "lte" in val and val["lte"] is not None and num > float(val["lte"]):
                return False
            if "gt" in val and val["gt"] is not None and num <= float(val["gt"]):
                return False
            if "lt" in val and val["lt"] is not None and num >= float(val["lt"]):
                return False
        elif isinstance(val, (list, tuple, set)):
            normalized = {_normalize_filter_value(item) for item in val}
            if actual not in normalized:
                return False
        else:
            if actual != val:
                return False
    return True


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, sim))


def _point_to_hit(
    point: models.ScoredPoint,
    rank: int,
    *,
    cosine_sim: float | None = None,
) -> SearchHit:
    """Convert a Qdrant ScoredPoint into a canonical SearchHit."""
    payload = point.payload or {}
    listing = CanonicalListing.model_validate(payload["listing"])
    c1 = payload.get("sem_c1")
    c2 = payload.get("sem_c2")
    c3 = payload.get("sem_c3")
    sem_id: tuple[int, int, int] | None = None
    if c1 is not None and c2 is not None and c3 is not None:
        sem_id = (int(c1), int(c2), int(c3))
    score = float(point.score)
    view_scores: dict[str, float] = {"score": score}
    if cosine_sim is not None:
        view_scores["cosine"] = cosine_sim
    return SearchHit(
        listing=listing,
        score=score,
        rank=rank,
        semantic_id=sem_id,
        view_scores=view_scores,
    )


class QdrantAdaptiveIndex:
    """Qdrant-backed multi-view hybrid index with ACORN-1 and adaptive query planning."""

    def __init__(
        self,
        config: QdrantConfig | None = None,
        *,
        client: QdrantClient | None = None,
        sold_churn_threshold: float = 0.3,
    ) -> None:
        self._config = config or QdrantConfig()
        self._collection_name = self._config.collection_name
        self._sold_churn_threshold = sold_churn_threshold

        if client is not None:
            self._client = client
        elif self._config.url is not None:
            self._client = QdrantClient(url=self._config.url)
        else:
            self._client = QdrantClient(path=self._config.path or ":memory:")

        self._total_upserted = 0
        self._sold_upserted = 0
        self._collection_ready = False

    @property
    def client(self) -> QdrantClient:
        """Underlying QdrantClient instance."""
        return self._client

    @property
    def collection_name(self) -> str:
        """Configured Qdrant collection name."""
        return self._collection_name

    @property
    def sold_churn_ratio(self) -> float:
        """Fraction of upserted listings currently marked as sold."""
        if self._total_upserted == 0:
            return 0.0
        return self._sold_upserted / self._total_upserted

    def ensure_collection(self) -> None:
        """Create collection with named dense/sparse vectors and payload indexes."""
        if not self._client.collection_exists(self._collection_name):
            dim = self._config.vector_dim
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    "primary_img": models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    ),
                    "secondary_img": models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    ),
                    "text": models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    "lexical": models.SparseVectorParams(),
                },
                hnsw_config=models.HnswConfigDiff(
                    full_scan_threshold=self._config.full_scan_threshold
                ),
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=self._config.indexing_threshold
                ),
            )

        for field_name, schema_type in _PAYLOAD_INDEX_SCHEMA.items():
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )
        self._collection_ready = True

    def upsert(
        self,
        listings: Sequence[CanonicalListing],
        encoded: Sequence[EncodedListing],
    ) -> None:
        """Upsert listings and their multi-view vectors into Qdrant."""
        if len(listings) != len(encoded):
            raise ValueError(
                f"listings ({len(listings)}) and encoded ({len(encoded)}) lengths must match."
            )
        if not listings:
            return

        if not self._collection_ready:
            self.ensure_collection()

        points: list[models.PointStruct] = []
        for listing, enc in zip(listings, encoded, strict=True):
            vectors: dict[str, Any] = {
                "primary_img": list(enc.primary_image_vec),
                "secondary_img": list(enc.secondary_image_vec),
                "text": list(enc.text_vec),
            }
            if enc.sparse_indices and enc.sparse_values:
                vectors["lexical"] = models.SparseVector(
                    indices=list(enc.sparse_indices),
                    values=list(enc.sparse_values),
                )

            sem_id = enc.semantic_id
            payload: dict[str, Any] = {
                "listing_id": listing.listing_id,
                "city": listing.city,
                "category": listing.category,
                "brand": listing.brand,
                "condition": str(listing.condition),
                "status": str(listing.status),
                "asking_price": float(listing.asking_price),
                "sem_c1": sem_id[0] if sem_id is not None else None,
                "sem_c2": sem_id[1] if sem_id is not None else None,
                "sem_c3": sem_id[2] if sem_id is not None else None,
                "listing": listing.model_dump(mode="json"),
            }
            points.append(
                models.PointStruct(
                    id=listing_point_id(listing.listing_id),
                    vector=vectors,
                    payload=payload,
                )
            )
            self._total_upserted += 1
            if listing.status == ListingStatus.SOLD:
                self._sold_upserted += 1

        self._client.upsert(collection_name=self._collection_name, points=points)

    def select_retrieval_mode(self, query: SearchQuery) -> RetrievalMode:
        """Choose retrieval mode based on filter cardinality and sold-churn ratio."""
        if query.retrieval_mode != "auto":
            return query.retrieval_mode

        active_filters = {k: v for k, v in query.filters.items() if v is not None}
        if len(active_filters) >= 2 or self.sold_churn_ratio >= self._sold_churn_threshold:
            return "acorn"
        return "filterable_hnsw"

    def search(
        self,
        query: SearchQuery,
        query_text_vec: list[float] | None = None,
        query_image_vec: list[float] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> list[SearchHit]:
        """Execute hybrid or single-view retrieval using the selected Qdrant mode."""
        if not self._collection_ready:
            self.ensure_collection()

        mode = self.select_retrieval_mode(query)
        qdrant_filter = _build_qdrant_filter(query.filters)

        if mode in {"post_filter", "post_filter_5x"}:
            overfetch = 5 if mode == "post_filter_5x" else 1
            return self._run_post_filter(
                query=query,
                query_text_vec=query_text_vec,
                query_image_vec=query_image_vec,
                overfetch_multiplier=overfetch,
            )
        if mode == "bm25_only":
            return self._run_bm25_only(
                query=query,
                qdrant_filter=qdrant_filter,
                sparse_indices=sparse_indices,
                sparse_values=sparse_values,
            )
        if mode == "plain_hnsw":
            return self._run_plain_hnsw(
                query=query,
                qdrant_filter=qdrant_filter,
                query_text_vec=query_text_vec,
                query_image_vec=query_image_vec,
            )

        use_acorn = mode == "acorn"
        return self._run_hybrid_rrf(
            query=query,
            qdrant_filter=qdrant_filter,
            query_text_vec=query_text_vec,
            query_image_vec=query_image_vec,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
            use_acorn=use_acorn,
        )

    def _run_post_filter(
        self,
        *,
        query: SearchQuery,
        query_text_vec: list[float] | None,
        query_image_vec: list[float] | None,
        overfetch_multiplier: int = 1,
    ) -> list[SearchHit]:
        vec, using = self._pick_single_vector(query_text_vec, query_image_vec)
        if vec is None or using is None:
            return []

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=vec,
            using=using,
            limit=query.top_k * max(1, overfetch_multiplier),
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            if _matches_filters(payload, query.filters):
                hits.append(_point_to_hit(point, rank=len(hits) + 1))
                if len(hits) >= query.top_k:
                    break
        return hits

    def _run_bm25_only(
        self,
        *,
        query: SearchQuery,
        qdrant_filter: models.Filter | None,
        sparse_indices: list[int] | None,
        sparse_values: list[float] | None,
    ) -> list[SearchHit]:
        if not sparse_indices or not sparse_values:
            return []

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=models.SparseVector(
                indices=sparse_indices,
                values=sparse_values,
            ),
            using="lexical",
            query_filter=qdrant_filter,
            limit=query.top_k,
            with_payload=True,
        )
        return [
            _point_to_hit(point, rank=idx)
            for idx, point in enumerate(response.points, start=1)
        ]

    def _run_plain_hnsw(
        self,
        *,
        query: SearchQuery,
        qdrant_filter: models.Filter | None,
        query_text_vec: list[float] | None,
        query_image_vec: list[float] | None,
    ) -> list[SearchHit]:
        vec, using = self._pick_single_vector(query_text_vec, query_image_vec)
        if vec is None or using is None:
            return []

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=vec,
            using=using,
            query_filter=qdrant_filter,
            limit=query.top_k,
            with_payload=True,
        )
        return [
            _point_to_hit(point, rank=idx)
            for idx, point in enumerate(response.points, start=1)
        ]

    def _run_hybrid_rrf(
        self,
        *,
        query: SearchQuery,
        qdrant_filter: models.Filter | None,
        query_text_vec: list[float] | None,
        query_image_vec: list[float] | None,
        sparse_indices: list[int] | None,
        sparse_values: list[float] | None,
        use_acorn: bool,
    ) -> list[SearchHit]:
        prefetch_limit = max(query.top_k * 3, 20)
        prefetches: list[models.Prefetch] = []

        if query_image_vec is not None:
            prefetches.append(
                models.Prefetch(
                    query=query_image_vec,
                    using="primary_img",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                )
            )
            prefetches.append(
                models.Prefetch(
                    query=query_image_vec,
                    using="secondary_img",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                )
            )
        if query_text_vec is not None:
            prefetches.append(
                models.Prefetch(
                    query=query_text_vec,
                    using="text",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                )
            )
        if sparse_indices and sparse_values:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                    using="lexical",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                )
            )

        if not prefetches:
            return []

        search_params: models.SearchParams | None = None
        if use_acorn:
            search_params = models.SearchParams(
                acorn=models.AcornSearchParams(
                    enable=True,
                    max_selectivity=self._config.acorn_max_selectivity,
                )
            )

        response = self._client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=qdrant_filter,
            search_params=search_params,
            limit=query.top_k,
            with_payload=True,
            with_vectors=True,
        )
        hits: list[SearchHit] = []
        for idx, point in enumerate(response.points, start=1):
            cos_sim = self._compute_point_cosine(
                point.vector,
                query_text_vec=query_text_vec,
                query_image_vec=query_image_vec,
            )
            hits.append(_point_to_hit(point, rank=idx, cosine_sim=cos_sim))
        return hits

    @staticmethod
    def _compute_point_cosine(
        point_vector: Any,
        *,
        query_text_vec: list[float] | None,
        query_image_vec: list[float] | None,
    ) -> float | None:
        if not isinstance(point_vector, dict):
            return None
        sims: list[float] = []
        if query_text_vec is not None:
            pt_text = point_vector.get("text")
            if isinstance(pt_text, list) and pt_text:
                sims.append(_cosine_similarity(query_text_vec, pt_text))
        if query_image_vec is not None:
            pt_img = point_vector.get("primary_img")
            if isinstance(pt_img, list) and pt_img:
                sims.append(_cosine_similarity(query_image_vec, pt_img))
        if not sims:
            return None
        return max(0.0, min(1.0, sum(sims) / len(sims)))

    @staticmethod
    def _pick_single_vector(
        query_text_vec: list[float] | None,
        query_image_vec: list[float] | None,
    ) -> tuple[list[float] | None, str | None]:
        if query_text_vec is not None:
            return query_text_vec, "text"
        if query_image_vec is not None:
            return query_image_vec, "primary_img"
        return None, None


class SoldOutCascade:
    """Retrieve live active substitutes for a sold listing via Semantic ID prefix cascade."""

    def __init__(self, index: QdrantAdaptiveIndex) -> None:
        self._index = index

    def find_substitutes(self, sold_listing_id: str, top_k: int = 5) -> list[SearchHit]:
        """Find active listings sharing (c1, c2) prefix, falling back to (c1,) if empty."""
        point_id = listing_point_id(sold_listing_id)
        lookup = self._index.client.query_points(
            collection_name=self._index.collection_name,
            query_filter=models.Filter(
                must=[models.HasIdCondition(has_id=[point_id])]
            ),
            limit=1,
            with_payload=True,
            with_vectors=True,
        )
        if not lookup.points:
            return []

        source_point = lookup.points[0]
        payload = source_point.payload or {}
        c1 = payload.get("sem_c1")
        c2 = payload.get("sem_c2")
        if c1 is None:
            return []

        vec_map = source_point.vector
        if not isinstance(vec_map, dict):
            return []
        raw_primary = vec_map.get("primary_img")
        if not isinstance(raw_primary, list):
            return []
        primary_vec = [float(x) for x in raw_primary if isinstance(x, (int, float))]

        raw_category = payload.get("category")
        category = raw_category if isinstance(raw_category, str) and raw_category else None

        # Try tightest prefix (c1, c2) first, then backfill from (c1,) up to top_k
        collected: list[SearchHit] = []
        seen_ids: set[str] = set()

        if c2 is not None:
            prefix_hits = self._query_prefix(
                sold_point_id=point_id,
                primary_vec=primary_vec,
                c1=int(c1),
                c2=int(c2),
                category=category,
                top_k=top_k,
            )
            for hit in prefix_hits:
                if hit.listing.listing_id not in seen_ids:
                    seen_ids.add(hit.listing.listing_id)
                    collected.append(hit)

        if len(collected) < top_k:
            coarse_hits = self._query_prefix(
                sold_point_id=point_id,
                primary_vec=primary_vec,
                c1=int(c1),
                c2=None,
                category=category,
                top_k=top_k + len(seen_ids),
            )
            for hit in coarse_hits:
                if hit.listing.listing_id not in seen_ids:
                    seen_ids.add(hit.listing.listing_id)
                    collected.append(hit)
                    if len(collected) >= top_k:
                        break

        # If still empty after (c1,), fall back to active visual k-NN (same category first)
        if not collected:
            if category is not None:
                collected = self._query_visual_fallback(
                    sold_point_id=point_id,
                    primary_vec=primary_vec,
                    category=category,
                    top_k=top_k,
                )
            if not collected:
                collected = self._query_visual_fallback(
                    sold_point_id=point_id,
                    primary_vec=primary_vec,
                    category=None,
                    top_k=top_k,
                )

        return [
            hit.model_copy(update={"rank": idx})
            for idx, hit in enumerate(collected[:top_k], start=1)
        ]

    def _query_visual_fallback(
        self,
        *,
        sold_point_id: str,
        primary_vec: list[float],
        category: str | None,
        top_k: int,
    ) -> list[SearchHit]:
        must: list[models.Condition] = [
            models.FieldCondition(
                key="status",
                match=models.MatchValue(value=ListingStatus.ACTIVE.value),
            )
        ]
        if category is not None:
            must.append(
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            )
        fallback_filter = models.Filter(
            must=must,
            must_not=[models.HasIdCondition(has_id=[sold_point_id])],
        )
        response = self._index.client.query_points(
            collection_name=self._index.collection_name,
            query=primary_vec,
            using="primary_img",
            query_filter=fallback_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            _point_to_hit(point, rank=idx)
            for idx, point in enumerate(response.points, start=1)
        ]

    def _query_prefix(
        self,
        *,
        sold_point_id: str,
        primary_vec: list[float],
        c1: int,
        c2: int | None,
        category: str | None = None,
        top_k: int,
    ) -> list[SearchHit]:
        must: list[models.Condition] = [
            models.FieldCondition(
                key="status",
                match=models.MatchValue(value=ListingStatus.ACTIVE.value),
            ),
            models.FieldCondition(
                key="sem_c1",
                match=models.MatchValue(value=c1),
            ),
        ]
        if c2 is not None:
            must.append(
                models.FieldCondition(
                    key="sem_c2",
                    match=models.MatchValue(value=c2),
                )
            )
        if category is not None:
            must.append(
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            )

        prefix_filter = models.Filter(
            must=must,
            must_not=[models.HasIdCondition(has_id=[sold_point_id])],
        )
        response = self._index.client.query_points(
            collection_name=self._index.collection_name,
            query=primary_vec,
            using="primary_img",
            query_filter=prefix_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            _point_to_hit(point, rank=idx)
            for idx, point in enumerate(response.points, start=1)
        ]

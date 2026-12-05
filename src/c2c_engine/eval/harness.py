"""Automated 3-suite evaluation harness for retrieval, substitution, and pricing."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from c2c_engine.config import QdrantConfig
from c2c_engine.contracts import (
    BenchmarkReport,
    CanonicalListing,
    EncodedListing,
    ListingStatus,
    MultiViewEncoder,
    SearchHit,
    SearchQuery,
)
from c2c_engine.pricing.llp_pricer import LLPCompPricer
from c2c_engine.quantizer.rqvae import RQVAEQuantizer, fuse_multiview_vectors
from c2c_engine.retrieval.qdrant_index import (
    QdrantAdaptiveIndex,
    RetrievalMode,
    SoldOutCascade,
)

SUITE_A_MODES: tuple[RetrievalMode, ...] = (
    "post_filter",
    "post_filter_5x",
    "bm25_only",
    "plain_hnsw",
    "filterable_hnsw",
    "acorn",
)

RISK_COVERAGE_LEVELS: tuple[float, ...] = (1.0, 0.85, 0.70, 0.55, 0.40)


class EvalQuery(BaseModel):
    """Ground-truth query specification for Suite A retrieval benchmarking."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    text: str | None = None
    image_path: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=1)
    relevant_ids: list[str] = Field(default_factory=list)


class SuiteARow(BaseModel):
    """Metrics for one retrieval mode in Suite A."""

    model_config = ConfigDict(frozen=True)

    retrieval_mode: str
    recall_at_5: float
    mrr_at_5: float
    zero_result_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_queries: int


class SuiteBMethodMetrics(BaseModel):
    """Metrics for one substitution method in Suite B."""

    model_config = ConfigDict(frozen=True)

    method: str
    category_at_5: float
    brand_tier_match_at_5: float
    zero_result_rate: float
    num_queries: int


class RiskCoveragePoint(BaseModel):
    """Single point on the pricing Risk-Coverage curve."""

    model_config = ConfigDict(frozen=True)

    coverage: float
    num_priced: int
    error_rate: float
    mean_rel_error: float = 0.0
    within_20_error_rate: float
    mae: float


class PricingBaselineRow(BaseModel):
    """Side-by-side pricing baseline metrics for Suite C."""

    model_config = ConfigDict(frozen=True)

    method: str
    mae: float
    mean_rel_error: float
    within_20_accuracy: float
    empirical_coverage: float | None = None


class SuiteCMetrics(BaseModel):
    """Pricing and conformal calibration metrics for Suite C."""

    model_config = ConfigDict(frozen=True)

    mae: float
    within_20_accuracy: float
    empirical_coverage: float
    q_hat: float | None = None
    num_calibration: int
    num_test: int
    decision_counts: dict[str, int] = Field(default_factory=dict)
    risk_coverage_curve: list[RiskCoveragePoint] = Field(default_factory=list)
    baselines: list[PricingBaselineRow] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    """Combined 3-suite evaluation result with BenchmarkReports."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    num_listings: int
    suite_a: list[SuiteARow]
    suite_b: list[SuiteBMethodMetrics]
    suite_c: SuiteCMetrics
    reports: list[BenchmarkReport] = Field(default_factory=list)


def load_eval_queries(path: Path | str) -> list[EvalQuery]:
    """Load ground-truth EvalQuery records from a JSONL file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Queries file not found: {target}")
    queries: list[EvalQuery] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            queries.append(EvalQuery.model_validate_json(stripped))
    return queries


def auto_generate_queries(
    listings: Sequence[CanonicalListing],
    *,
    max_queries: int = 30,
    top_k: int = 5,
) -> list[EvalQuery]:
    """Synthesize compound-filter ground-truth queries from any ingested listing set."""
    active = [item for item in listings if item.status == ListingStatus.ACTIVE]
    if not active:
        active = list(listings)
    if not active:
        return []

    buckets: dict[tuple[str, str, str | None], list[CanonicalListing]] = defaultdict(list)
    for item in active:
        buckets[(item.category, item.city, item.brand)].append(item)

    sorted_groups = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    queries: list[EvalQuery] = []
    for idx, ((category, city, brand), group) in enumerate(sorted_groups):
        if len(queries) >= max_queries:
            break
        prices = sorted(x.asking_price for x in group if x.asking_price > 0.0)
        max_price = float(np.percentile(prices, 75)) * 1.1 if prices else 1e9
        filters: dict[str, Any] = {
            "category": category,
            "city": city,
            "status": ListingStatus.ACTIVE.value,
            "asking_price": {"lte": round(max_price, 2)},
        }
        if brand:
            filters["brand"] = brand

        relevant_ids = [x.listing_id for x in group if x.asking_price <= max_price]
        if not relevant_ids:
            continue

        anchor = group[0]
        # Avoid verbatim self-retrieval leakage when peer items exist in the group
        if len(relevant_ids) >= 2 and anchor.listing_id in relevant_ids:
            eval_relevant_ids = [lid for lid in relevant_ids if lid != anchor.listing_id]
            query_text = f"{brand or ''} {category} {city}".strip()
        else:
            eval_relevant_ids = relevant_ids
            query_text = f"{brand or ''} {category} {anchor.title} {city}".strip()

        queries.append(
            EvalQuery(
                query_id=f"auto_q_{idx + 1:03d}",
                text=query_text,
                image_path=anchor.images[0] if anchor.images else None,
                filters=filters,
                top_k=top_k,
                relevant_ids=eval_relevant_ids,
            )
        )
    return queries


def _encode_query_views(
    encoder: MultiViewEncoder,
    query: EvalQuery,
) -> tuple[list[float] | None, list[float] | None, list[int] | None, list[float] | None]:
    text_vec = encoder.encode_text(query.text) if query.text else None
    image_vec = encoder.encode_image(query.image_path) if query.image_path else None

    sparse_indices: list[int] | None = None
    sparse_values: list[float] | None = None
    sparse_enc = getattr(encoder, "sparse_encoder", None)
    if query.text and sparse_enc is not None:
        sp_idx, sp_val = sparse_enc.encode(query.text)
        if sp_idx and sp_val:
            sparse_indices = sp_idx
            sparse_values = sp_val
    return text_vec, image_vec, sparse_indices, sparse_values


def _clone_encoded_with_semantic_ids(
    listings: Sequence[CanonicalListing],
    encoded: Sequence[EncodedListing],
    quantizer: RQVAEQuantizer,
) -> list[EncodedListing]:
    if not encoded:
        return []
    fused = [
        fuse_multiview_vectors(e.primary_image_vec, e.secondary_image_vec, e.text_vec)
        for e in encoded
    ]
    if not quantizer.is_fitted:
        quantizer.fit(fused)
    sem_ids = quantizer.encode_batch(fused)
    updated: list[EncodedListing] = []
    for enc, sid in zip(encoded, sem_ids, strict=True):
        updated.append(enc.model_copy(update={"semantic_id": sid}))
    quantizer.build_prefix_index(
        [(item.listing_id, sid) for item, sid in zip(listings, sem_ids, strict=True)]
    )
    return updated


class EvaluationHarness:
    """Runs Suite A (Retrieval), Suite B (Substitution), and Suite C (Pricing) benchmarks."""

    def __init__(
        self,
        *,
        qdrant_config: QdrantConfig | None = None,
        alpha: float = 0.15,
    ) -> None:
        self._qdrant_config = qdrant_config or QdrantConfig(path=":memory:")
        self._alpha = alpha

    def run_all(
        self,
        *,
        source_name: str,
        listings: Sequence[CanonicalListing],
        encoder: MultiViewEncoder,
        quantizer: RQVAEQuantizer,
        index: QdrantAdaptiveIndex | None = None,
        encoded_listings: Sequence[EncodedListing] | None = None,
        queries: Sequence[EvalQuery] | None = None,
    ) -> EvaluationResult:
        """Execute all 3 benchmark suites and return structured results."""
        if not listings:
            raise ValueError("Cannot run evaluation on empty listings.")

        raw_encoded = (
            list(encoded_listings)
            if encoded_listings is not None
            else encoder.encode_batch(listings)
        )
        if any(e.semantic_id is None for e in raw_encoded) or not quantizer.is_fitted:
            encoded = _clone_encoded_with_semantic_ids(listings, raw_encoded, quantizer)
        else:
            encoded = raw_encoded

        active_index = index
        if active_index is None:
            active_index = QdrantAdaptiveIndex(
                self._qdrant_config.model_copy(
                    update={"collection_name": f"eval_{source_name}_main"}
                )
            )
            active_index.ensure_collection()
            active_index.upsert(listings, encoded)

        eval_queries = list(queries) if queries is not None else auto_generate_queries(listings)
        if not eval_queries:
            eval_queries = auto_generate_queries(listings)

        suite_a_rows = self.run_suite_a(
            index=active_index,
            encoder=encoder,
            queries=eval_queries,
        )
        suite_b_rows = self.run_suite_b(
            source_name=source_name,
            listings=listings,
            encoded=encoded,
        )
        suite_c_metrics = self.run_suite_c(
            listings=listings,
            index=active_index,
            encoder=encoder,
            quantizer=quantizer,
        )

        reports = [
            BenchmarkReport(
                benchmark_name=f"{source_name}_suite_a_{row.retrieval_mode}",
                total_queries=row.total_queries,
                retrieval_mode=row.retrieval_mode,
                metrics={
                    "recall_at_5": row.recall_at_5,
                    "mrr_at_5": row.mrr_at_5,
                    "zero_result_rate": row.zero_result_rate,
                },
                latency_ms_p50=row.p50_latency_ms,
                latency_ms_p95=row.p95_latency_ms,
            )
            for row in suite_a_rows
        ]

        return EvaluationResult(
            source_name=source_name,
            num_listings=len(listings),
            suite_a=suite_a_rows,
            suite_b=suite_b_rows,
            suite_c=suite_c_metrics,
            reports=reports,
        )

    def run_suite_a(
        self,
        *,
        index: QdrantAdaptiveIndex,
        encoder: MultiViewEncoder,
        queries: Sequence[EvalQuery],
    ) -> list[SuiteARow]:
        """Suite A: Compare post_filter vs plain_hnsw vs filterable_hnsw vs acorn."""
        if not queries:
            return [
                SuiteARow(
                    retrieval_mode=mode,
                    recall_at_5=0.0,
                    mrr_at_5=0.0,
                    zero_result_rate=1.0,
                    p50_latency_ms=0.0,
                    p95_latency_ms=0.0,
                    total_queries=0,
                )
                for mode in SUITE_A_MODES
            ]

        encoded_queries = [_encode_query_views(encoder, q) for q in queries]
        rows: list[SuiteARow] = []

        for mode in SUITE_A_MODES:
            recalls: list[float] = []
            mrrs: list[float] = []
            zeros = 0
            latencies_ms: list[float] = []

            for query, (t_vec, i_vec, sp_idx, sp_val) in zip(queries, encoded_queries, strict=True):
                search_q = SearchQuery(
                    text=query.text,
                    image_path=query.image_path,
                    filters=query.filters,
                    top_k=5,
                    retrieval_mode=mode,
                )
                start = time.perf_counter()
                hits = index.search(
                    search_q,
                    query_text_vec=t_vec,
                    query_image_vec=i_vec,
                    sparse_indices=sp_idx,
                    sparse_values=sp_val,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                latencies_ms.append(elapsed_ms)

                if not hits:
                    zeros += 1

                relevant_set = set(query.relevant_ids)
                hit_ids = [h.listing.listing_id for h in hits[:5]]
                denom = min(5, len(relevant_set))
                if denom > 0:
                    recalls.append(len(set(hit_ids) & relevant_set) / denom)
                else:
                    recalls.append(0.0)

                rr = 0.0
                for rank_idx, hid in enumerate(hit_ids, start=1):
                    if hid in relevant_set:
                        rr = 1.0 / rank_idx
                        break
                mrrs.append(rr)

            lat_arr = np.asarray(latencies_ms, dtype=np.float64)
            rows.append(
                SuiteARow(
                    retrieval_mode=mode,
                    recall_at_5=round(float(np.mean(recalls)), 4),
                    mrr_at_5=round(float(np.mean(mrrs)), 4),
                    zero_result_rate=round(zeros / len(queries), 4),
                    p50_latency_ms=round(float(np.percentile(lat_arr, 50)), 3),
                    p95_latency_ms=round(float(np.percentile(lat_arr, 95)), 3),
                    total_queries=len(queries),
                )
            )
        return rows

    def run_suite_b(
        self,
        *,
        source_name: str,
        listings: Sequence[CanonicalListing],
        encoded: Sequence[EncodedListing],
    ) -> list[SuiteBMethodMetrics]:
        """Suite B: Mask 20% active items as sold; compare SoldOutCascade vs raw visual k-NN."""
        active_indices = [
            idx for idx, item in enumerate(listings) if item.status == ListingStatus.ACTIVE
        ]
        if len(active_indices) < 2:
            return [
                SuiteBMethodMetrics(
                    method="rqvae_sold_out_cascade",
                    category_at_5=0.0,
                    brand_tier_match_at_5=0.0,
                    zero_result_rate=1.0,
                    num_queries=0,
                ),
                SuiteBMethodMetrics(
                    method="same_category_visual_knn",
                    category_at_5=0.0,
                    brand_tier_match_at_5=0.0,
                    zero_result_rate=1.0,
                    num_queries=0,
                ),
                SuiteBMethodMetrics(
                    method="raw_visual_knn",
                    category_at_5=0.0,
                    brand_tier_match_at_5=0.0,
                    zero_result_rate=1.0,
                    num_queries=0,
                ),
            ]

        masked_set = {idx for pos, idx in enumerate(active_indices) if pos % 5 == 0}
        masked_listings: list[CanonicalListing] = []
        for idx, item in enumerate(listings):
            if idx in masked_set:
                masked_listings.append(item.model_copy(update={"status": ListingStatus.SOLD}))
            else:
                masked_listings.append(item)

        eval_index = QdrantAdaptiveIndex(
            QdrantConfig(
                path=":memory:",
                collection_name=f"eval_{source_name}_suite_b",
                vector_dim=self._qdrant_config.vector_dim,
                full_scan_threshold=self._qdrant_config.full_scan_threshold,
                indexing_threshold=self._qdrant_config.indexing_threshold,
            )
        )
        eval_index.ensure_collection()
        eval_index.upsert(masked_listings, encoded)
        cascade = SoldOutCascade(eval_index)

        sold_targets = [(masked_listings[idx], encoded[idx]) for idx in sorted(masked_set)]

        def _score_hits(
            target: CanonicalListing,
            hits: Sequence[SearchHit],
        ) -> tuple[float, float, bool]:
            if not hits:
                return 0.0, 0.0, True
            top = hits[:5]
            cat_matches = sum(1 for h in top if h.listing.category == target.category)
            target_tier = target.facets.get("tier")
            bt_matches = 0
            for h in top:
                same_brand = (
                    target.brand is not None
                    and h.listing.brand is not None
                    and h.listing.brand.lower() == target.brand.lower()
                )
                same_tier = target_tier is not None and h.listing.facets.get("tier") == target_tier
                if same_brand or same_tier:
                    bt_matches += 1
            return cat_matches / len(top), bt_matches / len(top), False

        cascade_cats: list[float] = []
        cascade_bts: list[float] = []
        cascade_zeros = 0

        cat_knn_cats: list[float] = []
        cat_knn_bts: list[float] = []
        cat_knn_zeros = 0

        knn_cats: list[float] = []
        knn_bts: list[float] = []
        knn_zeros = 0

        for target, enc in sold_targets:
            c_hits = cascade.find_substitutes(target.listing_id, top_k=5)
            c_cat, c_bt, c_zero = _score_hits(target, c_hits)
            cascade_cats.append(c_cat)
            cascade_bts.append(c_bt)
            cascade_zeros += int(c_zero)

            cat_knn_query = SearchQuery(
                filters={
                    "status": ListingStatus.ACTIVE.value,
                    "category": target.category,
                },
                top_k=5,
                retrieval_mode="plain_hnsw",
            )
            ck_hits = eval_index.search(
                cat_knn_query,
                query_image_vec=enc.primary_image_vec,
            )
            ck_cat, ck_bt, ck_zero = _score_hits(target, ck_hits)
            cat_knn_cats.append(ck_cat)
            cat_knn_bts.append(ck_bt)
            cat_knn_zeros += int(ck_zero)

            knn_query = SearchQuery(
                filters={"status": ListingStatus.ACTIVE.value},
                top_k=5,
                retrieval_mode="plain_hnsw",
            )
            k_hits = eval_index.search(
                knn_query,
                query_image_vec=enc.primary_image_vec,
            )
            k_cat, k_bt, k_zero = _score_hits(target, k_hits)
            knn_cats.append(k_cat)
            knn_bts.append(k_bt)
            knn_zeros += int(k_zero)

        n_q = len(sold_targets)
        return [
            SuiteBMethodMetrics(
                method="rqvae_sold_out_cascade",
                category_at_5=round(float(np.mean(cascade_cats)), 4),
                brand_tier_match_at_5=round(float(np.mean(cascade_bts)), 4),
                zero_result_rate=round(cascade_zeros / n_q, 4),
                num_queries=n_q,
            ),
            SuiteBMethodMetrics(
                method="same_category_visual_knn",
                category_at_5=round(float(np.mean(cat_knn_cats)), 4),
                brand_tier_match_at_5=round(float(np.mean(cat_knn_bts)), 4),
                zero_result_rate=round(cat_knn_zeros / n_q, 4),
                num_queries=n_q,
            ),
            SuiteBMethodMetrics(
                method="raw_visual_knn",
                category_at_5=round(float(np.mean(knn_cats)), 4),
                brand_tier_match_at_5=round(float(np.mean(knn_bts)), 4),
                zero_result_rate=round(knn_zeros / n_q, 4),
                num_queries=n_q,
            ),
        ]

    def run_suite_c(
        self,
        *,
        listings: Sequence[CanonicalListing],
        index: QdrantAdaptiveIndex,
        encoder: MultiViewEncoder,
        quantizer: RQVAEQuantizer,
    ) -> SuiteCMetrics:
        """Suite C: Split-conformal pricing calibration, accuracy, and Risk-Coverage curve."""
        priced = [item for item in listings if item.asking_price > 0.0]
        if len(priced) < 4:
            return SuiteCMetrics(
                mae=0.0,
                within_20_accuracy=0.0,
                empirical_coverage=0.0,
                q_hat=None,
                num_calibration=0,
                num_test=0,
            )

        cal_listings = [item for idx, item in enumerate(priced) if idx % 2 == 0]
        raw_test = [item for idx, item in enumerate(priced) if idx % 2 == 1]
        clean_test = [item for item in raw_test if not bool(item.facets.get("is_outlier", False))]
        test_listings = clean_test if len(clean_test) >= 4 else raw_test

        pricer = LLPCompPricer(index=index, encoder=encoder, quantizer=quantizer)
        q_hat = pricer.fit_calibration(cal_listings, alpha=self._alpha)

        # Fit simple pricing baselines on cal_listings
        global_cal_median = float(np.median([float(x.asking_price) for x in cal_listings]))
        cat_prices: dict[str, list[float]] = defaultdict(list)
        cat_cond_prices: dict[tuple[str, str], list[float]] = defaultdict(list)
        for item in cal_listings:
            p = float(item.asking_price)
            cat_prices[item.category].append(p)
            cat_cond_prices[(item.category, str(item.condition))].append(p)
        cat_medians = {k: float(np.median(v)) for k, v in cat_prices.items()}
        cat_cond_medians = {k: float(np.median(v)) for k, v in cat_cond_prices.items()}

        records: list[tuple[float, float, float, bool]] = []
        decision_counts: dict[str, int] = defaultdict(int)
        cat_med_errs: list[tuple[float, float]] = []
        cat_cond_errs: list[tuple[float, float]] = []
        raw_knn_errs: list[tuple[float, float]] = []

        for item in test_listings:
            actual = float(item.asking_price)

            # 1. category_median
            pred_cat = cat_medians.get(item.category, global_cal_median)
            abs_c = abs(pred_cat - actual)
            cat_med_errs.append((abs_c, abs_c / max(actual, 1.0)))

            # 2. category_condition_median
            pred_cc = cat_cond_medians.get((item.category, str(item.condition)), pred_cat)
            abs_cc = abs(pred_cc - actual)
            cat_cond_errs.append((abs_cc, abs_cc / max(actual, 1.0)))

            # 3. raw_knn_median (unweighted median of retrieved comps)
            comps, _ = pricer.retrieve_comps(item)
            comp_prices = [
                float(h.listing.asking_price)
                for h in comps
                if h.listing.listing_id != item.listing_id and h.listing.asking_price > 0.0
            ]
            pred_knn = float(np.median(comp_prices)) if comp_prices else pred_cat
            abs_k = abs(pred_knn - actual)
            raw_knn_errs.append((abs_k, abs_k / max(actual, 1.0)))

            # 4. llp_comp_pricer
            res = pricer.price(item, comps=comps)
            decision_counts[res.decision] += 1
            abs_err = abs(res.predicted_median - actual)
            rel_err = abs_err / max(actual, 1.0)
            in_interval = res.predicted_low <= actual <= res.predicted_high
            records.append((res.confidence_score, abs_err, rel_err, in_interval))

        abs_errors = [r[1] for r in records]
        rel_errors = [r[2] for r in records]
        covered = [r[3] for r in records]
        within_20 = [1.0 if re <= 0.20 else 0.0 for re in rel_errors]

        def _baseline_row(
            method: str,
            errs: list[tuple[float, float]],
            emp_cov: float | None = None,
        ) -> PricingBaselineRow:
            return PricingBaselineRow(
                method=method,
                mae=round(float(np.mean([e[0] for e in errs])), 2),
                mean_rel_error=round(float(np.mean([e[1] for e in errs])), 4),
                within_20_accuracy=round(
                    float(np.mean([1.0 if e[1] <= 0.20 else 0.0 for e in errs])), 4
                ),
                empirical_coverage=round(emp_cov, 4) if emp_cov is not None else None,
            )

        llp_cov = sum(covered) / len(records)
        baselines = [
            _baseline_row("category_median", cat_med_errs),
            _baseline_row("category_condition_median", cat_cond_errs),
            _baseline_row("raw_knn_median", raw_knn_errs),
            _baseline_row(
                "llp_comp_pricer",
                [(r[1], r[2]) for r in records],
                emp_cov=llp_cov,
            ),
        ]

        # Risk-Coverage curve: sort by confidence descending
        sorted_records = sorted(records, key=lambda r: r[0], reverse=True)
        n_test = len(sorted_records)
        curve: list[RiskCoveragePoint] = []
        for cov in RISK_COVERAGE_LEVELS:
            k = max(1, round(cov * n_test))
            subset = sorted_records[:k]
            sub_mae = float(np.mean([r[1] for r in subset]))
            sub_mean_rel = float(np.mean([r[2] for r in subset]))
            sub_w20_err = 1.0 - float(np.mean([1.0 if r[2] <= 0.20 else 0.0 for r in subset]))
            curve.append(
                RiskCoveragePoint(
                    coverage=cov,
                    num_priced=k,
                    error_rate=round(sub_w20_err, 4),
                    mean_rel_error=round(sub_mean_rel, 4),
                    within_20_error_rate=round(sub_w20_err, 4),
                    mae=round(sub_mae, 2),
                )
            )

        return SuiteCMetrics(
            mae=round(float(np.mean(abs_errors)), 2),
            within_20_accuracy=round(float(np.mean(within_20)), 4),
            empirical_coverage=round(llp_cov, 4),
            q_hat=round(q_hat, 4),
            num_calibration=len(cal_listings),
            num_test=n_test,
            decision_counts=dict(decision_counts),
            risk_coverage_curve=curve,
            baselines=baselines,
        )

    @staticmethod
    def export_reports(
        result: EvaluationResult,
        out_dir: Path | str,
    ) -> tuple[Path, Path]:
        """Write `<source>_benchmark.md` and `<source>_metrics.json` to out_dir."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        md_path = target_dir / f"{result.source_name}_benchmark.md"
        json_path = target_dir / f"{result.source_name}_metrics.json"

        json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        lines: list[str] = [
            f"# Benchmark Report: `{result.source_name}`",
            "",
            f"- **Total Listings:** {result.num_listings}",
            "",
            "## Suite A: Retrieval & Filter Stress",
            "",
            "| Mode | Recall@5 | MRR@5 | Zero-Result Rate | P50 Latency (ms) | P95 Latency (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in result.suite_a:
            lines.append(
                f"| `{row.retrieval_mode}` | {row.recall_at_5:.4f} | {row.mrr_at_5:.4f} | "
                f"{row.zero_result_rate:.4f} | {row.p50_latency_ms:.3f} | "
                f"{row.p95_latency_ms:.3f} |"
            )

        lines.extend(
            [
                "",
                "## Suite B: Cold-Start Substitution (20% Masked Sold)",
                "",
                "| Method | Category@5 | Brand/Tier Match@5 | Zero-Result Rate | Queries |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row_b in result.suite_b:
            lines.append(
                f"| `{row_b.method}` | {row_b.category_at_5:.4f} | "
                f"{row_b.brand_tier_match_at_5:.4f} | {row_b.zero_result_rate:.4f} | "
                f"{row_b.num_queries} |"
            )

        c = result.suite_c
        lines.extend(
            [
                "",
                "## Suite C: Pricing & Conformal Calibration",
                "",
                f"- **MAE:** {c.mae:.2f}",
                f"- **Within-20% Accuracy (SAR):** {c.within_20_accuracy:.4f}",
                f"- **Empirical Interval Coverage:** {c.empirical_coverage:.4f}",
                f"- **Calibrated q_hat:** {c.q_hat}",
                f"- **Decisions:** {json.dumps(c.decision_counts)}",
                "",
                "### Pricing Baseline Comparison",
                "",
                "| Method | MAE | Mean Rel Error | Within-20% Acc | Coverage |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for brow in c.baselines:
            cov_str = (
                f"{brow.empirical_coverage:.4f}" if brow.empirical_coverage is not None else "N/A"
            )
            lines.append(
                f"| `{brow.method}` | {brow.mae:.2f} | {brow.mean_rel_error:.4f} | "
                f"{brow.within_20_accuracy:.4f} | {cov_str} |"
            )

        lines.extend(
            [
                "",
                "### Risk-Coverage Curve",
                "",
                "| Coverage | Num Priced | Mean Rel Error | Within-20% Error | MAE |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pt in c.risk_coverage_curve:
            lines.append(
                f"| {pt.coverage * 100:.0f}% | {pt.num_priced} | {pt.mean_rel_error:.4f} | "
                f"{pt.within_20_error_rate:.4f} | {pt.mae:.2f} |"
            )

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return md_path, json_path

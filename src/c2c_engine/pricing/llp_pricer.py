"""Local Linear/Comparable Pricing (LLP) with Split-Conformal Calibration and Abstention."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from c2c_engine.config import PricingConfig
from c2c_engine.contracts import (
    CanonicalListing,
    CompPricingResult,
    ConditionGrade,
    HybridVectorIndex,
    ListingStatus,
    MultiViewEncoder,
    SearchHit,
    SearchQuery,
    SemanticIDQuantizer,
)
from c2c_engine.quantizer.rqvae import fuse_multiview_vectors

_DEFAULT_CONDITION_MULTIPLIERS: dict[ConditionGrade, float] = {
    ConditionGrade.LIKE_NEW: 1.20,
    ConditionGrade.GOOD: 1.00,
    ConditionGrade.FAIR: 0.78,
    ConditionGrade.NEEDS_REPAIR: 0.50,
}

_SEVERE_DEFECT_KEYWORDS: tuple[str, ...] = (
    "broken",
    "cracked",
    "shattered",
    "water damage",
    "not working",
    "dead",
    "faulty",
    "for parts",
    "needs repair",
    "damaged",
)

_MINOR_DEFECT_KEYWORDS: tuple[str, ...] = (
    "scratch",
    "scratches",
    "scratched",
    "scuff",
    "scuffed",
    "dent",
    "dented",
    "worn",
    "stain",
    "faded",
    "missing",
    "chip",
    "chipped",
)


def _weighted_quantile(
    values: Sequence[float],
    weights: Sequence[float],
    quantile: float,
) -> float:
    """Compute a weighted quantile in [0, 1] for non-empty parallel sequences."""
    if not values:
        return 0.0
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(arr_v)
    sorted_v = arr_v[order]
    sorted_w = arr_w[order]
    total_w = float(np.sum(sorted_w))
    if total_w <= 0.0:
        return float(np.quantile(sorted_v, quantile))
    cdf = (np.cumsum(sorted_w) - 0.5 * sorted_w) / total_w
    return float(np.interp(quantile, cdf, sorted_v))


def _detect_defect_penalty(listing: CanonicalListing) -> tuple[float, list[str]]:
    """Compute a multiplicative price penalty [0.0, 0.35] from defect keywords."""
    text = f"{listing.title} {listing.description}".lower()
    notes: list[str] = []
    penalty = 0.0

    for kw in _SEVERE_DEFECT_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", text):
            penalty += 0.12
            notes.append(f"Severe defect keyword '{kw}' (-12%)")

    for kw in _MINOR_DEFECT_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", text):
            penalty += 0.05
            notes.append(f"Minor defect keyword '{kw}' (-5%)")

    if listing.condition == ConditionGrade.NEEDS_REPAIR:
        penalty = min(penalty, 0.15)
    else:
        penalty = min(penalty, 0.35)
    return penalty, notes


def _collect_missing_evidence(listing: CanonicalListing) -> list[str]:
    """Identify missing photos or metadata fields needed for confident pricing."""
    missing: list[str] = []
    if len(listing.images) == 0:
        missing.append("Upload at least one clear front-facing photo")
    elif len(listing.images) < 2:
        missing.append("Upload secondary close-up showing condition/defects")

    if not listing.brand or not listing.brand.strip():
        missing.append("Specify item brand or manufacturer")

    if len(listing.description.strip()) < 15:
        missing.append("Add condition details, age, and any defects in description")

    if not listing.facets:
        missing.append("Provide key item specifications (size, model, or dimensions)")

    return missing


def _normalize_similarity_score(hit: SearchHit) -> float:
    """Map SearchHit score into [0, 1] similarity for distance/uncertainty calculation."""
    if "cosine" in hit.view_scores:
        return max(0.0, min(1.0, float(hit.view_scores["cosine"])))
    score = float(hit.score)
    if 0.0 <= score <= 1.0:
        return score
    return max(0.0, min(1.0, score / (1.0 + score)))


class LLPCompPricer:
    """Comparable-based pricer with condition deltas, defect penalties, and conformal abstention."""

    def __init__(
        self,
        index: HybridVectorIndex | None = None,
        encoder: MultiViewEncoder | None = None,
        quantizer: SemanticIDQuantizer | None = None,
        config: PricingConfig | None = None,
        *,
        top_k: int = 15,
        uncertainty_threshold: float | None = None,
    ) -> None:
        self._index = index
        self._encoder = encoder
        self._quantizer = quantizer
        self._config = config or PricingConfig()
        self._top_k = max(1, top_k)
        self._uncertainty_threshold = (
            uncertainty_threshold
            if uncertainty_threshold is not None
            else 1.0 - self._config.auto_confidence_threshold
        )

        self._condition_multipliers: dict[ConditionGrade, float] = dict(
            _DEFAULT_CONDITION_MULTIPLIERS
        )
        self._q_hat: float | None = None
        self._alpha: float = 0.15

    @property
    def q_hat(self) -> float | None:
        """Calibrated split-conformal nonconformity quantile, if fitted."""
        return self._q_hat

    @property
    def condition_multipliers(self) -> dict[ConditionGrade, float]:
        """Current condition-grade multipliers relative to ConditionGrade.GOOD."""
        return dict(self._condition_multipliers)

    def _get_target_semantic_id(
        self, target: CanonicalListing
    ) -> tuple[
        tuple[int, int, int] | None,
        list[float] | None,
        list[float] | None,
        list[int],
        list[float],
    ]:
        """Encode target listing and optionally assign a 3-level Semantic ID."""
        if self._encoder is None:
            return None, None, None, [], []
        enc = self._encoder.encode_listing(target)
        sem_id = enc.semantic_id
        if sem_id is None and self._quantizer is not None:
            fused = fuse_multiview_vectors(
                enc.primary_image_vec,
                enc.secondary_image_vec,
                enc.text_vec,
            )
            sem_id = self._quantizer.encode(fused)
        return (
            sem_id,
            enc.text_vec,
            enc.primary_image_vec,
            enc.sparse_indices,
            enc.sparse_values,
        )

    def retrieve_comps(
        self,
        target: CanonicalListing,
        top_k: int | None = None,
    ) -> tuple[list[SearchHit], tuple[int, int, int] | None]:
        """Query HybridVectorIndex for category-matched comps prioritizing (c1, c2) prefix."""
        if self._index is None or self._encoder is None:
            return [], None

        k = top_k or self._top_k
        sem_id, text_vec, img_vec, sp_idx, sp_val = self._get_target_semantic_id(target)

        seen_ids: set[str] = {target.listing_id}
        collected: list[SearchHit] = []

        if sem_id is not None:
            prefix_query = SearchQuery(
                text=target.title,
                image_path=target.images[0] if target.images else None,
                filters={
                    "category": target.category,
                    "sem_c1": sem_id[0],
                    "sem_c2": sem_id[1],
                },
                top_k=k + 1,
                retrieval_mode="auto",
            )
            prefix_hits = self._index.search(
                prefix_query,
                query_text_vec=text_vec,
                query_image_vec=img_vec,
                sparse_indices=sp_idx or None,
                sparse_values=sp_val or None,
            )
            for hit in prefix_hits:
                if hit.listing.listing_id not in seen_ids:
                    seen_ids.add(hit.listing.listing_id)
                    collected.append(hit)

        if len(collected) < k:
            cat_query = SearchQuery(
                text=target.title,
                image_path=target.images[0] if target.images else None,
                filters={"category": target.category},
                top_k=k + len(seen_ids),
                retrieval_mode="auto",
            )
            cat_hits = self._index.search(
                cat_query,
                query_text_vec=text_vec,
                query_image_vec=img_vec,
                sparse_indices=sp_idx or None,
                sparse_values=sp_val or None,
            )
            for hit in cat_hits:
                if hit.listing.listing_id not in seen_ids:
                    seen_ids.add(hit.listing.listing_id)
                    collected.append(hit)
                if len(collected) >= k:
                    break

        return collected[:k], sem_id

    def fit_condition_multipliers(
        self, listings: Sequence[CanonicalListing]
    ) -> dict[ConditionGrade, float]:
        """Learn condition-grade price multipliers with monotonic shrinkage toward priors."""
        by_grade: dict[ConditionGrade, list[float]] = {grade: [] for grade in ConditionGrade}
        for item in listings:
            if item.asking_price > 0.0:
                by_grade[item.condition].append(float(item.asking_price))

        good_prices = by_grade[ConditionGrade.GOOD]
        if not good_prices:
            all_prices = [float(item.asking_price) for item in listings if item.asking_price > 0.0]
            if not all_prices:
                return dict(self._condition_multipliers)
            baseline = float(np.median(all_prices))
        else:
            baseline = float(np.median(good_prices))

        if baseline <= 0.0:
            return dict(self._condition_multipliers)

        learned: dict[ConditionGrade, float] = {}
        shrinkage_k = 3.0
        for grade, prior in _DEFAULT_CONDITION_MULTIPLIERS.items():
            prices = by_grade[grade]
            if prices:
                empirical = float(np.median(prices)) / baseline
                n = float(len(prices))
                blended = (n * empirical + shrinkage_k * prior) / (n + shrinkage_k)
                learned[grade] = max(0.25, min(2.0, blended))
            else:
                learned[grade] = prior

        # Normalize relative to GOOD and enforce strict monotonic ordering
        good_val = learned[ConditionGrade.GOOD]
        if good_val > 0.0:
            for grade in learned:
                learned[grade] /= good_val

        learned[ConditionGrade.LIKE_NEW] = max(
            learned[ConditionGrade.LIKE_NEW], learned[ConditionGrade.GOOD] + 0.05
        )
        learned[ConditionGrade.FAIR] = min(
            learned[ConditionGrade.FAIR], learned[ConditionGrade.GOOD] - 0.05
        )
        learned[ConditionGrade.NEEDS_REPAIR] = min(
            learned[ConditionGrade.NEEDS_REPAIR], learned[ConditionGrade.FAIR] - 0.05
        )
        learned[ConditionGrade.NEEDS_REPAIR] = max(learned[ConditionGrade.NEEDS_REPAIR], 0.20)

        self._condition_multipliers = learned
        return dict(self._condition_multipliers)

    def _compute_point_and_spread(
        self,
        target: CanonicalListing,
        comps: Sequence[SearchHit],
        target_sem_id: tuple[int, int, int] | None = None,
    ) -> tuple[float, float, float, float, list[str], list[str]]:
        """Compute similarity-weighted median, Q25, Q75, uncertainty, comp_ids, and notes."""
        valid_comps = [
            hit
            for hit in comps
            if hit.listing.listing_id != target.listing_id and hit.listing.asking_price > 0.0
        ]
        missing_evidence = _collect_missing_evidence(target)
        notes: list[str] = []

        if not valid_comps:
            fallback = float(target.asking_price) if target.asking_price > 0.0 else 0.0
            notes.append("No comparable listings available; full uncertainty assigned")
            return fallback, fallback, fallback, 1.0, [], notes

        prices: list[float] = []
        weights: list[float] = []
        sims: list[float] = []
        comp_ids: list[str] = []

        target_mult = self._condition_multipliers[target.condition]
        for hit in valid_comps:
            comp_mult = self._condition_multipliers[hit.listing.condition]
            adj_price = float(hit.listing.asking_price) * (target_mult / max(comp_mult, 1e-6))

            sim = _normalize_similarity_score(hit)
            w = max(sim, 1e-3)

            if target_sem_id is not None and hit.semantic_id is not None:
                if hit.semantic_id == target_sem_id:
                    w *= 1.5
                elif hit.semantic_id[:2] == target_sem_id[:2]:
                    w *= 1.25

            if hit.listing.category == target.category:
                w *= 1.2
            else:
                w *= 0.5

            if hit.listing.status == ListingStatus.SOLD:
                w *= 1.1

            prices.append(adj_price)
            weights.append(w)
            sims.append(sim)
            comp_ids.append(hit.listing.listing_id)

        median_price = _weighted_quantile(prices, weights, 0.50)
        q25 = _weighted_quantile(prices, weights, 0.25)
        q75 = _weighted_quantile(prices, weights, 0.75)

        notes.append(
            f"Condition multiplier for {target.condition.value}: {target_mult:.2f}x vs good (1.00x)"
        )

        defect_penalty, defect_notes = _detect_defect_penalty(target)
        if defect_penalty > 0.0:
            factor = 1.0 - defect_penalty
            median_price *= factor
            q25 *= factor
            q75 *= factor
            notes.extend(defect_notes)

        iqr = max(0.0, q75 - q25)
        iqr_ratio = iqr / max(median_price, 1.0)
        u_iqr = min(iqr_ratio / 0.8, 1.0) if len(valid_comps) >= 2 else 0.85

        mean_sim = sum(sims) / len(sims)
        u_dist = max(0.0, min(1.0, 1.0 - mean_sim))

        min_comps = self._config.min_comps_for_auto
        u_scarcity = (
            (min_comps - len(valid_comps)) / float(min_comps)
            if len(valid_comps) < min_comps
            else 0.0
        )
        u_missing = min(len(missing_evidence) / 3.0, 1.0)

        uncertainty = max(
            0.0,
            min(1.0, 0.10 * u_iqr + 0.70 * u_dist + 0.10 * u_missing + 0.10 * u_scarcity),
        )
        return median_price, q25, q75, uncertainty, comp_ids, notes

    def fit_calibration(
        self,
        val_listings: Sequence[CanonicalListing],
        alpha: float = 0.15,
        *,
        comps_by_id: Mapping[str, Sequence[SearchHit]] | None = None,
    ) -> float:
        """Fit Split-Conformal nonconformity quantile q_hat on held-out validation listings."""
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        self.fit_condition_multipliers(val_listings)

        scores: list[float] = []
        for idx, listing in enumerate(val_listings):
            if listing.asking_price <= 0.0:
                continue

            target_sem_id: tuple[int, int, int] | None = None
            if comps_by_id is not None and listing.listing_id in comps_by_id:
                comps = list(comps_by_id[listing.listing_id])
            elif self._index is not None and self._encoder is not None:
                comps, target_sem_id = self.retrieve_comps(listing)
            else:
                comps = [
                    SearchHit(
                        listing=peer,
                        score=0.85 if peer.brand == listing.brand else 0.70,
                        rank=rank,
                    )
                    for rank, peer in enumerate(
                        (
                            p
                            for j, p in enumerate(val_listings)
                            if j != idx and p.category == listing.category
                        ),
                        start=1,
                    )
                ]

            if not comps:
                continue

            median_price, q25, q75, _, _, _ = self._compute_point_and_spread(
                listing, comps, target_sem_id=target_sem_id
            )
            local_scale = max(q75 - q25, 0.10 * median_price, 1.0)
            residual = abs(float(listing.asking_price) - median_price) / local_scale
            scores.append(residual)

        if not scores:
            self._q_hat = 1.0
            self._alpha = alpha
            return self._q_hat

        n = len(scores)
        q_level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        self._q_hat = float(
            np.quantile(np.asarray(scores, dtype=np.float64), q_level, method="higher")
        )
        self._alpha = alpha
        return self._q_hat

    def price(
        self,
        target: CanonicalListing,
        comps: Sequence[SearchHit] | None = None,
    ) -> CompPricingResult:
        """Predict calibrated price range and abstention decision for a target listing."""
        target_sem_id: tuple[int, int, int] | None = None
        if comps is None:
            resolved_comps, target_sem_id = self.retrieve_comps(target)
        else:
            resolved_comps = list(comps)
            if self._encoder is not None and self._quantizer is not None:
                target_sem_id, _, _, _, _ = self._get_target_semantic_id(target)

        median_price, q25, q75, uncertainty, comp_ids, notes = self._compute_point_and_spread(
            target, resolved_comps, target_sem_id=target_sem_id
        )

        local_scale = max(q75 - q25, 0.10 * median_price, 1.0)
        if self._q_hat is not None:
            half_width = self._q_hat * local_scale
        else:
            half_width = max(0.5 * (q75 - q25), 0.15 * median_price)

        predicted_low = max(0.0, median_price - half_width)
        predicted_high = max(predicted_low, median_price + half_width)
        confidence_score = max(0.0, min(1.0, 1.0 - uncertainty))

        missing_evidence = _collect_missing_evidence(target)
        if uncertainty > self._uncertainty_threshold:
            if missing_evidence:
                decision: Any = "ABSTAIN_REQUEST_EVIDENCE"
                requested_evidence = missing_evidence
            else:
                decision = "ABSTAIN_HUMAN_QA"
                requested_evidence = []
        else:
            decision = "AUTO_PRICE"
            requested_evidence = []

        return CompPricingResult(
            predicted_low=round(predicted_low, 2),
            predicted_median=round(median_price, 2),
            predicted_high=round(predicted_high, 2),
            confidence_score=round(confidence_score, 4),
            decision=decision,
            requested_evidence=requested_evidence,
            comp_ids=comp_ids,
            condition_delta_notes=notes,
        )

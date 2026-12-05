"""Unit tests for LLPCompPricer, condition deltas, conformal calibration, and abstention."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from c2c_engine.config import PricingConfig, QdrantConfig, QuantizerConfig
from c2c_engine.contracts import (
    CanonicalListing,
    CompPricer,
    ConditionGrade,
    ListingStatus,
    SearchHit,
)
from c2c_engine.encoders.mock import MockEncoder
from c2c_engine.pricing import LLPCompPricer
from c2c_engine.quantizer.rqvae import RQVAEQuantizer
from c2c_engine.retrieval.qdrant_index import QdrantAdaptiveIndex


def _make_listing(
    listing_id: str,
    *,
    title: str = "Ergonomic Mesh Office Chair",
    description: str = "Clean adjustable office chair in solid working condition.",
    images: list[str] | None = None,
    asking_price: float = 5000.0,
    city: str = "Bengaluru",
    category: str = "chairs",
    brand: str | None = "Featherlite",
    condition: ConditionGrade = ConditionGrade.GOOD,
    status: ListingStatus = ListingStatus.ACTIVE,
    facets: dict[str, str] | None = None,
) -> CanonicalListing:
    return CanonicalListing(
        listing_id=listing_id,
        source="test_market",
        title=title,
        description=description,
        images=(
            [f"{listing_id}_front.jpg", f"{listing_id}_detail.jpg"]
            if images is None
            else images
        ),
        asking_price=asking_price,
        currency="INR",
        city=city,
        category=category,
        brand=brand,
        condition=condition,
        status=status,
        facets={"color": "black", "material": "mesh"} if facets is None else facets,
        created_at=datetime(2026, 2, 1, 10, 0, tzinfo=UTC),
    )


def test_llp_pricer_implements_protocol_and_condition_ordering() -> None:
    pricer = LLPCompPricer()
    assert isinstance(pricer, CompPricer)

    comps = [
        SearchHit(
            listing=_make_listing(
                f"comp-{i}",
                asking_price=5000.0 + i * 100.0,
                condition=ConditionGrade.GOOD,
            ),
            score=0.92,
            rank=i + 1,
        )
        for i in range(5)
    ]

    like_new_target = _make_listing("t-ln", condition=ConditionGrade.LIKE_NEW)
    good_target = _make_listing("t-gd", condition=ConditionGrade.GOOD)
    fair_target = _make_listing("t-fr", condition=ConditionGrade.FAIR)
    repair_target = _make_listing("t-nr", condition=ConditionGrade.NEEDS_REPAIR)

    res_ln = pricer.price(like_new_target, comps)
    res_gd = pricer.price(good_target, comps)
    res_fr = pricer.price(fair_target, comps)
    res_nr = pricer.price(repair_target, comps)

    assert res_ln.predicted_median > res_gd.predicted_median
    assert res_gd.predicted_median > res_fr.predicted_median
    assert res_fr.predicted_median > res_nr.predicted_median
    assert res_gd.decision == "AUTO_PRICE"
    assert res_gd.predicted_low <= res_gd.predicted_median <= res_gd.predicted_high

    defective_target = _make_listing(
        "t-def",
        title="Ergonomic Chair with cracked armrest",
        description="Frame is cracked and has a visible scratch on the base.",
        condition=ConditionGrade.GOOD,
    )
    res_def = pricer.price(defective_target, comps)
    assert res_def.predicted_median < res_gd.predicted_median
    assert any("defect keyword" in note.lower() for note in res_def.condition_delta_notes)


def test_split_conformal_calibration_empirical_coverage() -> None:
    rng = np.random.default_rng(123)
    pricer = LLPCompPricer(config=PricingConfig(auto_confidence_threshold=0.5))

    all_listings: list[CanonicalListing] = []
    for i in range(60):
        cond = [
            ConditionGrade.LIKE_NEW,
            ConditionGrade.GOOD,
            ConditionGrade.FAIR,
        ][i % 3]
        base = {
            ConditionGrade.LIKE_NEW: 6000.0,
            ConditionGrade.GOOD: 5000.0,
            ConditionGrade.FAIR: 3900.0,
        }[cond]
        noisy_price = float(base + rng.normal(0.0, 350.0))
        all_listings.append(
            _make_listing(
                f"val-{i}",
                asking_price=max(1000.0, round(noisy_price, 2)),
                condition=cond,
            )
        )

    cal_set = all_listings[:40]
    test_set = all_listings[40:]

    q_hat = pricer.fit_calibration(cal_set, alpha=0.15)
    assert q_hat > 0.0
    assert pricer.q_hat == q_hat

    covered = 0
    for item in test_set:
        comps = [
            SearchHit(listing=peer, score=0.90, rank=r)
            for r, peer in enumerate(cal_set[:8], start=1)
        ]
        res = pricer.price(item, comps)
        assert res.predicted_low <= res.predicted_median <= res.predicted_high
        if res.predicted_low <= item.asking_price <= res.predicted_high:
            covered += 1

    empirical_coverage = covered / len(test_set)
    assert empirical_coverage >= 0.75


def test_abstention_gate_request_evidence_and_human_qa() -> None:
    pricer = LLPCompPricer(config=PricingConfig(auto_confidence_threshold=0.70))

    noisy_comps = [
        SearchHit(
            listing=_make_listing("n1", asking_price=1200.0),
            score=0.45,
            rank=1,
        ),
        SearchHit(
            listing=_make_listing("n2", asking_price=9500.0),
            score=0.40,
            rank=2,
        ),
        SearchHit(
            listing=_make_listing("n3", asking_price=4800.0),
            score=0.35,
            rank=3,
        ),
    ]

    # Full evidence + high uncertainty -> ABSTAIN_HUMAN_QA
    full_evidence_target = _make_listing(
        "target-full",
        images=["img1.jpg", "img2.jpg"],
        brand="Featherlite",
        description="Detailed listing description with full specs and history.",
        facets={"color": "black"},
    )
    res_qa = pricer.price(full_evidence_target, noisy_comps)
    assert res_qa.decision == "ABSTAIN_HUMAN_QA"
    assert res_qa.confidence_score < 0.70
    assert res_qa.requested_evidence == []

    # Sparse evidence (<2 images, missing brand/facets) -> ABSTAIN_REQUEST_EVIDENCE
    sparse_target = _make_listing(
        "target-sparse",
        images=["only_one.jpg"],
        brand=None,
        description="Chair",
        facets={},
    )
    res_ev = pricer.price(sparse_target, noisy_comps)
    assert res_ev.decision == "ABSTAIN_REQUEST_EVIDENCE"
    assert res_ev.confidence_score < 0.70
    assert any("secondary close-up" in item.lower() for item in res_ev.requested_evidence)
    assert any("brand" in item.lower() for item in res_ev.requested_evidence)


def test_llp_pricer_queries_qdrant_index_with_semantic_id_prefix() -> None:
    encoder = MockEncoder(vector_dim=768)
    quantizer = RQVAEQuantizer(
        config=QuantizerConfig(codebook_size=8, num_levels=3, random_state=42),
        epochs=10,
        batch_size=16,
    )
    index = QdrantAdaptiveIndex(
        config=QdrantConfig(
            path=":memory:",
            collection_name="pricing_test",
            vector_dim=768,
            full_scan_threshold=10,
            indexing_threshold=10,
        )
    )

    listings = [
        _make_listing(
            f"chair-{i}",
            title=f"Featherlite Liberate Mesh Chair {i}",
            category="chairs",
            asking_price=5000.0 + i * 200.0,
        )
        for i in range(12)
    ] + [
        _make_listing(
            f"phone-{i}",
            title=f"Pixel 8 Pro Smartphone {i}",
            category="phones",
            brand="Google",
            asking_price=42000.0 + i * 500.0,
        )
        for i in range(6)
    ]

    raw_encoded = encoder.encode_batch(listings)
    quantizer.fit([e.text_vec for e in raw_encoded])
    sem_ids = quantizer.encode_batch([e.text_vec for e in raw_encoded])
    encoded = [
        e.model_copy(update={"semantic_id": sid})
        for e, sid in zip(raw_encoded, sem_ids, strict=True)
    ]
    index.upsert(listings, encoded)

    pricer = LLPCompPricer(index=index, encoder=encoder, quantizer=quantizer, top_k=5)
    target = _make_listing(
        "query-chair",
        title="Featherlite Liberate Mesh Chair",
        category="chairs",
        asking_price=5500.0,
    )

    result = pricer.price(target)
    assert len(result.comp_ids) > 0
    assert all(cid.startswith("chair-") for cid in result.comp_ids)
    assert 4000.0 <= result.predicted_median <= 7500.0

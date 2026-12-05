"""Unit tests for Wave 1 adapters, sparse/mock/SigLIP2 encoders, and caching."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from c2c_engine.adapters import (
    CircleStoreAdapter,
    GenericTabularAdapter,
    MerRecAdapter,
)
from c2c_engine.contracts import (
    CanonicalListing,
    ConditionGrade,
    ListingStatus,
    MarketplaceAdapter,
    MultiViewEncoder,
)
from c2c_engine.encoders import BM25SparseEncoder, MockEncoder, SigLIP2Encoder


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-12 else 0.0


def test_protocol_conformance(tmp_path: Path) -> None:
    assert isinstance(GenericTabularAdapter(), MarketplaceAdapter)
    assert isinstance(CircleStoreAdapter(), MarketplaceAdapter)
    assert isinstance(MerRecAdapter(), MarketplaceAdapter)
    assert isinstance(MockEncoder(), MultiViewEncoder)
    assert isinstance(SigLIP2Encoder(cache_dir=tmp_path), MultiViewEncoder)


def test_generic_tabular_adapter_csv_and_jsonl(tmp_path: Path) -> None:
    img_ok = tmp_path / "cam_front.jpg"
    img_ok.write_bytes(b"fake-jpeg-bytes")

    schema_path = tmp_path / "schema_map.yaml"
    schema_path.write_text(
        "\n".join(
            [
                "source_name: custom_csv",
                "columns:",
                "  listing_id: raw_id",
                "  title: item_name",
                "  description: details",
                "  asking_price: cost",
                "  images: pics",
                "  city: town",
                "  category: dept",
                "  brand: maker",
                "  condition: grade",
                "  status: state",
                "defaults:",
                "  currency: USD",
                "facet_columns:",
                "  - storage_gb",
                "image_separator: '|'",
            ]
        ),
        encoding="utf-8",
    )

    csv_path = tmp_path / "items.csv"
    csv_path.write_text(
        "raw_id,item_name,details,cost,pics,town,dept,maker,grade,state,storage_gb\n"
        'r1,Canon AE-1,Clean body,$210.50,"cam_front.jpg|missing_side.jpg",'
        "Austin,cameras,Canon,good,active,N/A\n"
        "r2,iPhone 13,256GB unlocked,$450,,Seattle,phones,Apple,like new,reserved,256\n",
        encoding="utf-8",
    )

    adapter = GenericTabularAdapter(schema_path)
    assert adapter.source_name == "custom_csv"
    csv_listings = adapter.load_listings(str(csv_path))
    assert len(csv_listings) == 2

    first = csv_listings[0]
    assert first.listing_id == "r1"
    assert first.asking_price == pytest.approx(210.50)
    assert first.currency == "USD"
    assert first.images == [str(img_ok), "missing_side.jpg"]
    assert first.condition == ConditionGrade.GOOD
    assert first.status == ListingStatus.ACTIVE
    assert first.facets == {}

    second = csv_listings[1]
    assert second.condition == ConditionGrade.LIKE_NEW
    assert second.status == ListingStatus.RESERVED
    assert second.facets == {"storage_gb": "256"}
    assert second.images == []

    jsonl_path = tmp_path / "items.jsonl"
    jsonl_records = [
        {"raw_id": "j1", "item_name": "Sony A7 III", "cost": "1200", "dept": "cameras"},
        {"item_name": "Missing ID Item"},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(rec) for rec in jsonl_records) + "\n",
        encoding="utf-8",
    )
    jsonl_listings = adapter.load_listings(str(jsonl_path))
    assert len(jsonl_listings) == 2
    assert jsonl_listings[0].listing_id == "j1"
    assert jsonl_listings[0].asking_price == pytest.approx(1200.0)
    assert jsonl_listings[1].listing_id.startswith("custom_csv-")
    assert jsonl_listings[1].city == "Unknown"
    assert jsonl_listings[1].category == "general"


def test_circlestore_and_merrec_normalization() -> None:
    circle = CircleStoreAdapter()
    c_item = circle.normalize(
        {
            "item_id": "cs-101",
            "item_title": "URGENT SELL!! iPhone 14 128GB paisa vasool🔥🔥",
            "desc": "Dabba pack, no charger, minor scratch on back",
            "price": "₹ 42,500/-",
            "location": "Bengaluru",
            "cat": "phones",
            "brand": "Apple",
            "cond": "dabba pack",
            "state": "available",
        }
    )
    assert c_item.source == "circlestore"
    assert "URGENT SELL" not in c_item.title
    assert "paisa vasool" not in c_item.title
    assert "iPhone 14 128GB" in c_item.title
    assert c_item.asking_price == pytest.approx(42500.0)
    assert c_item.currency == "INR"
    assert c_item.condition == ConditionGrade.LIKE_NEW
    assert c_item.facets["has_defect"] is True
    assert "missing_charger" in c_item.facets["defects"]
    assert "scratch" in c_item.facets["defects"]

    c_broken = circle.normalize(
        {
            "item_id": "cs-102",
            "item_title": "OnePlus 11",
            "desc": "Screen crack hai, kharab hai",
            "price": "Rs. 8.5k",
        }
    )
    assert c_broken.asking_price == pytest.approx(8500.0)
    assert c_broken.currency == "INR"
    assert c_broken.condition == ConditionGrade.NEEDS_REPAIR
    assert "screen_crack" in c_broken.facets["defects"]
    assert "not_working" in c_broken.facets["defects"]

    merrec = MerRecAdapter()
    m_item = merrec.normalize(
        {
            "item_id": "mr-202",
            "name": "Canon EOS R50 Mirrorless",
            "description": "Clean sensor, no noticeable defects",
            "item_price": "$599.00",
            "category_name": "cameras",
            "brand_name": "Canon",
            "item_condition_name": "Almost unused",
            "shipping_from": "Tokyo",
            "status": "sold",
        }
    )
    assert m_item.source == "merrec"
    assert m_item.asking_price == pytest.approx(599.0)
    assert m_item.currency == "USD"
    assert m_item.condition == ConditionGrade.LIKE_NEW
    assert m_item.status == ListingStatus.SOLD
    assert m_item.facets["has_defect"] is False


def test_bm25_sparse_encoder_and_json_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "Apple iPhone 15 Pro 256GB Titanium",
        "Samsung Galaxy S24 Ultra 512GB",
        "Canon EOS R6 Mark II Mirrorless Camera",
    ]
    sparse = BM25SparseEncoder(vocab_size=4096).fit(corpus)
    idx_a, val_a = sparse.encode("Apple iPhone 15 Pro")
    idx_b, val_b = sparse.encode("iPhone 15 Pro Apple")

    assert idx_a == idx_b
    assert val_a == pytest.approx(val_b)
    assert len(idx_a) >= 3
    assert all(v > 0.0 for v in val_a)
    assert idx_a == sorted(idx_a)

    raw_json = sparse.to_json()
    restored = BM25SparseEncoder.from_json(raw_json)
    idx_r, val_r = restored.encode("Apple iPhone 15 Pro")
    assert idx_r == idx_a
    assert val_r == pytest.approx(val_a)

    save_path = tmp_path / "bm25.json"
    sparse.save(save_path)
    loaded = BM25SparseEncoder.load(save_path)
    assert loaded.encode("Canon EOS R6") == sparse.encode("Canon EOS R6")


def test_mock_encoder_speed_determinism_and_clustering() -> None:
    encoder = MockEncoder()
    now = datetime(2026, 1, 1, tzinfo=UTC)

    iphone_a = CanonicalListing(
        listing_id="p1",
        source="circlestore",
        title="Apple iPhone 15 Pro 256GB",
        description="Unlocked titanium smartphone in mint condition",
        images=["iphone_15_front.jpg", "iphone_15_back.jpg"],
        asking_price=950.0,
        currency="USD",
        city="Austin",
        category="phones",
        brand="Apple",
        condition=ConditionGrade.LIKE_NEW,
        status=ListingStatus.ACTIVE,
        created_at=now,
    )
    iphone_b = CanonicalListing(
        listing_id="p2",
        source="merrec",
        title="Apple iPhone 15 Pro 128GB",
        description="Unlocked titanium smartphone with box",
        images=["iphone_15_side.jpg"],
        asking_price=880.0,
        currency="USD",
        city="Seattle",
        category="phones",
        brand="Apple",
        condition=ConditionGrade.GOOD,
        status=ListingStatus.ACTIVE,
        created_at=now,
    )
    guitar = CanonicalListing(
        listing_id="g1",
        source="merrec",
        title="Fender Stratocaster Electric Guitar",
        description="Sunburst maple neck with hard case",
        images=[],
        asking_price=720.0,
        currency="USD",
        city="Nashville",
        category="instruments",
        brand="Fender",
        condition=ConditionGrade.GOOD,
        status=ListingStatus.ACTIVE,
        created_at=now,
    )

    t0 = time.perf_counter()
    enc_a1 = encoder.encode_listing(iphone_a)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    enc_a2 = encoder.encode_listing(iphone_a)
    enc_b = encoder.encode_listing(iphone_b)
    enc_g = encoder.encode_listing(guitar)

    assert elapsed_ms < 5.0
    assert len(enc_a1.text_vec) == 768
    assert len(enc_a1.primary_image_vec) == 768
    assert len(enc_a1.secondary_image_vec) == 768
    assert math.isclose(float(np.linalg.norm(enc_a1.text_vec)), 1.0, rel_tol=1e-5)
    assert enc_a1.text_vec == enc_a2.text_vec
    assert enc_g.primary_image_vec == [0.0] * 768
    assert enc_b.secondary_image_vec == [0.0] * 768

    sim_same_cluster = _cosine(enc_a1.text_vec, enc_b.text_vec)
    sim_diff_cluster = _cosine(enc_a1.text_vec, enc_g.text_vec)
    assert sim_same_cluster > 0.5
    assert sim_same_cluster > sim_diff_cluster + 0.3


def test_siglip2_encoder_cache_hit_miss_and_missing_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "emb_cache"
    encoder = SigLIP2Encoder(cache_dir=cache_dir)

    # Missing image must fall back cleanly to zero-vector without loading HF model
    assert encoder.encode_image(str(tmp_path / "does_not_exist.jpg")) == [0.0] * 768
    assert encoder._model is None

    call_count = {"text": 0}

    def fake_encode_text(text: str) -> list[float]:
        call_count["text"] += 1
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = float(len(text))
        vec[1] = 1.0
        vec /= float(np.linalg.norm(vec))
        return [float(x) for x in vec.tolist()]

    monkeypatch.setattr(encoder, "encode_text", fake_encode_text)

    listing = CanonicalListing(
        listing_id="sig-1",
        source="circlestore",
        title="Sony WH-1000XM5",
        description="Noise cancelling headphones",
        images=[str(tmp_path / "missing_img.jpg")],
        asking_price=250.0,
        currency="USD",
        city="NYC",
        category="audio",
        brand="Sony",
        condition=ConditionGrade.GOOD,
        status=ListingStatus.ACTIVE,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    first = encoder.encode_listing(listing)
    assert call_count["text"] == 1
    assert first.primary_image_vec == [0.0] * 768
    assert first.secondary_image_vec == [0.0] * 768
    assert len(list(cache_dir.glob("*.npz"))) == 1

    # Cache hit: same listing_id + same text/images -> should NOT call encode_text again
    second = encoder.encode_listing(listing)
    assert call_count["text"] == 1
    assert second.text_vec == pytest.approx(first.text_vec)

    # Cache miss: changed description -> new sha256 -> recomputes
    updated = listing.model_copy(update={"description": "Noise cancelling headphones with case"})
    third = encoder.encode_listing(updated)
    assert call_count["text"] == 2
    assert len(list(cache_dir.glob("*.npz"))) == 2
    assert third.text_vec != first.text_vec

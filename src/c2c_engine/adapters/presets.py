"""Marketplace-specific adapter presets for CircleStore and MerRec."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from c2c_engine.adapters.generic import GenericTabularAdapter, SchemaMap
from c2c_engine.adapters.normalizers import extract_defect_flags, parse_condition
from c2c_engine.contracts import CanonicalListing

_CIRCLESTORE_SCHEMA = SchemaMap(
    source_name="circlestore",
    columns={
        "listing_id": "item_id",
        "title": "item_title",
        "description": "desc",
        "images": "imgs",
        "asking_price": "price",
        "currency": "currency",
        "city": "location",
        "category": "cat",
        "brand": "brand",
        "condition": "cond",
        "status": "state",
        "created_at": "posted_at",
    },
    defaults={
        "currency": "INR",
        "city": "Bengaluru",
        "category": "general",
        "condition": "good",
        "status": "active",
    },
)

_MERREC_SCHEMA = SchemaMap(
    source_name="merrec",
    columns={
        "listing_id": "item_id",
        "title": "name",
        "description": "description",
        "images": "photos",
        "asking_price": "item_price",
        "currency": "currency",
        "city": "shipping_from",
        "category": "category_name",
        "brand": "brand_name",
        "condition": "item_condition_name",
        "status": "status",
        "created_at": "created_at",
    },
    defaults={
        "currency": "USD",
        "city": "Unknown",
        "category": "general",
        "condition": "good",
        "status": "active",
    },
)


def _with_defect_extraction(
    listing: CanonicalListing,
    raw_condition: Any,
) -> CanonicalListing:
    context = f"{listing.title} {listing.description}".strip()
    defects = extract_defect_flags(context)
    updated_condition = parse_condition(raw_condition, context_text=context, defects=defects)
    updated_facets = dict(listing.facets)
    if defects:
        updated_facets["defects"] = defects
        updated_facets["has_defect"] = True
    else:
        updated_facets.setdefault("has_defect", False)

    return listing.model_copy(
        update={
            "condition": updated_condition,
            "facets": updated_facets,
        }
    )


class CircleStoreAdapter(GenericTabularAdapter):
    """Preset adapter for Indian C2C CircleStore listings with Hinglish & INR cleanup."""

    def __init__(
        self,
        schema_map: SchemaMap | dict[str, Any] | str | Path | None = None,
        *,
        base_image_dir: str | Path | None = None,
    ) -> None:
        super().__init__(
            schema_map=schema_map or _CIRCLESTORE_SCHEMA,
            source_name="circlestore",
            base_image_dir=base_image_dir,
        )

    def normalize(self, raw_record: dict[str, Any]) -> CanonicalListing:
        """Normalize a CircleStore record with Hinglish cleanup and defect flags."""
        return self._normalize_with_image_dir(raw_record, self._base_image_dir)

    def _normalize_with_image_dir(
        self,
        raw_record: dict[str, Any],
        image_dir: Path | None,
    ) -> CanonicalListing:
        # Allow fallback to standard canonical keys if preset keys aren't present
        normalized_input = _coalesce_keys(
            raw_record,
            {
                "item_id": ("listing_id", "id"),
                "item_title": ("title", "name"),
                "desc": ("description",),
                "imgs": ("images", "photos"),
                "price": ("asking_price", "item_price"),
                "location": ("city",),
                "cat": ("category", "category_name"),
                "cond": ("condition",),
                "state": ("status",),
                "posted_at": ("created_at",),
            },
        )
        base_listing = super()._normalize_with_image_dir(normalized_input, image_dir)
        raw_cond = normalized_input.get("cond")
        return _with_defect_extraction(base_listing, raw_cond)


class MerRecAdapter(GenericTabularAdapter):
    """Preset adapter for MerRec/Mercari-style listings with condition & defect parsing."""

    def __init__(
        self,
        schema_map: SchemaMap | dict[str, Any] | str | Path | None = None,
        *,
        base_image_dir: str | Path | None = None,
    ) -> None:
        super().__init__(
            schema_map=schema_map or _MERREC_SCHEMA,
            source_name="merrec",
            base_image_dir=base_image_dir,
        )

    def normalize(self, raw_record: dict[str, Any]) -> CanonicalListing:
        """Normalize a MerRec record with condition keyword and defect extraction."""
        return self._normalize_with_image_dir(raw_record, self._base_image_dir)

    def _normalize_with_image_dir(
        self,
        raw_record: dict[str, Any],
        image_dir: Path | None,
    ) -> CanonicalListing:
        normalized_input = _coalesce_keys(
            raw_record,
            {
                "item_id": ("listing_id", "product_id", "id"),
                "name": ("title",),
                "photos": ("images",),
                "item_price": ("asking_price", "price"),
                "shipping_from": ("city",),
                "category_name": ("category",),
                "brand_name": ("brand",),
                "item_condition_name": ("condition",),
            },
        )
        base_listing = super()._normalize_with_image_dir(normalized_input, image_dir)
        raw_cond = normalized_input.get("item_condition_name")
        return _with_defect_extraction(base_listing, raw_cond)


def _coalesce_keys(
    raw_record: dict[str, Any],
    aliases: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    merged = dict(raw_record)
    for target_key, fallback_keys in aliases.items():
        if target_key not in merged or merged[target_key] in (None, ""):
            for alt in fallback_keys:
                if alt in merged and merged[alt] not in (None, ""):
                    merged[target_key] = merged[alt]
                    break
    return merged

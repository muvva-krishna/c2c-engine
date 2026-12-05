"""Generic CSV/JSONL tabular adapter driven by a YAML schema map."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from c2c_engine.adapters.normalizers import (
    clean_title,
    parse_condition,
    parse_datetime,
    parse_price_and_currency,
    parse_status,
)
from c2c_engine.contracts import CanonicalListing

_CANONICAL_FIELDS: frozenset[str] = frozenset(CanonicalListing.model_fields.keys())


class SchemaMap(BaseModel):
    """Declarative mapping from arbitrary source columns to CanonicalListing fields."""

    model_config = ConfigDict(frozen=True)

    source_name: str = "generic_tabular"
    columns: dict[str, str] = Field(default_factory=dict)
    defaults: dict[str, Any] = Field(default_factory=dict)
    facet_columns: list[str] = Field(default_factory=list)
    image_separator: str = "|"

    @classmethod
    def from_yaml(cls, path: Path | str) -> SchemaMap:
        """Load a SchemaMap from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_mapping(raw or {})

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SchemaMap:
        """Parse either a structured SchemaMap dict or a flat field->column dict."""
        if any(k in raw for k in ("columns", "defaults", "source_name", "facet_columns")):
            return cls.model_validate(dict(raw))
        # Flat mapping: {canonical_field: source_column}
        columns = {str(k): str(v) for k, v in raw.items() if k in _CANONICAL_FIELDS}
        return cls(columns=columns)


class GenericTabularAdapter:
    """Adapter that ingests .csv or .jsonl files using a YAML schema mapping."""

    def __init__(
        self,
        schema_map: SchemaMap | Mapping[str, Any] | str | Path | None = None,
        *,
        source_name: str | None = None,
        base_image_dir: str | Path | None = None,
    ) -> None:
        if schema_map is None:
            self._schema = SchemaMap()
        elif isinstance(schema_map, SchemaMap):
            self._schema = schema_map
        elif isinstance(schema_map, (str, Path)):
            self._schema = SchemaMap.from_yaml(schema_map)
        else:
            self._schema = SchemaMap.from_mapping(schema_map)

        self._source_name = source_name or self._schema.source_name
        self._base_image_dir = Path(base_image_dir) if base_image_dir is not None else None

    @property
    def source_name(self) -> str:
        """Return the canonical source identifier for this adapter."""
        return self._source_name

    def load_listings(self, path_or_uri: str) -> list[CanonicalListing]:
        """Load and normalize all records from a .csv or .jsonl file."""
        path = Path(path_or_uri)
        if not path.exists():
            raise FileNotFoundError(f"Listing file not found: {path}")

        suffix = path.suffix.lower()
        effective_image_dir = self._base_image_dir or path.parent

        if suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                return [
                    self._normalize_with_image_dir(dict(row), effective_image_dir)
                    for row in reader
                ]

        if suffix in {".jsonl", ".ndjson"}:
            listings: list[CanonicalListing] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    if not isinstance(record, dict):
                        raise ValueError("Each JSONL line must be a JSON object.")
                    listings.append(self._normalize_with_image_dir(record, effective_image_dir))
            return listings

        raise ValueError(f"Unsupported tabular format '{suffix}'. Expected .csv or .jsonl.")

    def normalize(self, raw_record: dict[str, Any]) -> CanonicalListing:
        """Normalize a single raw dictionary record into a CanonicalListing."""
        return self._normalize_with_image_dir(raw_record, self._base_image_dir)

    def _get_field(self, raw_record: dict[str, Any], canonical_field: str) -> Any:
        source_col = self._schema.columns.get(canonical_field, canonical_field)
        value = raw_record.get(source_col)
        if _is_empty(value):
            return self._schema.defaults.get(canonical_field)
        return value

    def _parse_images(self, raw_images: Any, image_dir: Path | None) -> list[str]:
        if _is_empty(raw_images):
            return []

        items: list[str]
        if isinstance(raw_images, (list, tuple)):
            items = [str(x).strip() for x in raw_images if not _is_empty(x)]
        elif isinstance(raw_images, str):
            stripped = raw_images.strip()
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        items = [str(x).strip() for x in parsed if not _is_empty(x)]
                    else:
                        items = [stripped]
                except json.JSONDecodeError:
                    items = [
                        part.strip()
                        for part in stripped.split(self._schema.image_separator)
                        if part.strip()
                    ]
            else:
                sep = self._schema.image_separator
                if sep not in stripped and "," in stripped and "http" not in stripped:
                    sep = ","
                items = [part.strip() for part in stripped.split(sep) if part.strip()]
        else:
            items = [str(raw_images).strip()]

        resolved: list[str] = []
        for item in items:
            if item.startswith(("http://", "https://")):
                resolved.append(item)
                continue
            p = Path(item)
            if not p.is_absolute() and image_dir is not None:
                candidate = image_dir / p
                if candidate.exists():
                    resolved.append(str(candidate))
                    continue
            resolved.append(item)
        return resolved

    def _parse_facets(self, raw_record: dict[str, Any]) -> dict[str, Any]:
        facets: dict[str, Any] = {}
        raw_facets = self._get_field(raw_record, "facets")
        if isinstance(raw_facets, dict):
            facets.update(raw_facets)
        elif isinstance(raw_facets, str) and raw_facets.strip().startswith("{"):
            try:
                parsed = json.loads(raw_facets)
                if isinstance(parsed, dict):
                    facets.update(parsed)
            except json.JSONDecodeError:
                pass

        for col in self._schema.facet_columns:
            val = raw_record.get(col)
            if not _is_empty(val):
                facets[col] = val
        return facets

    def _normalize_with_image_dir(
        self,
        raw_record: dict[str, Any],
        image_dir: Path | None,
    ) -> CanonicalListing:
        raw_title = self._get_field(raw_record, "title")
        title = clean_title(raw_title) or "Untitled Listing"

        raw_desc = self._get_field(raw_record, "description")
        description = str(raw_desc).strip() if not _is_empty(raw_desc) else ""

        default_currency = str(self._schema.defaults.get("currency", "USD"))
        raw_price = self._get_field(raw_record, "asking_price")
        asking_price, inferred_currency = parse_price_and_currency(raw_price, default_currency)

        raw_currency = self._get_field(raw_record, "currency")
        currency = (
            str(raw_currency).strip().upper()
            if not _is_empty(raw_currency)
            else inferred_currency
        )

        raw_id = self._get_field(raw_record, "listing_id")
        if _is_empty(raw_id):
            digest = hashlib.sha256(
                f"{self.source_name}|{title}|{description}|{asking_price}".encode()
            ).hexdigest()[:12]
            listing_id = f"{self.source_name}-{digest}"
        else:
            listing_id = str(raw_id).strip()

        raw_brand = self._get_field(raw_record, "brand")
        brand = str(raw_brand).strip() if not _is_empty(raw_brand) else None

        raw_city = self._get_field(raw_record, "city")
        city = str(raw_city).strip() if not _is_empty(raw_city) else "Unknown"

        raw_category = self._get_field(raw_record, "category")
        category = str(raw_category).strip() if not _is_empty(raw_category) else "general"

        images = self._parse_images(self._get_field(raw_record, "images"), image_dir)
        condition = parse_condition(
            self._get_field(raw_record, "condition"),
            context_text=f"{title} {description}",
        )
        status = parse_status(self._get_field(raw_record, "status"))
        created_at = parse_datetime(self._get_field(raw_record, "created_at"))
        facets = self._parse_facets(raw_record)

        return CanonicalListing(
            listing_id=listing_id,
            source=self.source_name,
            title=title,
            description=description,
            images=images,
            asking_price=asking_price,
            currency=currency,
            city=city,
            category=category,
            brand=brand,
            condition=condition,
            status=status,
            facets=facets,
            created_at=created_at,
        )


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        # Handle NaN without importing math/numpy
        return value != value
    if isinstance(value, str):
        return value.strip().lower() in {"", "nan", "none", "null", "n/a"}
    return False

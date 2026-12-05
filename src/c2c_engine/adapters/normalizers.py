"""Shared normalization helpers for C2C marketplace adapters."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from c2c_engine.contracts import ConditionGrade, ListingStatus

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
}

_HINGLISH_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(urgent\s*sell|urgent\s*sale|fast\s*sell)\b", re.IGNORECASE),
    re.compile(r"\b(only\s*serious\s*buyers?|no\s*time\s*pass|no\s*timepass)\b", re.IGNORECASE),
    re.compile(r"\b(dm\s*for\s*price|price\s*negotiable|slightly\s*negotiable)\b", re.IGNORECASE),
    re.compile(r"\b(paisa\s*vasool|ekdum\s*fresh|bilkul\s*naya)\b", re.IGNORECASE),
    re.compile(r"\b(bhai|yaar|bro)\b", re.IGNORECASE),
)

_MULTI_PUNCT_RE = re.compile(r"[!*~_]{2,}")
_WHITESPACE_RE = re.compile(r"\s+")

_DEFECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "screen_crack",
        re.compile(
            r"\b(screen\s*crack|cracked\s*screen|display\s*crack|broken\s*glass|toota\s*screen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scratch",
        re.compile(r"\b(scratch(?:es|ed)?|scuff(?:s|ed)?|dent(?:s|ed)?|nishan)\b", re.IGNORECASE),
    ),
    (
        "battery_issue",
        re.compile(
            r"\b(battery\s*(?:issue|drain|dead|weak|health\s*low)|charging\s*issue)\b",
            re.IGNORECASE,
        ),
    ),
    ("water_damage", re.compile(r"\b(water\s*damage|liquid\s*damage|paani)\b", re.IGNORECASE)),
    (
        "not_working",
        re.compile(
            r"\b(not\s*working|doesn'?t\s*work|dead|for\s*parts|faulty|kharab|band\s*hai)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "missing_charger",
        re.compile(r"\b(no\s*charger|without\s*charger|charger\s*missing)\b", re.IGNORECASE),
    ),
    ("no_box", re.compile(r"\b(no\s*box|without\s*box|no\s*bill)\b", re.IGNORECASE)),
)

_SEVERE_DEFECTS = frozenset({"screen_crack", "water_damage", "not_working"})

_CONDITION_RULES: tuple[tuple[ConditionGrade, re.Pattern[str]], ...] = (
    (
        ConditionGrade.NEEDS_REPAIR,
        re.compile(
            r"\b(needs?\s*repair|for\s*parts|not\s*working|broken|cracked|dead|faulty|kharab|toota|poor\s*condition)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ConditionGrade.LIKE_NEW,
        re.compile(
            r"\b(like\s*new|brand\s*new|mint|seal\s*pack|dabba\s*pack|bilkul\s*new|ekdum\s*new|almost\s*unused|new,?\s*unused|10/10|barely\s*used)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ConditionGrade.FAIR,
        re.compile(
            r"\b(fair|average|ok\s*ok|chalta\s*hai|slightly\s*scratched|has\s*scratches|minor\s*dent|used|6/10|7/10)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ConditionGrade.GOOD,
        re.compile(
            r"\b(good|mast|accha|well\s*maintained|working\s*fine|no\s*noticeable\s*scratches|8/10|9/10)\b",
            re.IGNORECASE,
        ),
    ),
)

_STATUS_MAP: dict[str, ListingStatus] = {
    "active": ListingStatus.ACTIVE,
    "available": ListingStatus.ACTIVE,
    "live": ListingStatus.ACTIVE,
    "on_sale": ListingStatus.ACTIVE,
    "open": ListingStatus.ACTIVE,
    "sold": ListingStatus.SOLD,
    "closed": ListingStatus.SOLD,
    "purchased": ListingStatus.SOLD,
    "reserved": ListingStatus.RESERVED,
    "pending": ListingStatus.RESERVED,
    "hold": ListingStatus.RESERVED,
}


def parse_price_and_currency(
    raw_price: Any,
    default_currency: str = "USD",
) -> tuple[float, str]:
    """Extract numeric price and ISO currency code from messy price strings."""
    if raw_price is None:
        return 0.0, default_currency
    if isinstance(raw_price, (int, float)):
        return max(0.0, float(raw_price)), default_currency

    text = str(raw_price).strip()
    if not text:
        return 0.0, default_currency

    detected_currency = default_currency
    lowered = text.lower()
    for token, code in _CURRENCY_SYMBOL_MAP.items():
        if token in lowered:
            detected_currency = code
            break

    # Handle shorthand like "12.5k" or "15k"
    multiplier = 1.0
    k_match = re.search(r"(\d+(?:[.,]\d+)?)\s*k\b", lowered)
    if k_match:
        num_str = k_match.group(1).replace(",", "")
        multiplier = 1000.0
    else:
        cleaned = text.replace(",", "")
        num_match = re.search(r"\d+(?:\.\d+)?", cleaned)
        if not num_match:
            return 0.0, detected_currency
        num_str = num_match.group(0)

    try:
        value = max(0.0, float(num_str) * multiplier)
    except ValueError:
        return 0.0, detected_currency
    return value, detected_currency


def clean_title(raw_title: Any) -> str:
    """Clean messy marketplace titles while preserving product/model tokens."""
    if raw_title is None:
        return ""
    text = str(raw_title).strip()
    if not text:
        return ""

    for pattern in _HINGLISH_NOISE_PATTERNS:
        text = pattern.sub(" ", text)

    # Strip non-ASCII decorative symbols/emojis while keeping standard text
    text = re.sub(r"[^\x20-\x7E]+", " ", text)
    text = _MULTI_PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip(" -|,.:;")
    return text


def extract_defect_flags(text: str) -> list[str]:
    """Extract normalized defect flags from title/description text."""
    if not text:
        return []
    flags: list[str] = []
    for flag, pattern in _DEFECT_PATTERNS:
        if pattern.search(text):
            flags.append(flag)
    return flags


def parse_condition(
    raw_condition: Any,
    context_text: str = "",
    defects: list[str] | None = None,
) -> ConditionGrade:
    """Normalize condition text, falling back to keyword/defect inference."""
    if isinstance(raw_condition, ConditionGrade):
        return raw_condition

    cond_str = str(raw_condition).strip() if raw_condition is not None else ""
    if cond_str:
        normalized_enum = cond_str.lower().replace(" ", "_").replace("-", "_")
        for grade in ConditionGrade:
            if normalized_enum == grade.value:
                return grade
        for grade, pattern in _CONDITION_RULES:
            if pattern.search(cond_str):
                return grade

    if defects and any(d in _SEVERE_DEFECTS for d in defects):
        return ConditionGrade.NEEDS_REPAIR

    if context_text:
        for grade, pattern in _CONDITION_RULES:
            if pattern.search(context_text):
                return grade

    return ConditionGrade.GOOD


def parse_status(raw_status: Any) -> ListingStatus:
    """Normalize marketplace status string to ListingStatus."""
    if isinstance(raw_status, ListingStatus):
        return raw_status
    if raw_status is None:
        return ListingStatus.ACTIVE
    key = str(raw_status).strip().lower().replace(" ", "_").replace("-", "_")
    return _STATUS_MAP.get(key, ListingStatus.ACTIVE)


def parse_datetime(raw_dt: Any) -> datetime:
    """Parse ISO8601 string, datetime, or epoch timestamp into UTC datetime."""
    if isinstance(raw_dt, datetime):
        return raw_dt if raw_dt.tzinfo is not None else raw_dt.replace(tzinfo=UTC)
    if isinstance(raw_dt, (int, float)):
        return datetime.fromtimestamp(float(raw_dt), tz=UTC)
    if raw_dt is not None:
        text = str(raw_dt).strip()
        if text:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
    return datetime.now(UTC)

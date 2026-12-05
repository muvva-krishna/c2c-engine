"""Generate a realistic 300-listing Indian C2C dataset + 30 compound-filter queries."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

CITIES: tuple[str, ...] = ("Bengaluru", "Hyderabad", "Mumbai")

LOCALITIES: dict[str, tuple[str, ...]] = {
    "Bengaluru": ("HSR Layout", "Indiranagar", "Koramangala", "Whitefield"),
    "Hyderabad": ("Gachibowli", "Madhapur", "Jubilee Hills", "Kondapur"),
    "Mumbai": ("Bandra", "Andheri West", "Powai", "Lower Parel"),
}

MESSY_TAGS: tuple[str, ...] = (
    "urgent sale",
    "mint cond",
    "2yr old",
    "slightly used",
    "bill box available",
    "minor scratch",
    "moving out sale",
    "negotiable",
    "lightly used",
    "genuine piece",
    "no lowballers",
)

CONDITION_MULTIPLIERS: dict[str, float] = {
    "like_new": 1.00,
    "good": 0.82,
    "fair": 0.64,
    "needs_repair": 0.42,
}

CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    "chairs": (72, 118, 165),
    "monitors": (45, 58, 78),
    "phones": (88, 72, 138),
    "appliances": (62, 134, 112),
    "sneakers": (175, 86, 64),
}


@dataclass(frozen=True)
class CatalogItem:
    """Template for generating realistic C2C listings in a category/brand/model."""

    category: str
    brand: str
    model: str
    tier: str
    base_price_inr: float
    keywords: tuple[str, ...]


CATALOG: tuple[CatalogItem, ...] = (
    # Chairs
    CatalogItem(
        "chairs", "Herman Miller", "Aeron", "premium", 48000.0, ("ergonomic", "mesh", "office")
    ),
    CatalogItem(
        "chairs", "Featherlite", "Amaze", "mid", 9500.0, ("ergonomic", "work from home", "mesh")
    ),
    CatalogItem("chairs", "Ikea", "Markus", "mid", 11000.0, ("high back", "swivel", "study")),
    CatalogItem(
        "chairs", "Green Soul", "Monster", "budget", 7500.0, ("gaming", "lumbar", "recliner")
    ),
    # Monitors
    CatalogItem(
        "monitors", "Dell", "UltraSharp U2723QE", "premium", 34000.0, ("4k", "ips", "usb-c")
    ),
    CatalogItem("monitors", "LG", "UltraGear 27GP850", "mid", 22000.0, ("144hz", "qhd", "gaming")),
    CatalogItem("monitors", "Samsung", "Odyssey G5", "mid", 18500.0, ("curved", "qhd", "144hz")),
    CatalogItem("monitors", "BenQ", "GW2480", "budget", 7200.0, ("24 inch", "fhd", "eye-care")),
    # Phones
    CatalogItem(
        "phones", "Apple", "iPhone 14", "premium", 44000.0, ("128gb", "unlocked", "face id")
    ),
    CatalogItem("phones", "Samsung", "Galaxy S23", "premium", 39000.0, ("256gb", "amoled", "5g")),
    CatalogItem("phones", "OnePlus", "11R", "mid", 24000.0, ("5g", "fast charge", "128gb")),
    CatalogItem("phones", "Google", "Pixel 7a", "mid", 21500.0, ("camera", "clean android", "5g")),
    # Appliances
    CatalogItem(
        "appliances", "Dyson", "V11 Absolute", "premium", 29000.0, ("cordless", "vacuum", "hepa")
    ),
    CatalogItem(
        "appliances",
        "Bosch",
        "Serie 6 Washer",
        "premium",
        26000.0,
        ("front load", "7kg", "inverter"),
    ),
    CatalogItem(
        "appliances", "LG", "Dual Inverter AC", "mid", 23000.0, ("1.5 ton", "split", "copper")
    ),
    CatalogItem(
        "appliances",
        "Whirlpool",
        "3D Cool Fridge",
        "budget",
        13500.0,
        ("265l", "double door", "frost free"),
    ),
    # Sneakers
    CatalogItem("sneakers", "Nike", "Air Jordan 1", "premium", 11500.0, ("uk9", "high top", "og")),
    CatalogItem("sneakers", "Adidas", "Ultraboost 22", "mid", 6800.0, ("uk8", "running", "boost")),
    CatalogItem("sneakers", "New Balance", "550", "mid", 7400.0, ("uk9", "retro", "leather")),
    CatalogItem("sneakers", "Puma", "RS-X", "budget", 4200.0, ("uk8", "chunky", "casual")),
)


def _render_synthetic_image(
    out_path: Path,
    category: str,
    brand: str,
    model: str,
    variant: int,
    rng: random.Random,
) -> None:
    """Create a lightweight deterministic 128x128 PNG representing the listing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_rgb = CATEGORY_COLORS.get(category, (100, 100, 100))
    jitter = rng.randint(-20, 20)
    bg = tuple(max(15, min(240, c + jitter)) for c in base_rgb)
    img = Image.new("RGB", (128, 128), color=bg)
    draw = ImageDraw.Draw(img)

    # Distinct geometric motif per variant/view
    accent = (
        max(0, 255 - bg[0]),
        max(0, 255 - bg[1]),
        max(0, 255 - bg[2]),
    )
    if variant == 0:
        draw.rectangle([18, 22, 110, 96], outline=accent, width=3)
    else:
        draw.ellipse([24, 24, 104, 104], outline=accent, width=3)

    label = f"{category[:4].upper()}\n{brand[:8]}\n{model[:10]}"
    draw.text((24, 40), label, fill=(245, 245, 245))
    img.save(out_path, format="PNG")


def _build_title(item: CatalogItem, locality: str, rng: random.Random) -> str:
    tag1 = rng.choice(MESSY_TAGS)
    tag2 = rng.choice(MESSY_TAGS)
    style = rng.randint(0, 3)
    if style == 0:
        return f"{item.brand} {item.model} - {tag1} ({locality})"
    if style == 1:
        return f"{tag1.upper()}! {item.brand} {item.model} {rng.choice(item.keywords)}"
    if style == 2:
        return f"{item.model} by {item.brand}, {tag2}, pickup {locality}"
    return f"Used {item.brand} {item.model} {tag1} {tag2}"


def generate_dataset(
    out_dir: Path | str,
    *,
    num_listings: int = 300,
    num_queries: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic Indian C2C listings, PIL images, and compound-filter queries."""
    rng = random.Random(seed)
    target_dir = Path(out_dir)
    images_dir = target_dir / "images"
    target_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Cache 2 synthetic images per (category, brand, model) to keep generation fast
    template_images: dict[tuple[str, str, str], list[str]] = {}
    for item in CATALOG:
        slug = f"{item.category}_{item.brand}_{item.model}".lower().replace(" ", "_")
        paths: list[str] = []
        for variant in (0, 1):
            img_path = images_dir / f"{slug}_v{variant}.png"
            _render_synthetic_image(img_path, item.category, item.brand, item.model, variant, rng)
            paths.append(str(Path("images") / img_path.name))
        template_images[(item.category, item.brand, item.model)] = paths

    base_time = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    conditions = ("like_new", "good", "good", "fair", "needs_repair")
    listings: list[dict[str, Any]] = []

    for idx in range(num_listings):
        item = CATALOG[idx % len(CATALOG)]
        city = CITIES[idx % len(CITIES)]
        locality = rng.choice(LOCALITIES[city])
        condition = rng.choice(conditions)
        # Exactly 20% sold, distributed evenly across all catalog items
        status = "sold" if ((idx + idx // len(CATALOG)) % 5 == 0) else "active"

        mult = CONDITION_MULTIPLIERS[condition]
        noise = rng.uniform(0.90, 1.12)
        has_defect = condition in {"fair", "needs_repair"}
        defect_mult = 0.88 if has_defect else 1.0
        asking_price = round(item.base_price_inr * mult * defect_mult * noise, -1)

        # Deliberate price outliers (~8% of listings)
        is_outlier = idx % 13 == 3
        if is_outlier:
            asking_price = round(asking_price * (2.8 if idx % 2 == 0 else 0.28), -1)

        defect_note = (
            "minor scratch on frame" if condition in {"fair", "needs_repair"} else "clean condition"
        )
        # ~20% realistic incomplete C2C listings (missing brand/images/model in title)
        is_incomplete = (idx % 5 == 4) and not is_outlier
        if is_incomplete:
            title = f"Used {item.category} - {rng.choice(MESSY_TAGS)} ({locality})"
            description = f"{item.category} in {city} {locality}. {defect_note}."
            imgs: list[str] = []
            brand_val: str | None = None
        else:
            title = _build_title(item, locality, rng)
            description = (
                f"{item.brand} {item.model} ({item.category}) in {city} {locality}. "
                f"Features: {', '.join(item.keywords)}. Condition note: {defect_note}. "
                f"Tier: {item.tier}."
            )
            imgs = template_images[(item.category, item.brand, item.model)]
            brand_val = item.brand
        created_at = (base_time + timedelta(hours=idx * 3)).isoformat()

        listings.append(
            {
                "listing_id": f"syn_{idx + 1:04d}",
                "source": "synthetic_c2c",
                "title": title,
                "description": description,
                "images": imgs,
                "asking_price": float(asking_price),
                "currency": "INR",
                "city": city,
                "category": item.category,
                "brand": brand_val,
                "condition": condition,
                "status": status,
                "facets": {
                    "tier": item.tier,
                    "model": item.model,
                    "locality": locality,
                    "is_outlier": is_outlier,
                },
                "created_at": created_at,
            }
        )

    listings_path = target_dir / "listings.jsonl"
    with listings_path.open("w", encoding="utf-8") as handle:
        for row in listings:
            handle.write(json.dumps(row) + "\n")

    # Build 30 compound-filter ground-truth queries
    queries: list[dict[str, Any]] = []
    q_idx = 0
    attempts = 0
    while len(queries) < num_queries and attempts < num_queries * 30:
        attempts += 1
        item = CATALOG[(q_idx + attempts) % len(CATALOG)]
        city = CITIES[(q_idx + attempts) % len(CITIES)]
        target_cond = ("good", "like_new", "fair")[attempts % 3]
        max_price = round(item.base_price_inr * 1.10, -2)

        filters: dict[str, Any] = {
            "category": item.category,
            "city": city,
            "status": "active",
            "condition": target_cond,
            "asking_price": {"lte": float(max_price)},
        }
        if q_idx % 3 == 0:
            filters["brand"] = item.brand

        relevant_ids = [
            row["listing_id"]
            for row in listings
            if row["category"] == item.category
            and row["city"] == city
            and row["status"] == "active"
            and row["condition"] == target_cond
            and float(row["asking_price"]) <= float(max_price)
            and (row["brand"] == item.brand if "brand" in filters else True)
            and row["facets"]["model"] == item.model
        ]
        if not relevant_ids:
            relevant_ids = [
                row["listing_id"]
                for row in listings
                if row["category"] == item.category
                and row["city"] == city
                and row["status"] == "active"
                and row["condition"] == target_cond
                and float(row["asking_price"]) <= float(max_price)
                and (row["brand"] == item.brand if "brand" in filters else True)
            ]
        if not relevant_ids:
            continue

        q_idx += 1
        rep_img = template_images[(item.category, item.brand, item.model)][0]
        queries.append(
            {
                "query_id": f"q_{q_idx:03d}",
                "text": f"{item.category} {item.brand} {item.model}",
                "image_path": str(target_dir / rep_img),
                "filters": filters,
                "top_k": 5,
                "relevant_ids": relevant_ids,
            }
        )

    queries_path = target_dir / "queries.jsonl"
    with queries_path.open("w", encoding="utf-8") as handle:
        for q in queries:
            handle.write(json.dumps(q) + "\n")

    return {
        "listings_path": str(listings_path),
        "queries_path": str(queries_path),
        "num_listings": len(listings),
        "num_sold": sum(1 for r in listings if r["status"] == "sold"),
        "num_queries": len(queries),
    }


def main() -> None:
    """CLI entrypoint for generating the synthetic C2C benchmark dataset."""
    parser = argparse.ArgumentParser(description="Generate synthetic Indian C2C dataset.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/inbox/synthetic_c2c"),
        help="Output directory for listings.jsonl, queries.jsonl, and images/",
    )
    parser.add_argument("--num-listings", type=int, default=300)
    parser.add_argument("--num-queries", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = generate_dataset(
        args.out,
        num_listings=args.num_listings,
        num_queries=args.num_queries,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

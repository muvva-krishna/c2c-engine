"""Unified Typer CLI for C2C Unifying Engine: ingest, search, price, bench, run-all."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from c2c_engine.adapters import (
    CircleStoreAdapter,
    GenericTabularAdapter,
    MerRecAdapter,
)
from c2c_engine.config import QdrantConfig
from c2c_engine.contracts import (
    CanonicalListing,
    ConditionGrade,
    EncodedListing,
    ListingStatus,
    MarketplaceAdapter,
    MultiViewEncoder,
    SearchQuery,
)
from c2c_engine.encoders import BM25SparseEncoder, MockEncoder, SigLIP2Encoder
from c2c_engine.eval.harness import EvalQuery, EvaluationHarness, load_eval_queries
from c2c_engine.pricing.llp_pricer import LLPCompPricer
from c2c_engine.quantizer.rqvae import RQVAEQuantizer, fuse_multiview_vectors
from c2c_engine.retrieval.qdrant_index import QdrantAdaptiveIndex

app = typer.Typer(
    name="c2c",
    help="C2C Unifying Engine: multi-view retrieval, semantic IDs, pricing, and evaluation.",
    no_args_is_help=True,
)
console = Console()

EncoderKind = Literal["mock", "siglip2"]
AdapterKind = Literal["auto", "generic", "circlestore", "merrec"]
RetrievalModeArg = Literal[
    "auto",
    "plain_hnsw",
    "post_filter",
    "post_filter_5x",
    "bm25_only",
    "filterable_hnsw",
    "acorn",
]


def _resolve_input_files(input_path: Path) -> tuple[Path, Path | None]:
    """Resolve a raw file or inbox directory into (listings_file, optional_queries_file)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        sibling_queries = input_path.parent / "queries.jsonl"
        return input_path, sibling_queries if sibling_queries.exists() else None

    for candidate in ("listings.jsonl", "listings.csv", "listings.ndjson"):
        cand_path = input_path / candidate
        if cand_path.exists():
            queries_path = input_path / "queries.jsonl"
            return cand_path, queries_path if queries_path.exists() else None

    data_files = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jsonl", ".ndjson", ".csv"}
        and p.name != "queries.jsonl"
    )
    if not data_files:
        raise typer.BadParameter(f"No .jsonl or .csv listing files found in {input_path}")
    queries_path = input_path / "queries.jsonl"
    return data_files[0], queries_path if queries_path.exists() else None


def _build_adapter(
    *,
    source: str,
    adapter_kind: AdapterKind,
    schema: Path | None,
    base_image_dir: Path,
) -> MarketplaceAdapter:
    resolved = adapter_kind
    if resolved == "auto":
        lower = source.lower()
        if lower == "circlestore":
            resolved = "circlestore"
        elif lower == "merrec":
            resolved = "merrec"
        else:
            resolved = "generic"

    if resolved == "circlestore":
        return CircleStoreAdapter(schema_map=schema, base_image_dir=base_image_dir)
    if resolved == "merrec":
        return MerRecAdapter(schema_map=schema, base_image_dir=base_image_dir)
    return GenericTabularAdapter(
        schema_map=schema,
        source_name=source,
        base_image_dir=base_image_dir,
    )


def _build_encoder(
    encoder_kind: EncoderKind,
    sparse_encoder: BM25SparseEncoder | None = None,
) -> MultiViewEncoder:
    if encoder_kind == "mock":
        return MockEncoder(sparse_encoder=sparse_encoder)
    if encoder_kind == "siglip2":
        return SigLIP2Encoder(sparse_encoder=sparse_encoder)
    raise typer.BadParameter(f"Unsupported encoder '{encoder_kind}'. Use 'mock' or 'siglip2'.")


def _build_qdrant_config(
    *,
    source: str,
    qdrant_url: str | None,
    qdrant_path: str | None,
    collection: str | None,
) -> QdrantConfig:
    col_name = collection or f"c2c_{source}"
    if qdrant_url is not None:
        return QdrantConfig(url=qdrant_url, path=None, collection_name=col_name)
    return QdrantConfig(url=None, path=qdrant_path or ":memory:", collection_name=col_name)


def _encode_and_quantize(
    listings: list[CanonicalListing],
    encoder_kind: EncoderKind,
) -> tuple[MultiViewEncoder, RQVAEQuantizer, list[EncodedListing]]:
    corpus = [
        f"{item.category} {item.brand or ''} {item.title} {item.description}".strip()
        for item in listings
    ]
    sparse_encoder = BM25SparseEncoder().fit(corpus)
    encoder = _build_encoder(encoder_kind, sparse_encoder=sparse_encoder)
    raw_encoded = encoder.encode_batch(listings)

    fused = [
        fuse_multiview_vectors(e.primary_image_vec, e.secondary_image_vec, e.text_vec)
        for e in raw_encoded
    ]
    codebook_size = max(4, min(12, len(listings) // 25))
    quantizer = RQVAEQuantizer(codebook_size=codebook_size, epochs=25, random_state=42)
    quantizer.fit(fused)
    sem_ids = quantizer.encode_batch(fused)
    quantizer.build_prefix_index(
        [(item.listing_id, sid) for item, sid in zip(listings, sem_ids, strict=True)]
    )
    encoded = [
        enc.model_copy(update={"semantic_id": sid})
        for enc, sid in zip(raw_encoded, sem_ids, strict=True)
    ]
    return encoder, quantizer, encoded


def _parse_filters(filter_items: list[str], filters_json: str | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    if filters_json:
        loaded = json.loads(filters_json)
        if not isinstance(loaded, dict):
            raise typer.BadParameter("--filters-json must decode to a JSON object.")
        parsed.update(loaded)
    for item in filter_items:
        if "=" not in item:
            raise typer.BadParameter(f"Filter '{item}' must be in key=value format.")
        key, val = item.split("=", 1)
        parsed[key.strip()] = val.strip()
    return parsed


@app.command()
def ingest(
    input: Annotated[
        Path, typer.Option("--input", help="Path to inbox folder or .csv/.jsonl file.")
    ],
    source: Annotated[str, typer.Option("--source", help="Marketplace source name.")] = "custom",
    adapter: Annotated[AdapterKind, typer.Option("--adapter", help="Adapter preset.")] = "auto",
    schema: Annotated[
        Path | None, typer.Option("--schema", help="Optional YAML schema map.")
    ] = None,
    encoder: Annotated[EncoderKind, typer.Option("--encoder", help="Encoder backend.")] = "mock",
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Qdrant server URL.")
    ] = None,
    qdrant_path: Annotated[
        str | None, typer.Option("--qdrant-path", help="Local Qdrant storage path.")
    ] = ".cache/qdrant",
    collection: Annotated[
        str | None, typer.Option("--collection", help="Qdrant collection name.")
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Artifact cache directory.")
    ] = Path(".cache"),
) -> None:
    """Ingest raw C2C listings, fit RQ-VAE Semantic IDs, and upsert into Qdrant."""
    listings_file, _ = _resolve_input_files(input)
    adapter_obj = _build_adapter(
        source=source,
        adapter_kind=adapter,
        schema=schema,
        base_image_dir=listings_file.parent,
    )
    listings = adapter_obj.load_listings(str(listings_file))
    if not listings:
        console.print("[yellow]No listings found to ingest.[/yellow]")
        raise typer.Exit(code=1)

    enc_obj, quantizer, encoded = _encode_and_quantize(listings, encoder)
    q_cfg = _build_qdrant_config(
        source=source,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        collection=collection,
    )
    index = QdrantAdaptiveIndex(q_cfg)
    index.ensure_collection()
    index.upsert(listings, encoded)

    cache_dir.mkdir(parents=True, exist_ok=True)
    quantizer_path = cache_dir / f"quantizer_{source}.pt"
    quantizer.save(quantizer_path)
    sparse_enc = getattr(enc_obj, "sparse_encoder", None)
    if isinstance(sparse_enc, BM25SparseEncoder):
        (cache_dir / f"bm25_{source}.json").write_text(sparse_enc.to_json(), encoding="utf-8")

    console.print(
        f"[green]Ingested {len(listings)} listings[/green] from [bold]{listings_file}[/bold] "
        f"into collection [bold]{q_cfg.collection_name}[/bold] "
        f"(quantizer saved to {quantizer_path})."
    )


@app.command()
def search(
    text: Annotated[str | None, typer.Option("--text", help="Text query.")] = None,
    image: Annotated[str | None, typer.Option("--image", help="Optional query image path.")] = None,
    source: Annotated[str, typer.Option("--source", help="Marketplace source name.")] = "custom",
    filter_kv: Annotated[
        list[str] | None, typer.Option("--filter", help="Filter in key=value format.")
    ] = None,
    filters_json: Annotated[
        str | None, typer.Option("--filters-json", help="JSON object of filters.")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Number of results to return.")] = 5,
    mode: Annotated[RetrievalModeArg, typer.Option("--mode", help="Retrieval mode.")] = "auto",
    encoder: Annotated[EncoderKind, typer.Option("--encoder", help="Encoder backend.")] = "mock",
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Qdrant server URL.")
    ] = None,
    qdrant_path: Annotated[
        str | None, typer.Option("--qdrant-path", help="Local Qdrant storage path.")
    ] = ".cache/qdrant",
    collection: Annotated[
        str | None, typer.Option("--collection", help="Qdrant collection name.")
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Artifact cache directory.")
    ] = Path(".cache"),
) -> None:
    """Search an ingested Qdrant collection with hybrid multi-view retrieval."""
    if not text and not image:
        raise typer.BadParameter("Provide at least one of --text or --image.")

    bm25_path = cache_dir / f"bm25_{source}.json"
    sparse_enc = (
        BM25SparseEncoder.from_json(bm25_path.read_text(encoding="utf-8"))
        if bm25_path.exists()
        else BM25SparseEncoder()
    )
    enc_obj = _build_encoder(encoder, sparse_encoder=sparse_enc)

    text_vec = enc_obj.encode_text(text) if text else None
    image_vec = enc_obj.encode_image(image) if image else None
    sp_idx, sp_val = sparse_enc.encode(text) if text else ([], [])

    filters = _parse_filters(filter_kv or [], filters_json)
    query = SearchQuery(
        text=text,
        image_path=image,
        filters=filters,
        top_k=top_k,
        retrieval_mode=mode,
    )
    q_cfg = _build_qdrant_config(
        source=source,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        collection=collection,
    )
    index = QdrantAdaptiveIndex(q_cfg)
    hits = index.search(
        query,
        query_text_vec=text_vec,
        query_image_vec=image_vec,
        sparse_indices=sp_idx or None,
        sparse_values=sp_val or None,
    )

    table = Table(title=f"Search Results ({q_cfg.collection_name}, mode={mode})")
    table.add_column("Rank", justify="right")
    table.add_column("ID")
    table.add_column("Title")
    table.add_column("City")
    table.add_column("Price", justify="right")
    table.add_column("Status")
    table.add_column("Score", justify="right")
    for hit in hits:
        item = hit.listing
        table.add_row(
            str(hit.rank),
            item.listing_id,
            item.title[:48],
            item.city,
            f"{item.asking_price:.0f} {item.currency}",
            str(item.status),
            f"{hit.score:.4f}",
        )
    console.print(table)


@app.command()
def price(
    title: Annotated[str, typer.Option("--title", help="Listing title to price.")],
    category: Annotated[str, typer.Option("--category", help="Item category.")],
    brand: Annotated[str | None, typer.Option("--brand", help="Item brand.")] = None,
    city: Annotated[str, typer.Option("--city", help="Listing city.")] = "Bengaluru",
    condition: Annotated[
        ConditionGrade, typer.Option("--condition", help="Condition grade.")
    ] = ConditionGrade.GOOD,
    asking_price: Annotated[
        float, typer.Option("--asking-price", help="Seller asking price.")
    ] = 0.0,
    description: Annotated[str, typer.Option("--description", help="Item description.")] = "",
    source: Annotated[str, typer.Option("--source", help="Marketplace source name.")] = "custom",
    encoder: Annotated[EncoderKind, typer.Option("--encoder", help="Encoder backend.")] = "mock",
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Qdrant server URL.")
    ] = None,
    qdrant_path: Annotated[
        str | None, typer.Option("--qdrant-path", help="Local Qdrant storage path.")
    ] = ".cache/qdrant",
    collection: Annotated[
        str | None, typer.Option("--collection", help="Qdrant collection name.")
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Artifact cache directory.")
    ] = Path(".cache"),
) -> None:
    """Estimate comparable-based price range and abstention decision for a listing."""
    from datetime import UTC, datetime

    bm25_path = cache_dir / f"bm25_{source}.json"
    sparse_enc = (
        BM25SparseEncoder.from_json(bm25_path.read_text(encoding="utf-8"))
        if bm25_path.exists()
        else BM25SparseEncoder()
    )
    enc_obj = _build_encoder(encoder, sparse_encoder=sparse_enc)

    quantizer_path = cache_dir / f"quantizer_{source}.pt"
    quantizer = RQVAEQuantizer.load(quantizer_path) if quantizer_path.exists() else None

    q_cfg = _build_qdrant_config(
        source=source,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        collection=collection,
    )
    index = QdrantAdaptiveIndex(q_cfg)
    pricer = LLPCompPricer(index=index, encoder=enc_obj, quantizer=quantizer)

    target = CanonicalListing(
        listing_id="cli_target",
        source=source,
        title=title,
        description=description or title,
        asking_price=asking_price,
        currency="INR",
        city=city,
        category=category,
        brand=brand,
        condition=condition,
        status=ListingStatus.ACTIVE,
        created_at=datetime.now(UTC),
    )
    result = pricer.price(target)
    console.print_json(result.model_dump_json(indent=2))


@app.command()
def bench(
    input: Annotated[
        Path, typer.Option("--input", help="Path to inbox folder or .csv/.jsonl file.")
    ],
    source: Annotated[str, typer.Option("--source", help="Marketplace source name.")] = "custom",
    adapter: Annotated[AdapterKind, typer.Option("--adapter", help="Adapter preset.")] = "auto",
    schema: Annotated[
        Path | None, typer.Option("--schema", help="Optional YAML schema map.")
    ] = None,
    queries: Annotated[
        Path | None, typer.Option("--queries", help="Optional ground-truth queries.jsonl.")
    ] = None,
    encoder: Annotated[EncoderKind, typer.Option("--encoder", help="Encoder backend.")] = "mock",
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Qdrant server URL.")
    ] = None,
    qdrant_path: Annotated[
        str | None, typer.Option("--qdrant-path", help="Local Qdrant storage path.")
    ] = None,
    collection: Annotated[
        str | None, typer.Option("--collection", help="Qdrant collection name.")
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Output directory for benchmark reports.")
    ] = Path("reports"),
) -> None:
    """Run all 3 benchmark suites on an input dataset and export Markdown + JSON reports."""
    run_all(
        source=source,
        input=input,
        adapter=adapter,
        schema=schema,
        queries=queries,
        encoder=encoder,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        collection=collection,
        out=out,
    )


@app.command("run-all")
def run_all(
    input: Annotated[
        Path, typer.Option("--input", help="Path to raw inbox folder or .csv/.jsonl file.")
    ],
    source: Annotated[str, typer.Option("--source", help="Marketplace source name.")] = "custom",
    adapter: Annotated[AdapterKind, typer.Option("--adapter", help="Adapter preset.")] = "auto",
    schema: Annotated[
        Path | None, typer.Option("--schema", help="Optional YAML schema map.")
    ] = None,
    queries: Annotated[
        Path | None, typer.Option("--queries", help="Optional ground-truth queries.jsonl.")
    ] = None,
    encoder: Annotated[EncoderKind, typer.Option("--encoder", help="Encoder backend.")] = "mock",
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Qdrant server URL.")
    ] = None,
    qdrant_path: Annotated[
        str | None, typer.Option("--qdrant-path", help="Local Qdrant storage path.")
    ] = None,
    collection: Annotated[
        str | None, typer.Option("--collection", help="Qdrant collection name.")
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Output directory for benchmark reports.")
    ] = Path("reports"),
) -> None:
    """One-shot pipeline: ingest raw inbox -> encode -> quantize -> index -> benchmark -> export."""
    listings_file, discovered_queries = _resolve_input_files(input)
    adapter_obj = _build_adapter(
        source=source,
        adapter_kind=adapter,
        schema=schema,
        base_image_dir=listings_file.parent,
    )
    listings = adapter_obj.load_listings(str(listings_file))
    if not listings:
        console.print("[red]No listings loaded; aborting.[/red]")
        raise typer.Exit(code=1)

    enc_obj, quantizer, encoded = _encode_and_quantize(listings, encoder)
    q_cfg = _build_qdrant_config(
        source=source,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        collection=collection,
    )
    index = QdrantAdaptiveIndex(q_cfg)
    index.ensure_collection()
    index.upsert(listings, encoded)

    queries_file = queries or discovered_queries
    eval_queries: list[EvalQuery] | None = (
        load_eval_queries(queries_file) if queries_file is not None else None
    )

    harness = EvaluationHarness(qdrant_config=q_cfg)
    result = harness.run_all(
        source_name=source,
        listings=listings,
        encoder=enc_obj,
        quantizer=quantizer,
        index=index,
        encoded_listings=encoded,
        queries=eval_queries,
    )
    md_path, json_path = harness.export_reports(result, out)

    table = Table(title=f"Suite A Retrieval Summary ({source})")
    table.add_column("Mode")
    table.add_column("Recall@5", justify="right")
    table.add_column("MRR@5", justify="right")
    table.add_column("Zero-Result", justify="right")
    table.add_column("P95 (ms)", justify="right")
    for row in result.suite_a:
        table.add_row(
            row.retrieval_mode,
            f"{row.recall_at_5:.4f}",
            f"{row.mrr_at_5:.4f}",
            f"{row.zero_result_rate:.4f}",
            f"{row.p95_latency_ms:.2f}",
        )
    console.print(table)
    console.print(
        f"[green]Benchmark complete.[/green] "
        f"Markdown: [bold]{md_path}[/bold] | JSON: [bold]{json_path}[/bold]"
    )


if __name__ == "__main__":
    app()

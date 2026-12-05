"""Fast deterministic semantic-preserving mock encoder for tests and offline runs."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from c2c_engine.contracts import CanonicalListing, EncodedListing
from c2c_engine.encoders.sparse import BM25SparseEncoder, tokenize_sparse


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return [0.0] * int(vec.shape[0])
    normalized = vec / norm
    return [float(x) for x in normalized.tolist()]


def _project_tokens(tokens: Sequence[str], dim: int, projections_per_token: int = 8) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec

    step_weight = 1.0 / math.sqrt(float(projections_per_token))
    for idx, tok in enumerate(tokens):
        _accumulate_token(vec, tok, dim, projections_per_token, step_weight)
        if idx + 1 < len(tokens):
            bigram = f"{tok}_{tokens[idx + 1]}"
            _accumulate_token(vec, bigram, dim, projections_per_token, step_weight * 0.5)
    return vec


def _accumulate_token(
    vec: np.ndarray,
    token: str,
    dim: int,
    projections_per_token: int,
    weight: float,
) -> None:
    # 32-byte sha256 gives 8 independent 4-byte chunks for deterministic signed projections
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    for i in range(projections_per_token):
        chunk = int.from_bytes(digest[i * 4 : (i + 1) * 4], "little")
        bucket = (chunk >> 1) % dim
        sign = 1.0 if (chunk & 1) == 0 else -1.0
        vec[bucket] += sign * weight


class MockEncoder:
    """Fast (<5ms), deterministic 768-dim L2-normalized semantic-preserving hash encoder."""

    def __init__(
        self,
        vector_dim: int = 768,
        sparse_encoder: BM25SparseEncoder | None = None,
    ) -> None:
        if vector_dim < 1:
            raise ValueError("vector_dim must be >= 1")
        self.vector_dim = vector_dim
        self.sparse_encoder = sparse_encoder or BM25SparseEncoder()

    def encode_text(self, text: str) -> list[float]:
        """Encode text into a deterministic L2-normalized vector."""
        tokens = tokenize_sparse(text)
        vec = _project_tokens(tokens, self.vector_dim)
        return _l2_normalize(vec)

    def encode_image(self, image_path: str) -> list[float]:
        """Encode an image path deterministically using filename/path tokens."""
        stripped = image_path.strip()
        if not stripped:
            return [0.0] * self.vector_dim
        stem = Path(stripped).stem
        tokens = tokenize_sparse(stem) or tokenize_sparse(stripped)
        vec = _project_tokens(tokens, self.vector_dim)
        return _l2_normalize(vec)

    def encode_listing(self, listing: CanonicalListing) -> EncodedListing:
        """Encode a CanonicalListing into multi-view dense and sparse vectors."""
        full_text = " ".join(
            part
            for part in (listing.category, listing.brand or "", listing.title, listing.description)
            if part
        )
        text_vec = self.encode_text(full_text)

        if listing.images:
            primary_image_vec = self.encode_image(listing.images[0])
        else:
            primary_image_vec = [0.0] * self.vector_dim

        if len(listing.images) > 1:
            sec_vecs = [
                np.asarray(self.encode_image(img), dtype=np.float32)
                for img in listing.images[1:]
                if img.strip()
            ]
            if sec_vecs:
                mean_vec = np.mean(sec_vecs, axis=0)
                secondary_image_vec = _l2_normalize(mean_vec)
            else:
                secondary_image_vec = [0.0] * self.vector_dim
        else:
            secondary_image_vec = [0.0] * self.vector_dim

        sparse_indices, sparse_values = self.sparse_encoder.encode(full_text)

        return EncodedListing(
            listing_id=listing.listing_id,
            primary_image_vec=primary_image_vec,
            secondary_image_vec=secondary_image_vec,
            text_vec=text_vec,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
        )

    def encode_batch(self, listings: Sequence[CanonicalListing]) -> list[EncodedListing]:
        """Encode a sequence of listings."""
        return [self.encode_listing(item) for item in listings]

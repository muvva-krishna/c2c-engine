"""SigLIP 2 multi-view encoder with lazy model loading and .npz disk caching."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from c2c_engine.contracts import CanonicalListing, EncodedListing
from c2c_engine.encoders.sparse import BM25SparseEncoder

_DEFAULT_MODEL_NAME = "google/siglip2-base-patch16-256"


def _l2_normalize_np(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return [0.0] * int(vec.shape[0])
    return [float(x) for x in (vec / norm).tolist()]


def _extract_feature_vector(features: Any) -> np.ndarray:
    """Extract 1D float32 numpy vector from Tensor or BaseModelOutputWithPooling."""
    if hasattr(features, "pooler_output") and features.pooler_output is not None:
        tensor = features.pooler_output[0]
    elif hasattr(features, "last_hidden_state"):
        tensor = features.last_hidden_state[0].mean(dim=0)
    else:
        tensor = features[0]
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)


def _safe_id(listing_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", listing_id).strip("_") or "listing"


def compute_cache_hash(text: str, image_paths: Sequence[str]) -> str:
    """Compute deterministic sha256(text + image_paths) key for disk caching."""
    payload = text + "|" + "|".join(image_paths)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SigLIP2Encoder:
    """Lazy-loading SigLIP 2 encoder with .npz disk caching and zero-vector fallbacks."""

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL_NAME,
        cache_dir: Path | str = Path(".cache/embeddings"),
        vector_dim: int = 768,
        device: str = "auto",
        sparse_encoder: BM25SparseEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.vector_dim = vector_dim
        self.device = device
        self.sparse_encoder = sparse_encoder or BM25SparseEncoder()

        self._model: Any = None
        self._processor: Any = None
        self._resolved_device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import AutoModel, AutoProcessor

        if self.device == "auto":
            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._resolved_device = self.device

        processor_cls: Any = AutoProcessor
        model_cls: Any = AutoModel
        self._processor = processor_cls.from_pretrained(self.model_name)
        self._model = model_cls.from_pretrained(self.model_name)
        self._model.to(self._resolved_device)
        self._model.eval()

    def _zero_vec(self) -> list[float]:
        return [0.0] * self.vector_dim

    def _cache_path(self, listing_id: str, content_hash: str) -> Path:
        return self.cache_dir / f"{_safe_id(listing_id)}_{content_hash}.npz"

    def encode_text(self, text: str) -> list[float]:
        """Encode text into an L2-normalized 768-dim SigLIP 2 embedding."""
        stripped = text.strip()
        if not stripped:
            return self._zero_vec()

        import torch

        self._ensure_loaded()
        inputs = self._processor(
            text=[stripped],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._resolved_device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        vec = _extract_feature_vector(features)
        return _l2_normalize_np(vec)

    def encode_image(self, image_path: str) -> list[float]:
        """Encode a local image into an L2-normalized 768-dim vector; zero-vector if missing."""
        stripped = image_path.strip()
        if not stripped:
            return self._zero_vec()

        path = Path(stripped)
        if not path.is_file():
            return self._zero_vec()

        try:
            from PIL import Image

            with Image.open(path) as img:
                rgb_image = img.convert("RGB")
        except OSError:
            return self._zero_vec()

        import torch

        self._ensure_loaded()
        inputs = self._processor(images=rgb_image, return_tensors="pt")
        inputs = {k: v.to(self._resolved_device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        vec = _extract_feature_vector(features)
        return _l2_normalize_np(vec)

    def encode_listing(self, listing: CanonicalListing) -> EncodedListing:
        """Encode a listing using disk cache keyed by (listing_id, sha256(text + image_paths))."""
        text = f"{listing.title} {listing.description}".strip()
        content_hash = compute_cache_hash(text, listing.images)
        cache_file = self._cache_path(listing.listing_id, content_hash)

        sparse_indices, sparse_values = self.sparse_encoder.encode(text)

        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as data:
                return EncodedListing(
                    listing_id=listing.listing_id,
                    primary_image_vec=[float(x) for x in data["primary_image_vec"].tolist()],
                    secondary_image_vec=[float(x) for x in data["secondary_image_vec"].tolist()],
                    text_vec=[float(x) for x in data["text_vec"].tolist()],
                    sparse_indices=sparse_indices,
                    sparse_values=sparse_values,
                )

        text_vec = self.encode_text(text)
        primary_image_vec = (
            self.encode_image(listing.images[0]) if listing.images else self._zero_vec()
        )

        if len(listing.images) > 1:
            sec_vecs = []
            for img_path in listing.images[1:]:
                vec = np.asarray(self.encode_image(img_path), dtype=np.float32)
                if float(np.linalg.norm(vec)) > 1e-12:
                    sec_vecs.append(vec)
            if sec_vecs:
                secondary_image_vec = _l2_normalize_np(np.mean(sec_vecs, axis=0))
            else:
                secondary_image_vec = self._zero_vec()
        else:
            secondary_image_vec = self._zero_vec()

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file,
            primary_image_vec=np.asarray(primary_image_vec, dtype=np.float32),
            secondary_image_vec=np.asarray(secondary_image_vec, dtype=np.float32),
            text_vec=np.asarray(text_vec, dtype=np.float32),
        )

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

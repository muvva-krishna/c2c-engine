"""Configuration models for c2c_engine."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class QdrantConfig(BaseModel):
    """Settings for Qdrant local or remote vector storage."""

    model_config = ConfigDict(frozen=True)

    url: str | None = None
    path: str | None = ":memory:"
    collection_name: str = "c2c_listings"
    vector_dim: int = Field(default=768, ge=1)
    full_scan_threshold: int = Field(default=10, ge=1)
    indexing_threshold: int = Field(default=10, ge=1)
    acorn_max_selectivity: float = Field(default=0.4, gt=0.0, le=1.0)


class EncoderConfig(BaseModel):
    """Settings for multi-view SigLIP 2 or mock encoders."""

    model_config = ConfigDict(frozen=True)

    model_name: str = "google/siglip2-base-patch16-256"
    use_mock: bool = False
    cache_dir: Path = Path(".cache/embeddings")
    vector_dim: int = Field(default=768, ge=1)
    device: str = "auto"


class QuantizerConfig(BaseModel):
    """Settings for 3-level residual semantic ID quantization."""

    model_config = ConfigDict(frozen=True)

    codebook_size: int = Field(default=256, ge=2)
    num_levels: int = Field(default=3, ge=1)
    random_state: int = 42


class PricingConfig(BaseModel):
    """Settings for comparable-based pricing and abstention thresholds."""

    model_config = ConfigDict(frozen=True)

    min_comps_for_auto: int = Field(default=3, ge=1)
    auto_confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    evidence_confidence_threshold: float = Field(default=0.4, ge=0.0, le=1.0)


class EngineConfig(BaseModel):
    """Top-level configuration for the C2C Unifying Engine."""

    model_config = ConfigDict(frozen=True)

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    quantizer: QuantizerConfig = Field(default_factory=QuantizerConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> EngineConfig:
        """Load EngineConfig from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw or {})

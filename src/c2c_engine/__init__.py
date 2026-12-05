"""C2C Unifying Engine package."""

from c2c_engine.config import (
    EncoderConfig,
    EngineConfig,
    PricingConfig,
    QdrantConfig,
    QuantizerConfig,
)
from c2c_engine.contracts import (
    BenchmarkReport,
    CanonicalListing,
    CompPricer,
    CompPricingResult,
    ConditionGrade,
    EncodedListing,
    HybridVectorIndex,
    ListingStatus,
    MarketplaceAdapter,
    MultiViewEncoder,
    SearchHit,
    SearchQuery,
    SemanticIDQuantizer,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BenchmarkReport",
    "CanonicalListing",
    "CompPricer",
    "CompPricingResult",
    "ConditionGrade",
    "EncodedListing",
    "EncoderConfig",
    "EngineConfig",
    "HybridVectorIndex",
    "ListingStatus",
    "MarketplaceAdapter",
    "MultiViewEncoder",
    "PricingConfig",
    "QdrantConfig",
    "QuantizerConfig",
    "SearchHit",
    "SearchQuery",
    "SemanticIDQuantizer",
]

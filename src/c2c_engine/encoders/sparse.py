"""Deterministic hashed-vocabulary BM25 sparse encoder."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_sparse(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens, preserving model numbers."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _hash_token(token: str, vocab_size: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % vocab_size


class BM25SparseEncoder:
    """Deterministic hashed-vocabulary BM25 sparse vectorizer serializable to JSON."""

    def __init__(
        self,
        vocab_size: int = 65_536,
        k1: float = 1.5,
        b: float = 0.75,
        avgdl: float = 20.0,
        idf: dict[int, float] | None = None,
    ) -> None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        self.vocab_size = vocab_size
        self.k1 = k1
        self.b = b
        self.avgdl = avgdl
        self.idf: dict[int, float] = dict(idf) if idf is not None else {}

    def fit(self, corpus: Sequence[str]) -> BM25SparseEncoder:
        """Compute IDF statistics and average document length over a text corpus."""
        if not corpus:
            self.avgdl = 20.0
            self.idf = {}
            return self

        doc_freqs: Counter[int] = Counter()
        total_len = 0
        num_docs = len(corpus)

        for doc in corpus:
            tokens = tokenize_sparse(doc)
            total_len += len(tokens)
            unique_buckets = {_hash_token(tok, self.vocab_size) for tok in tokens}
            for bucket in unique_buckets:
                doc_freqs[bucket] += 1

        self.avgdl = max(1.0, total_len / num_docs)
        self.idf = {
            bucket: math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            for bucket, df in doc_freqs.items()
        }
        return self

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        """Encode text into sorted (indices, weights) sparse representation."""
        tokens = tokenize_sparse(text)
        if not tokens:
            return [], []

        dl = len(tokens)
        tf_counts: Counter[int] = Counter(_hash_token(tok, self.vocab_size) for tok in tokens)

        indices = sorted(tf_counts.keys())
        values: list[float] = []
        norm_len = 1.0 - self.b + self.b * (dl / max(1.0, self.avgdl))

        for idx in indices:
            tf = float(tf_counts[idx])
            idf = self.idf.get(idx, 1.0)
            weight = idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len)
            values.append(float(weight))

        return indices, values

    def to_json(self) -> str:
        """Serialize encoder parameters and IDF table to a JSON string."""
        payload = {
            "vocab_size": self.vocab_size,
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "idf": {str(k): v for k, v in sorted(self.idf.items())},
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, raw_json: str) -> BM25SparseEncoder:
        """Deserialize a BM25SparseEncoder from a JSON string."""
        payload = json.loads(raw_json)
        idf = {int(k): float(v) for k, v in payload.get("idf", {}).items()}
        return cls(
            vocab_size=int(payload["vocab_size"]),
            k1=float(payload["k1"]),
            b=float(payload["b"]),
            avgdl=float(payload["avgdl"]),
            idf=idf,
        )

    def save(self, path: Path | str) -> None:
        """Write serialized encoder state to a JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> BM25SparseEncoder:
        """Load encoder state from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

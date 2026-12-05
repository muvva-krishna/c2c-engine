"""Lightweight PyTorch 3-level Residual Quantized VAE (RQ-VAE) for Semantic IDs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from c2c_engine.config import QuantizerConfig


def fuse_multiview_vectors(
    primary_img: Sequence[float],
    secondary_img: Sequence[float],
    text: Sequence[float],
    weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
) -> list[float]:
    """Fuse multi-view 768-dim vectors into a single L2-normalized vector."""
    p = np.asarray(primary_img, dtype=np.float32)
    s = np.asarray(secondary_img, dtype=np.float32)
    t = np.asarray(text, dtype=np.float32)
    fused = weights[0] * p + weights[1] * s + weights[2] * t
    norm = float(np.linalg.norm(fused))
    if norm > 1e-12:
        fused = fused / norm
    return [float(x) for x in fused]


class _ResidualQuantizer(nn.Module):
    """Multi-level residual vector quantizer with straight-through estimator and EMA updates."""

    def __init__(
        self,
        num_levels: int,
        codebook_size: int,
        latent_dim: int,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.latent_dim = latent_dim
        self.commitment_cost = commitment_cost
        self.ema_decay = ema_decay
        self.eps = eps

        codebooks = torch.randn(num_levels, codebook_size, latent_dim) * 0.1
        self.register_buffer("codebooks", codebooks)
        self.register_buffer("ema_cluster_size", torch.ones(num_levels, codebook_size))
        self.register_buffer("ema_w", codebooks.clone())

    @torch.no_grad()
    def init_from_residuals(self, z: torch.Tensor) -> None:
        """Initialize codebooks from sample latent residuals to avoid dead codes."""
        codebooks = cast(torch.Tensor, self.codebooks)
        ema_cluster_size = cast(torch.Tensor, self.ema_cluster_size)
        ema_w = cast(torch.Tensor, self.ema_w)

        residual = z.detach().clone()
        n = residual.shape[0]
        for level in range(self.num_levels):
            if n >= self.codebook_size:
                perm = torch.randperm(n, device=residual.device)[: self.codebook_size]
                seeds = residual[perm].clone()
            else:
                repeats = (self.codebook_size + n - 1) // n
                tiled = residual.repeat(repeats, 1)[: self.codebook_size]
                noise = torch.randn_like(tiled) * 0.01
                seeds = tiled + noise

            codebooks[level].copy_(seeds)
            ema_w[level].copy_(seeds)
            ema_cluster_size[level].fill_(1.0)

            dists = torch.cdist(residual, codebooks[level], p=2.0)
            indices = torch.argmin(dists, dim=-1)
            quantized = F.embedding(indices, codebooks[level])
            residual = residual - quantized

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize latent tensor across all levels, returning (z_q_st, indices, commit_loss)."""
        codebooks = cast(torch.Tensor, self.codebooks)
        ema_cluster_size = cast(torch.Tensor, self.ema_cluster_size)
        ema_w = cast(torch.Tensor, self.ema_w)

        residual = z
        z_q_total = torch.zeros_like(z)
        all_indices: list[torch.Tensor] = []
        commit_losses: list[torch.Tensor] = []

        for level in range(self.num_levels):
            cb = codebooks[level]
            # Squared Euclidean distance: ||r||^2 + ||c||^2 - 2 r @ c^T
            r_sq = (residual * residual).sum(dim=-1, keepdim=True)
            c_sq = (cb * cb).sum(dim=-1).unsqueeze(0)
            dists = r_sq + c_sq - 2.0 * (residual @ cb.t())
            indices = torch.argmin(dists, dim=-1)
            quantized = F.embedding(indices, cb)

            commit_losses.append(F.mse_loss(residual, quantized.detach()))

            if self.training:
                with torch.no_grad():
                    one_hot = F.one_hot(indices, num_classes=self.codebook_size).float()
                    counts = one_hot.sum(dim=0)
                    ema_cluster_size[level].mul_(self.ema_decay).add_(
                        counts, alpha=1.0 - self.ema_decay
                    )
                    dw = one_hot.t() @ residual.detach()
                    ema_w[level].mul_(self.ema_decay).add_(dw, alpha=1.0 - self.ema_decay)

                    n_total = ema_cluster_size[level].sum()
                    smoothed = (
                        (ema_cluster_size[level] + self.eps)
                        / (n_total + self.codebook_size * self.eps)
                        * n_total
                    )
                    cb.copy_(ema_w[level] / smoothed.unsqueeze(-1))

            # Straight-through estimator
            quantized_st = residual + (quantized - residual).detach()
            z_q_total = z_q_total + quantized_st
            residual = residual - quantized.detach()
            all_indices.append(indices)

        stacked_indices = torch.stack(all_indices, dim=-1)
        total_commit_loss = self.commitment_cost * torch.stack(commit_losses).sum()
        return z_q_total, stacked_indices, total_commit_loss


class _RQVAEModel(nn.Module):
    """Lightweight MLP encoder-decoder with 3-level residual vector quantization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_levels: int,
        codebook_size: int,
        commitment_cost: float,
        ema_decay: float,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.quantizer = _ResidualQuantizer(
            num_levels=num_levels,
            codebook_size=codebook_size,
            latent_dim=latent_dim,
            commitment_cost=commitment_cost,
            ema_decay=ema_decay,
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        z_q, indices, commit_loss = self.quantizer(z)
        x_recon = self.decoder(z_q)
        return x_recon, indices, commit_loss


class RQVAEQuantizer:
    """3-level Residual Quantized VAE producing discrete (c1, c2, c3) Semantic IDs."""

    def __init__(
        self,
        config: QuantizerConfig | None = None,
        *,
        input_dim: int = 768,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        codebook_size: int | None = None,
        num_levels: int | None = None,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        random_state: int | None = None,
    ) -> None:
        cfg = config or QuantizerConfig()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.codebook_size = codebook_size if codebook_size is not None else cfg.codebook_size
        self.num_levels = num_levels if num_levels is not None else cfg.num_levels
        if self.num_levels != 3:
            raise ValueError(f"RQVAEQuantizer requires num_levels=3, got {self.num_levels}")
        self.commitment_cost = commitment_cost
        self.ema_decay = ema_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state if random_state is not None else cfg.random_state

        self._model = _RQVAEModel(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim,
            num_levels=self.num_levels,
            codebook_size=self.codebook_size,
            commitment_cost=self.commitment_cost,
            ema_decay=self.ema_decay,
        )
        self._is_fitted = False
        self._prefix_index: dict[tuple[int, ...], list[str]] = {}

    @property
    def is_fitted(self) -> bool:
        """Whether the quantizer has been trained or loaded from a fitted checkpoint."""
        return self._is_fitted

    def fit(self, vectors: Sequence[Sequence[float]]) -> None:
        """Train the 3-level RQ-VAE on CPU using straight-through + EMA + commitment loss."""
        if not vectors:
            raise ValueError("Cannot fit RQVAEQuantizer on empty vector sequence.")

        torch.manual_seed(self.random_state)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected shape (N, {self.input_dim}), got {tuple(arr.shape)}."
            )

        tensor_x = torch.from_numpy(arr)
        dataset = TensorDataset(tensor_x)
        loader = DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(arr)),
            shuffle=True,
        )

        # Initialize codebooks from initial encoder latents
        self._model.eval()
        with torch.no_grad():
            init_sample = tensor_x[: min(len(tensor_x), 1024)]
            init_z = self._model.encoder(init_sample)
            self._model.quantizer.init_from_residuals(init_z)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr)
        self._model.train()
        for _ in range(self.epochs):
            for (batch_x,) in loader:
                optimizer.zero_grad()
                x_recon, _, commit_loss = self._model(batch_x)
                recon_loss = F.mse_loss(x_recon, batch_x)
                loss = recon_loss + commit_loss
                loss.backward()
                optimizer.step()

        self._model.eval()
        self._is_fitted = True

    @torch.no_grad()
    def encode(self, vector: Sequence[float]) -> tuple[int, int, int]:
        """Encode a single vector into its (c1, c2, c3) Semantic ID."""
        return self.encode_batch([vector])[0]

    @torch.no_grad()
    def encode_batch(self, vectors: Sequence[Sequence[float]]) -> list[tuple[int, int, int]]:
        """Encode a batch of vectors into (c1, c2, c3) Semantic IDs."""
        if not self._is_fitted:
            raise RuntimeError("RQVAEQuantizer must be fitted before calling encode.")
        if not vectors:
            return []

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected shape (N, {self.input_dim}), got {tuple(arr.shape)}."
            )

        self._model.eval()
        tensor_x = torch.from_numpy(arr)
        _, indices, _ = self._model(tensor_x)
        rows = indices.tolist()
        return [(int(r[0]), int(r[1]), int(r[2])) for r in rows]

    def build_prefix_index(
        self, items: Sequence[tuple[str, tuple[int, int, int]]]
    ) -> None:
        """Build in-memory prefix lookup index for (c1,), (c1, c2), and (c1, c2, c3)."""
        self._prefix_index.clear()
        for listing_id, sem_id in items:
            self.add_to_prefix_index(listing_id, sem_id)

    def add_to_prefix_index(self, listing_id: str, sem_id: tuple[int, int, int]) -> None:
        """Register a listing ID under its (c1,), (c1, c2), and (c1, c2, c3) prefixes."""
        c1, c2, c3 = sem_id
        for prefix in ((c1,), (c1, c2), (c1, c2, c3)):
            bucket = self._prefix_index.setdefault(prefix, [])
            if listing_id not in bucket:
                bucket.append(listing_id)

    def lookup_prefix(self, prefix: tuple[int, ...]) -> list[str]:
        """Return listing IDs matching a Semantic ID prefix such as (c1,) or (c1, c2)."""
        return list(self._prefix_index.get(prefix, []))

    def save(self, path: Path | str) -> None:
        """Persist model weights, hyperparameters, and prefix index to a .pt checkpoint."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "state_dict": self._model.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "codebook_size": self.codebook_size,
            "num_levels": self.num_levels,
            "commitment_cost": self.commitment_cost,
            "ema_decay": self.ema_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "random_state": self.random_state,
            "is_fitted": self._is_fitted,
            "prefix_index": {list(k).__repr__(): v for k, v in self._prefix_index.items()},
        }
        torch.save(payload, target)

    @classmethod
    def load(cls, path: Path | str) -> RQVAEQuantizer:
        """Load an RQVAEQuantizer from a .pt checkpoint."""
        payload: dict[str, Any] = torch.load(
            Path(path), map_location="cpu", weights_only=True
        )
        instance = cls(
            input_dim=int(payload["input_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
            latent_dim=int(payload["latent_dim"]),
            codebook_size=int(payload["codebook_size"]),
            num_levels=int(payload["num_levels"]),
            commitment_cost=float(payload["commitment_cost"]),
            ema_decay=float(payload["ema_decay"]),
            epochs=int(payload["epochs"]),
            batch_size=int(payload["batch_size"]),
            lr=float(payload["lr"]),
            random_state=int(payload["random_state"]),
        )
        instance._model.load_state_dict(payload["state_dict"])
        instance._model.eval()
        instance._is_fitted = bool(payload["is_fitted"])

        raw_prefix = payload.get("prefix_index", {})
        for key_str, ids in raw_prefix.items():
            # key_str is e.g. "[1, 2]"
            parts = tuple(int(x.strip()) for x in key_str.strip("[]").split(",") if x.strip())
            instance._prefix_index[parts] = list(ids)
        return instance

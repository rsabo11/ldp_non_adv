from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .torch_utils import TrainConfig, set_seed


NoiseKind = Literal["laplace", "gaussian", "rr_exponential"]
TaskKind = Literal["binary", "regression"]


def _mlp(in_dim: int, hidden_dims: list[int], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(nn.ReLU())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class GaussianEncoder(nn.Module):
    def __init__(self, in_dim: int, z_dim: int, hidden_dim: int = 100):
        super().__init__()
        self.net = _mlp(in_dim, [hidden_dim], 2 * z_dim)
        self.z_dim = z_dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        mu, logvar = out[..., : self.z_dim], out[..., self.z_dim:]
        logvar = torch.clamp(logvar, -10.0, 10.0)
        return mu, logvar

    def sample(self, x: torch.Tensor) -> torch.Tensor:
        mu, logvar = self.forward(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


class SideDecoder(nn.Module):
    def __init__(self, z_dim: int, s_dim: int, x_dim: int, hidden_dim: int = 100):
        super().__init__()
        self.net = _mlp(z_dim + s_dim, [hidden_dim], x_dim)

    def forward(self, z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, s], dim=-1))


class UtilityDecoder(nn.Module):
    def __init__(self, z_dim: int, task: TaskKind, hidden_dim: int = 100):
        super().__init__()
        self.task = task
        out_dim = 1
        self.net = _mlp(z_dim, [hidden_dim, hidden_dim], out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


@dataclass(frozen=True)
class LDPVAEConfig:
    z_dim: int = 2
    truncation_t: float = 0.5
    epsilon: float = 5.0
    beta: float = 1.0
    noise: NoiseKind = "laplace"
    rr_k: int = 16  # Only used for RR/exponential mechanism


# lapalce implementation
def _laplace_noise(shape: torch.Size, scale: float, device: torch.device) -> torch.Tensor:
    u = torch.rand(shape, device=device) - 0.5
    return -scale * torch.sign(u) * torch.log1p(-2.0 * torch.abs(u))


# apply generell noise
def _apply_noise(
    z_hat: torch.Tensor, cfg: LDPVAEConfig, device: torch.device
) -> torch.Tensor:
    # Local truncation to bound sensitivity (paper uses per-dimension threshold t)
    z_hat = torch.clamp(z_hat, -cfg.truncation_t, cfg.truncation_t)

    if cfg.noise == "laplace":
        # Paper Eq. (41): Laplace(0, 2 t d / eps)
        b = 2.0 * cfg.truncation_t * cfg.z_dim / cfg.epsilon
        return z_hat + _laplace_noise(z_hat.shape, scale=b, device=device)

    if cfg.noise == "gaussian":
        b = 2.0 * cfg.truncation_t * cfg.z_dim / cfg.epsilon
        sigma = (2.0**0.5) * b
        return z_hat + torch.randn_like(z_hat) * sigma

    if cfg.noise == "rr_exponential":
        # Discretize to k bins, apply k-ary randomized response (equivalent exponential mechanism),
        # then map back to bin centers. Mirrors the paper's discrete RR mechanism idea.
        k = int(cfg.rr_k)
        if k < 2:
            raise ValueError("rr_k must be >= 2")

        # Map [-t, t] -> [0, k-1]
        t = cfg.truncation_t
        z01 = (z_hat + t) / (2.0 * t)  # [0,1]
        zq = torch.clamp((z01 * (k - 1)).round(), 0,
                         k - 1).long()  # (n, z_dim)

        # Paper Eq. (42) versino: per-dimension privacy eps/d
        eps_i = cfg.epsilon / cfg.z_dim
        p_keep = torch.exp(torch.tensor(eps_i, device=device)) / (
            torch.exp(torch.tensor(eps_i, device=device)) + (k - 1)
        )

        # Sample v' with prob p_keep keep original, else uniform among others
        keep = torch.rand_like(z_hat) < p_keep
        # Sample uniform in [0,k-1]
        rand = torch.randint(low=0, high=k, size=zq.shape, device=device)
        zrr = torch.where(keep, zq, rand)

        # Map back to bin centers in [-t,t]
        zrr01 = zrr.float() / (k - 1)
        zrr_cont = zrr01 * (2.0 * t) - t
        return zrr_cont

    raise ValueError(f"Unknown noise: {cfg.noise}")


class LDPVariationalEncoder:
    """
    Baseline A:
    Non-adversarial variational encoding with an LDP randomizer.

    Implements Paper's Monte-Carlo variational objective (Eq. 39):
      log q_theta(x | z, s) + beta * log q_theta(u | z)
    where z = M(z_hat), and z_hat ~ p_phi(z_hat|x).
    """

    def __init__(self, cfg: LDPVAEConfig, train_cfg: TrainConfig):
        self.cfg = cfg
        self.train_cfg = train_cfg
        self.device = train_cfg.resolve_device()
        self.encoder: GaussianEncoder | None = None
        self.side_decoder: SideDecoder | None = None
        self.util_decoder: UtilityDecoder | None = None
        self.task: TaskKind | None = None

    def fit(self, X: np.ndarray, S: np.ndarray, y: np.ndarray) -> "LDPVariationalEncoder":
        set_seed(self.train_cfg.seed)

        X_t = torch.tensor(X, dtype=torch.float32)
        # binary -> shape (n,1)
        S_t = torch.tensor(S, dtype=torch.float32).unsqueeze(-1)

        # Infer task from y dtype/shape =  int -> classification
        if np.issubdtype(y.dtype, np.floating):
            task: TaskKind = "regression"
            y_t = torch.tensor(y, dtype=torch.float32)
        else:
            task = "binary"
            # BCE expects float targets
            y_t = torch.tensor(y, dtype=torch.float32)
        self.task = task

        n, x_dim = X.shape
        z_dim = self.cfg.z_dim

        self.encoder = GaussianEncoder(
            in_dim=x_dim, z_dim=z_dim).to(self.device)
        self.side_decoder = SideDecoder(
            z_dim=z_dim, s_dim=1, x_dim=x_dim).to(self.device)
        self.util_decoder = UtilityDecoder(
            z_dim=z_dim, task=task).to(self.device)

        ds = TensorDataset(X_t, S_t, y_t)
        dl = DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
            drop_last=False,
        )

        params = list(self.encoder.parameters()) + list(self.side_decoder.parameters()) + list(
            self.util_decoder.parameters()
        )
        opt = torch.optim.Adam(
            params, lr=self.train_cfg.lr, weight_decay=self.train_cfg.weight_decay
        )

        self.encoder.train()
        self.side_decoder.train()
        self.util_decoder.train()

        for _epoch in range(self.train_cfg.epochs):
            for xb, sb, yb in dl:
                xb = xb.to(self.device)
                sb = sb.to(self.device)
                yb = yb.to(self.device)

                z_hat = self.encoder.sample(xb)
                z = _apply_noise(z_hat, self.cfg, device=self.device)

                x_recon = self.side_decoder(z, sb)
                y_pred = self.util_decoder(z)

                # Reconstruction term = (Gaussian decoder => MSE up to constants)
                recon_loss = F.mse_loss(x_recon, xb)

                # Utility term = log q(u|z) => BCE for classification, MSE for regression
                if task == "binary":
                    util_loss = F.binary_cross_entropy_with_logits(y_pred, yb)
                else:
                    util_loss = F.mse_loss(y_pred, yb)

                loss = recon_loss + self.cfg.beta * util_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        return self

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError("fit() has to be called first.")
        self.encoder.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        z_hat = self.encoder.sample(X_t)
        z = _apply_noise(z_hat, self.cfg, device=self.device)
        return z.cpu().numpy().astype(np.float32)

    def save(self, path: str) -> None:
        # Save a trained model to disk. This stores model weights and configs needed for inference.

        if self.encoder is None or self.side_decoder is None or self.util_decoder is None or self.task is None:
            raise RuntimeError("fit() has to be called before save().")
        payload = {
            "cfg": self.cfg,
            "train_cfg": self.train_cfg,
            "task": self.task,
            "state": {
                "encoder": self.encoder.state_dict(),
                "side_decoder": self.side_decoder.state_dict(),
                "util_decoder": self.util_decoder.state_dict(),
            },
        }
        torch.save(payload, path)

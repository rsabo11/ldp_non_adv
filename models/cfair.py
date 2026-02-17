from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .torch_utils import TrainConfig, set_seed

TaskKind = Literal["binary"]


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


class GradReverse(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradReverseFn.apply(x, self.scale)


class RepNet(nn.Module):
    """
    Feature extracttor g(X): MLP hidden layers with ReLU
    -> Matches repo drom `CFairNet` feature learning component
    """

    def __init__(self, in_dim: int, hidden_layers: list[int]):
        super().__init__()
        dims = [in_dim] + list(hidden_layers)
        self.hiddens = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_layers))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.hiddens:
            h = F.relu(layer(h))
        return h


class LinearClassifier(nn.Module):
    """
    final classification layer for Y (softmax logits)
    """

    def __init__(self, in_dim: int, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.fc(h), dim=1)


class ConditionalAdversary(nn.Module):
    """
    Conditional adversaries for A, one adversary per class label y in {0,1}.
    -> official repo's `CFairNet` design
    """

    def __init__(self, in_dim: int, adversary_layers: list[int], num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes
        dims = [in_dim] + list(adversary_layers)
        self.adversaries = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(dims[i], dims[i + 1])
                              for i in range(len(adversary_layers))])
                for _ in range(num_classes)
            ]
        )
        self.sensitive_cls = nn.ModuleList(
            [nn.Linear(dims[-1], 2) for _ in range(num_classes)])

    def forward(self, h: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
        # y is class index tensor on same device
        out: list[torch.Tensor] = []
        for j in range(self.num_classes):
            idx = y == j
            hj = h[idx]
            for layer in self.adversaries[j]:
                hj = F.relu(layer(hj))
            out.append(F.log_softmax(self.sensitive_cls[j](hj), dim=1))
        return out


@dataclass(frozen=True)
class CFairConfig:
    """
    Baseline B: CFair (Conditional Learning of Fair Representations

    Paper objective (Eq. 2): minimize BER on target, maximize *conditional* BER on sensitive attribute
    via two adversaries (one for Y=0, one for Y=1). Implement via gradient reversal.
    """

    # oficial repo -> called `mu` and multiplies the adversary loss
    lambda_adv: float = 1.0
    rep_dim: int = 60
    adv_hidden: int = 50


class CFair:
    def __init__(self, cfg: CFairConfig, train_cfg: TrainConfig):
        self.cfg = cfg
        self.train_cfg = train_cfg
        self.device = train_cfg.resolve_device()
        self.rep: RepNet | None = None
        self.target_head: LinearClassifier | None = None
        self.cond_adv: ConditionalAdversary | None = None

    def fit(self, X: np.ndarray, S: np.ndarray, y: np.ndarray) -> "CFair":
        """
        fits() CFair on binary target y and binary sensitive S
        """
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("CFair expects binary classification y (int).")

        set_seed(self.train_cfg.seed)

        X_t = torch.tensor(X, dtype=torch.float32)
        S_t = torch.tensor(S, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        a_t = S_t.to(torch.long)  # sensitive as class index {0,1}

        n, in_dim = X.shape
        rep_dim = int(self.cfg.rep_dim)

        # official repo -> uses hidden_layers=[rep_dim] (one hidden layer) then a softmax output layer.
        self.rep = RepNet(in_dim=in_dim, hidden_layers=[
                          rep_dim]).to(self.device)
        self.target_head = LinearClassifier(
            in_dim=rep_dim, num_classes=2).to(self.device)
        self.cond_adv = ConditionalAdversary(
            in_dim=rep_dim, adversary_layers=[int(self.cfg.adv_hidden)], num_classes=2
        ).to(self.device)

        ds = TensorDataset(X_t, a_t, y_t)
        dl = DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
            drop_last=False,
        )

        params = (
            list(self.rep.parameters())
            + list(self.target_head.parameters())
            + list(self.cond_adv.parameters())
        )

        # Paper -> uses AdaDelta with lr=1.0; caller should pass that in TrainConfig
        opt = torch.optim.Adadelta(
            params, lr=self.train_cfg.lr, weight_decay=self.train_cfg.weight_decay)
        # Official repo -> GRL is unscaled; mu multiplies adversary loss
        grl = GradReverse(scale=1.0)

        # pre-compute weights for BER (Balanced Error Rate) objective
        y_np = y.astype(np.int64)
        a_np = S.astype(np.int64)
        train_y_1 = float(y_np.mean())
        # target loss -> reweight by inverse class marginal P(Y)
        reweight_target = torch.tensor(
            [1.0 / (1.0 - train_y_1 + 1e-12), 1.0 / (train_y_1 + 1e-12)],
            device=self.device,
            dtype=torch.float32,
        )
        # for conditional adversaries: compute P(A|Y=j) for each class j
        reweight_attr_tensors = []
        for j in range(2):
            idx_yj = y_np == j
            if idx_yj.any():
                # compute P(A=0|Y=j) and P(A=1|Y=j)
                a_given_yj = a_np[idx_yj]
                p_a0_given_yj = float((a_given_yj == 0).mean()) if len(
                    a_given_yj) > 0 else 0.5
                p_a1_given_yj = float((a_given_yj == 1).mean()) if len(
                    a_given_yj) > 0 else 0.5
                # BER weighting -> inverse of conditional marginals P(A|Y=j)
                reweight_attr_j = torch.tensor(
                    [1.0 / (p_a0_given_yj + 1e-12), 1.0 /
                     (p_a1_given_yj + 1e-12)],
                    device=self.device,
                    dtype=torch.float32,
                )
            else:
                # Fallback
                reweight_attr_j = torch.tensor(
                    [1.0, 1.0], device=self.device, dtype=torch.float32)
            reweight_attr_tensors.append(reweight_attr_j)

        self.rep.train()
        self.target_head.train()
        self.cond_adv.train()

        for _epoch in range(self.train_cfg.epochs):
            for xb, ab, yb in dl:
                xb = xb.to(self.device)
                ab = ab.to(self.device)
                yb = yb.to(self.device)

                h = self.rep(xb)
                y_logprobs = self.target_head(h)

                # target loss -> NLL with inverse-marginal weights (official repo)
                loss_y = F.nll_loss(y_logprobs, yb, weight=reweight_target)

                # Adversary -> conditional by class label (official repo=)
                h_adv = grl(h)
                a_logprobs_list = self.cond_adv(h_adv, yb)
                adv_losses = []
                for j in range(2):
                    idx = yb == j
                    if idx.any():
                        adv_losses.append(
                            F.nll_loss(
                                a_logprobs_list[j], ab[idx], weight=reweight_attr_tensors[j])
                        )
                loss_adv = torch.mean(torch.stack(adv_losses)) if adv_losses else torch.tensor(
                    0.0, device=self.device)

                # total loss = loss_y + mu * adv_loss (official)
                loss = loss_y + float(self.cfg.lambda_adv) * loss_adv

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        return self

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.rep is None:
            raise RuntimeError("fit() has to be called first.")
        self.rep.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        h = self.rep(X_t)
        return h.cpu().numpy().astype(np.float32)

    def save(self, path: str) -> None:
        """
        Save trained CFair model to disk.
        """
        if self.rep is None or self.target_head is None or self.cond_adv is None:
            raise RuntimeError("fit() has to be called before().")
        payload = {
            "cfg": self.cfg,
            "train_cfg": self.train_cfg,
            "state": {
                "rep": self.rep.state_dict(),
                "target_head": self.target_head.state_dict(),
                "cond_adv": self.cond_adv.state_dict(),
            },
        }
        torch.save(payload, path)

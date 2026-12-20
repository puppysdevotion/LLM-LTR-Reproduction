"""轻量排序网络定义：基线 MLP 与异方差分布排序网络（DistributionalRankMLP）。"""

from __future__ import annotations

import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    """标准轻量前馈排序网络（对应 config.HIDDEN_DIMS = [128, 64]）。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DistributionalRankMLP(nn.Module):
    """异方差分布排序网络（Heteroscedastic Distributional Ranking Network）。

    在保持轻量参数规模（单条 CPU 推理 < 0.05 ms）的前提下，采用 LayerNorm + SiLU
    的稳定特征编码骨干，并输出对数输出长度分布的双参数：
      - mu: 位置参数（期望对数输出长度）；
      - log_sigma: 尺度参数（对数标准差，刻画该提示词生成长度的偶然不确定性）。

    推理时按风险敏感优先级公式输出标量排序分数：
      predicted_score = mu + risk_alpha * exp(clamp(log_sigma, -2.5, 1.0))
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
        risk_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        self.risk_alpha = float(risk_alpha)
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = h
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.Linear(in_d, 1)
        self.log_sigma_head = nn.Linear(in_d, 1)
        # 初始化 log_sigma 偏置为 -0.5（sigma ≈ 0.6），保证训练初期分布似然稳定
        nn.init.zeros_(self.log_sigma_head.weight)
        nn.init.constant_(self.log_sigma_head.bias, -0.5)

    def forward_distribution(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        mu = self.mu_head(h).squeeze(-1)
        log_sigma = self.log_sigma_head(h).squeeze(-1).clamp(min=-2.5, max=1.0)
        return mu, log_sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, log_sigma = self.forward_distribution(x)
        if self.risk_alpha == 0.0:
            return mu
        return mu + self.risk_alpha * torch.exp(log_sigma)


def build_model(
    input_dim: int,
    arch: str = "distributional",
    hidden_dims: list[int] | tuple[int, ...] = (128, 64),
    dropout: float = 0.25,
    risk_alpha: float = 0.25,
) -> nn.Module:
    """返回轻量排序模型，兼容默认 build_model(input_dim) 调用方式。"""
    if arch == "mlp":
        return BaselineMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
    if arch == "distributional":
        return DistributionalRankMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            risk_alpha=risk_alpha,
        )
    raise ValueError(f"Unsupported architecture: {arch}")

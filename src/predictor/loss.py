"""异方差瑟斯顿-史密斯调度排序损失模块（HTS-LTR: Heteroscedastic Thurstone-Smith LTR）。

核心原创改进（建立在 Fu et al., NeurIPS 2024 基础上）：
1. 保对称桶加权 Breslow-ListMLE（Symmetry-Preserving Bucket-Weighted Breslow-ListMLE）：
   - 改进 Lan et al. (UAI 2014) p-ListMLE 在离散分桶并列时破坏同桶置换对称性的缺陷；
   - 结合 Breslow (1974) 块级等价风险集 R(i) = {j | b_j >= b_i} 与桶号反比对数权重 w(b_i) = 1 / log2(b_i + 2)，
     在理论上同时满足队首敏感性与同桶严格置换不变性。
2. 异方差瑟斯顿-史密斯成对损失（Heteroscedastic Thurstone-Smith Pairwise Loss）：
   - 统一扩展 Thurstone (1927) 随机效用比较模型、Kendall & Gal (NeurIPS 2017) 偶然不确定性建模与
     Wang et al. (CIKM 2018) LambdaLoss + Smith 法则 SJF 交换代价；
   - 基于 LLM 输出对数长度随机假设 Y_i ~ N(mu_i, sigma_i^2)，导出异方差成对序概率：
       P(Y_i < Y_j) = sigmoid( (mu_j - mu_i) / (tau_p * sqrt(sigma_i^2 + sigma_j^2 + eps)) )
     并以 SJF 交换代价 Delta_ij = log(1 + L_j - L_i) 加权；
   - 高随机性样本对自动衰减噪声排序梯度，低随机性样本对自动锐化决策边界。
3. 异方差高斯负对数似然校准（Heteroscedastic NLL）+ 风险敏感优先级分数 s^(alpha) = mu + alpha * sigma。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _sort_with_random_tie_break(buckets: torch.Tensor) -> torch.Tensor:
    noise = torch.rand_like(buckets, dtype=torch.float32) * 0.5
    return torch.argsort(buckets.to(torch.float32) + noise, dim=-1, descending=False)


def _compute_position_weights(
    sorted_buckets: torch.Tensor,
    position_weight: str = "none",
) -> torch.Tensor:
    n = sorted_buckets.shape[-1]
    device = sorted_buckets.device
    if position_weight == "none":
        return torch.ones(n, device=device, dtype=torch.float32)
    if position_weight == "dcg":
        # Lan et al. (UAI 2014) 原始按排序位置下标衰减权重（同桶并列时会破坏对称性）
        ranks = torch.arange(n, device=device, dtype=torch.float32)
        w = 1.0 / torch.log2(ranks + 2.0)
        return w / w.mean()
    if position_weight == "inv_bucket":
        # 本文改进：按真实桶号衰减，既强调队首短请求，又严格保持同桶对称性
        w = 1.0 / torch.log2(sorted_buckets.to(torch.float32).clamp(min=0.0) + 2.0)
        return w / w.mean()
    raise ValueError(f"Unsupported position_weight: {position_weight}")


def listmle(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    tie_strategy: str = "breslow",
    position_weight: str = "none",
    temperature: float = 1.0,
) -> torch.Tensor:
    """按小分优先计算 ListMLE / p-ListMLE / 保对称 Breslow-ListMLE 损失。"""
    scores = scores.reshape(-1)
    buckets = buckets.reshape(-1)
    n = scores.shape[0]
    if n <= 1:
        return scores.sum() * 0.0

    order = _sort_with_random_tie_break(buckets)
    sorted_scores = scores[order]
    sorted_buckets = buckets[order]
    utilities = -sorted_scores / float(temperature)

    rev_lse = torch.logcumsumexp(torch.flip(utilities, dims=[0]), dim=0)
    suffix_lse = torch.flip(rev_lse, dims=[0])

    if tie_strategy == "random":
        per_item_loss = suffix_lse - utilities
    elif tie_strategy in ("breslow", "block"):
        is_block_start = torch.ones(n, dtype=torch.bool, device=scores.device)
        is_block_start[1:] = sorted_buckets[1:] != sorted_buckets[:-1]
        idx = torch.arange(n, device=scores.device)
        block_starts = torch.cummax(
            torch.where(is_block_start, idx, torch.zeros_like(idx)), dim=0
        ).values
        per_item_loss = suffix_lse[block_starts] - utilities
    else:
        raise ValueError(f"Unsupported tie_strategy: {tie_strategy}")

    weights = _compute_position_weights(sorted_buckets, position_weight=position_weight)
    return torch.mean(per_item_loss * weights)


def thurstone_smith_pairwise_loss(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    output_lengths: torch.Tensor,
    sigma: torch.Tensor | None = None,
    temperature: float = 1.0,
    use_uncertainty_modulation: bool = True,
) -> torch.Tensor:
    """异方差瑟斯顿-史密斯成对排序损失（Heteroscedastic Thurstone-Smith Pairwise Loss）。

    - 当 use_uncertainty_modulation=True 且提供 sigma 时，使用样本对联合偶然不确定性
      sigma_ij = sqrt(sigma_i^2 + sigma_j^2 + eps) 动态调制比较间隔：
        z_ij = (s_i - s_j) / (temperature * sigma_ij)
      在数学上对应高斯随机生成长度 Y_i ~ N(mu_i, sigma_i^2) 的 Thurstone-Mosteller 序概率近似；
    - 当 use_uncertainty_modulation=False 时，退化为同方差 Smith 代价加权成对损失（用于严格消融对比）。
    """
    scores = scores.reshape(-1)
    buckets = buckets.reshape(-1)
    lengths = output_lengths.reshape(-1).to(torch.float32)

    mask = buckets.unsqueeze(1) < buckets.unsqueeze(0)  # 仅在严格异桶对 (b_i < b_j) 上计算
    if not mask.any():
        return scores.sum() * 0.0

    raw_diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # 期望 s_i < s_j

    if use_uncertainty_modulation and sigma is not None:
        sig = sigma.reshape(-1).clamp(min=0.1, max=2.5)
        # 样本对联合偶然标准差（除以 sqrt(2) 使其在平均 sigma≈1 时与同方差尺度对齐）
        pair_scale = torch.sqrt(0.5 * (sig.unsqueeze(1).pow(2) + sig.unsqueeze(0).pow(2)) + 1e-4)
        scaled_diff = raw_diff / (float(temperature) * pair_scale)
    else:
        scaled_diff = raw_diff / float(temperature)

    pair_loss = F.softplus(scaled_diff)

    # 非抢占 SJF Smith 法则交换代价权重：log(1 + (L_j - L_i))
    len_gap = (lengths.unsqueeze(0) - lengths.unsqueeze(1)).clamp(min=0.0)
    cost_weight = torch.log1p(len_gap)
    masked_w = cost_weight[mask]
    norm_w = masked_w / masked_w.mean().clamp(min=1e-6)
    return torch.mean(pair_loss[mask] * norm_w)


def heteroscedastic_nll_loss(
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    output_lengths: torch.Tensor,
) -> torch.Tensor:
    """异方差高斯负对数似然，校准 (mu, sigma) 分布参数并防止 sigma 退化发散。"""
    target = torch.log1p(output_lengths.reshape(-1).to(torch.float32))
    mu = mu.reshape(-1)
    log_sigma = log_sigma.reshape(-1).clamp(min=-2.3, max=0.9)
    inv_var = torch.exp(-2.0 * log_sigma)
    return torch.mean(0.5 * inv_var * (target - mu).pow(2) + log_sigma)


def combined_ltr_loss(
    mu: torch.Tensor,
    buckets: torch.Tensor,
    output_lengths: torch.Tensor | None = None,
    log_sigma: torch.Tensor | None = None,
    tie_strategy: str = "breslow",
    position_weight: str = "inv_bucket",
    temperature: float = 1.0,
    sjf_pair_weight: float = 0.0,
    nll_weight: float = 0.0,
    risk_alpha: float = 0.0,
    use_uncertainty_modulation: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """统一 HTS-LTR 联合损失，支持严格控制变量的单模型消融对比。"""
    mu = mu.reshape(-1)
    sigma = None
    if log_sigma is not None:
        log_sigma = log_sigma.reshape(-1).clamp(min=-2.3, max=0.9)
        sigma = torch.exp(log_sigma)

    rank_scores = mu + float(risk_alpha) * sigma if (sigma is not None and risk_alpha != 0.0) else mu

    l_list = listmle(
        scores=rank_scores,
        buckets=buckets,
        tie_strategy=tie_strategy,
        position_weight=position_weight,
        temperature=temperature,
    )

    total = l_list
    l_pair_val = 0.0
    l_nll_val = 0.0

    if sjf_pair_weight > 0.0 and output_lengths is not None:
        # 成对瑟斯顿-史密斯损失直接作用于位置参数 mu（并由联合偶然不确定性 sigma_ij 调制）
        l_pair = thurstone_smith_pairwise_loss(
            scores=mu if use_uncertainty_modulation else rank_scores,
            buckets=buckets,
            output_lengths=output_lengths,
            sigma=sigma,
            temperature=temperature,
            use_uncertainty_modulation=use_uncertainty_modulation,
        )
        total = total + float(sjf_pair_weight) * l_pair
        l_pair_val = float(l_pair.item())

    if nll_weight > 0.0 and output_lengths is not None and log_sigma is not None:
        l_nll = heteroscedastic_nll_loss(mu=mu, log_sigma=log_sigma, output_lengths=output_lengths)
        total = total + float(nll_weight) * l_nll
        l_nll_val = float(l_nll.item())

    return total, {
        "total": float(total.item()),
        "listmle": float(l_list.item()),
        "hts_pair": l_pair_val,
        "dist_nll": l_nll_val,
    }

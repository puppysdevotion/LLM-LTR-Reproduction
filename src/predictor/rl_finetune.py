"""基于 Plackett-Luce 策略梯度的调度延迟直接强化学习微调模块（PG-Rank / REINFORCE）。

文献依据（非强行拼接，排序学习领域已有成熟顶会范式）：
  1. Singh & Joachims (NeurIPS 2019), "Policy Learning for Fairness in Ranking" (PG-Rank):
     将 Plackett-Luce 排序模型视为随机排序策略 pi_theta(r | B)，用 REINFORCE 直接优化不可微的列表级指标；
  2. Oosterhuis (SIGIR 2021), "Computationally Efficient Optimization of Plackett-Luce Ranking Models" (PL-Rank):
     利用 Plackett-Luce 策略梯度降低方差、提升排序策略优化效率。

在本项目中的应用（两阶段：监督预训练 HTS-LTR -> 强化学习策略梯度微调）：
  - 监督阶段（B5: HTS-LTR）已学得高质量表征，但其损失函数仍是真实排队延迟的代理损失；
  - RL 微调阶段将同一单模型视为随机调度策略 pi_theta(r | B)，通过 Gumbel-Top-k 精确采样 K 条调度队列，
    以真实不可微的“批内 SJF 负平均完成时间（归一化差距缩减率）”作为环境奖励 R(r)，
    采用组相对基线（Group-Relative Baseline）的 REINFORCE 策略梯度 + 参考策略锚定正则，
    直接端到端优化调度延迟，同时保持【单个 [128, 64] 模型】与 ~0.02 ms/请求的在线推理速度不变。
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import DEVICE, MODEL_DIR, RANDOM_SEED, RESULT_DIR
from src.predictor.metrics import evaluate_ranking
from src.predictor.model import DistributionalRankMLP, build_model
from src.predictor.train import (
    _build_tensor_input,
    load_dataset_splits,
    predict_scores_array,
    set_seed,
)


def plackett_luce_log_prob(utilities: torch.Tensor, permutations: torch.Tensor) -> torch.Tensor:
    """计算采样排列 permutations [K, N] 在 Plackett-Luce 策略下的精确对数概率 [K]。"""
    # utilities: [N], permutations: [K, N]
    u_perm = utilities[permutations]  # [K, N]
    rev_lse = torch.logcumsumexp(torch.flip(u_perm, dims=[1]), dim=1)
    suffix_lse = torch.flip(rev_lse, dims=[1])
    return torch.sum(u_perm - suffix_lse, dim=1)  # [K]


@torch.no_grad()
def sample_plackett_luce_and_rewards(
    utilities: torch.Tensor,
    lengths: torch.Tensor,
    num_samples: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """利用 Gumbel-Top-k 技巧从 Plackett-Luce 策略精确采样 K 条调度顺序，并计算真实 SJF 调度奖励。

    奖励定义（直接对齐调度目标）：
      R(r) = (MCT_random_expected - MCT(r)) / (MCT_random_expected - MCT_oracle)
      即该采样调度队列弥合 FCFS 与 Oracle SJF 平均完成时间差距的比例（越高越好，最优为 1.0）。
    """
    n = utilities.shape[0]
    device = utilities.device
    # 标准 Gumbel(0, 1) 噪声：argmax/argsort(u + g) 严格服从 Plackett-Luce 分布
    u_exp = utilities.unsqueeze(0).expand(num_samples, n)
    uniform = torch.rand_like(u_exp).clamp(min=1e-6, max=1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(uniform))
    perms = torch.argsort(u_exp + gumbel, dim=1, descending=True)  # [K, N]

    # 计算每条采样队列的真实非抢占平均完成时间 MCT(r) = mean(cumsum(L[r]))
    l_perm = lengths[perms]  # [K, N]
    mct = torch.cumsum(l_perm, dim=1).mean(dim=1)  # [K]

    # 理论基准：随机顺序（FCFS）期望完成时间与 Oracle SJF 下界
    mean_len = lengths.mean()
    mct_fcfs = mean_len * (n + 1.0) / 2.0
    l_sorted = torch.sort(lengths, descending=False).values
    mct_oracle = torch.cumsum(l_sorted, dim=0).mean()
    denom = (mct_fcfs - mct_oracle).clamp(min=1e-4)

    rewards = (mct_fcfs - mct) / denom  # [K]，越接近 1.0 表示越接近 Oracle SJF
    return perms, rewards


def rl_finetune_hts_ltr(
    base_ckpt_path: Path = MODEL_DIR / "hts_ltr_best.pt",
    save_ckpt_path: Path = MODEL_DIR / "hts_ltr_rl.pt",
    epochs: int = 8,
    batch_size: int = 32,
    num_rollouts: int = 8,
    lr: float = 1.5e-4,
    anchor_weight: float = 0.5,
    policy_temp: float = 0.5,
    seed: int = RANDOM_SEED,
) -> dict:
    """在监督预训练的 HTS-LTR 单模型上执行 Plackett-Luce REINFORCE 策略梯度微调。"""
    set_seed(seed)
    device = torch.device(DEVICE)
    splits = load_dataset_splits()

    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    use_meta = bool(cfg.get("use_meta_features", True))

    x_tr = _build_tensor_input(splits["train"]["X_tensor"], splits["train"]["meta_tensor"] if use_meta else None)
    x_va = _build_tensor_input(splits["val"]["X_tensor"], splits["val"]["meta_tensor"] if use_meta else None)
    x_te = _build_tensor_input(splits["test"]["X_tensor"], splits["test"]["meta_tensor"] if use_meta else None)
    y_tr = torch.from_numpy(splits["train"]["output_length"])
    b_va, y_va = splits["val"]["buckets"], splits["val"]["output_length"]
    b_te, y_te = splits["test"]["buckets"], splits["test"]["output_length"]

    model = build_model(
        input_dim=ckpt["input_dim"],
        arch=cfg.get("arch", "distributional"),
        hidden_dims=tuple(cfg.get("hidden_dims", (128, 64))),
        dropout=cfg.get("dropout", 0.25),
        risk_alpha=cfg.get("risk_alpha", 0.25),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    # 冻结参考策略（Supervised HTS-LTR）用于 KL/分数锚定，防止策略梯度微调发散
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # 微调前基准评估（B5）
    base_val_m = evaluate_ranking(predict_scores_array(model, x_va, device=DEVICE), y_va, buckets=b_va)
    base_test_m = evaluate_ranking(predict_scores_array(model, x_te, device=DEVICE), y_te, buckets=b_te)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    n_train = x_tr.shape[0]

    best_val_gap = base_val_m["proxy_sjf_gap_closed"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    rl_history: list[dict] = [
        {
            "epoch": 0,
            "mean_train_reward": float(base_val_m["proxy_sjf_gap_closed"]),
            "pg_loss": 0.0,
            "val_kendall_tau_b": base_val_m["kendall_tau_b"],
            "val_proxy_ltr_mct": base_val_m["proxy_ltr_mct"],
            "val_proxy_sjf_gap_closed": base_val_m["proxy_sjf_gap_closed"],
        }
    ]

    t0 = time.perf_counter()
    print(
        f"[RL-PG][Ep 00/{epochs:02d}] (Supervised Base) "
        f"val_tau={base_val_m['kendall_tau_b']:.4f} | "
        f"val_mct={base_val_m['proxy_ltr_mct']:.2f} | "
        f"val_sjf_gap={base_val_m['proxy_sjf_gap_closed']*100:.2f}%"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        perm_idx = torch.from_numpy(rng.permutation(n_train))
        reward_sum = 0.0
        pg_loss_sum = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm_idx[start : start + batch_size]
            if len(idx) < 8:
                continue
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            scores = model(xb)
            with torch.no_grad():
                ref_scores = ref_model(xb)

            # 小分优先 => 策略效用 u = -score / policy_temp
            utilities = -scores / float(policy_temp)
            perms, rewards = sample_plackett_luce_and_rewards(utilities, yb, num_samples=num_rollouts)

            # 组相对优势（Group-Relative Baseline，零额外 Critic 开销）
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-5)
            log_probs = plackett_luce_log_prob(utilities, perms)  # [K]
            # 按列表长度 N 归一化梯度尺度
            pg_loss = -torch.mean(adv * log_probs) / float(len(idx))
            # 参考策略分数锚定正则（类比 RLHF 中的 KL 惩罚）
            anchor_loss = F.mse_loss(scores, ref_scores)
            loss = pg_loss + float(anchor_weight) * anchor_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            reward_sum += float(rewards.mean().item())
            pg_loss_sum += float(pg_loss.item())
            steps += 1

        val_scores = predict_scores_array(model, x_va, device=DEVICE)
        val_m = evaluate_ranking(val_scores, y_va, buckets=b_va)
        row = {
            "epoch": epoch,
            "mean_train_reward": reward_sum / max(steps, 1),
            "pg_loss": pg_loss_sum / max(steps, 1),
            "val_kendall_tau_b": val_m["kendall_tau_b"],
            "val_proxy_ltr_mct": val_m["proxy_ltr_mct"],
            "val_proxy_sjf_gap_closed": val_m["proxy_sjf_gap_closed"],
        }
        rl_history.append(row)

        if val_m["proxy_sjf_gap_closed"] > best_val_gap:
            best_val_gap = val_m["proxy_sjf_gap_closed"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[RL-PG][Ep {epoch:02d}/{epochs:02d}] "
            f"rollout_R={row['mean_train_reward']*100:.2f}% | "
            f"val_tau={val_m['kendall_tau_b']:.4f} | "
            f"val_mct={val_m['proxy_ltr_mct']:.2f} | "
            f"val_sjf_gap={val_m['proxy_sjf_gap_closed']*100:.2f}%"
        )

    rl_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    t_inf = time.perf_counter()
    rl_test_scores = predict_scores_array(model, x_te, device=DEVICE)
    infer_ms = (time.perf_counter() - t_inf) * 1000.0 / len(y_te)
    rl_test_m = evaluate_ranking(rl_test_scores, y_te, buckets=b_te)

    # 保存 RL 微调权重
    save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg,
            "input_dim": ckpt["input_dim"],
            "state_dict": model.state_dict(),
            "meta_scaler": ckpt.get("meta_scaler"),
            "rl_meta": {
                "best_epoch": best_epoch,
                "train_seconds": round(rl_seconds, 2),
                "num_rollouts": num_rollouts,
                "anchor_weight": anchor_weight,
            },
        },
        save_ckpt_path,
    )

    comp_rows = [
        {
            "stage": "Stage1_Supervised_HTS_LTR (B5)",
            "test_kendall_tau_b": base_test_m["kendall_tau_b"],
            "test_spearman_rho": base_test_m["spearman_rho"],
            "test_ndcg_at_50": base_test_m["ndcg_at_50"],
            "test_top20_short_recall": base_test_m["top20_short_recall"],
            "test_proxy_ltr_mct": base_test_m["proxy_ltr_mct"],
            "test_proxy_reduction_vs_fcfs": base_test_m["proxy_reduction_vs_fcfs"],
            "test_proxy_sjf_gap_closed": base_test_m["proxy_sjf_gap_closed"],
            "infer_ms_per_req": ckpt["summary"]["infer_ms_per_req"],
        },
        {
            "stage": "Stage2_RL_PG_Rank_Finetuned (B6)",
            "test_kendall_tau_b": rl_test_m["kendall_tau_b"],
            "test_spearman_rho": rl_test_m["spearman_rho"],
            "test_ndcg_at_50": rl_test_m["ndcg_at_50"],
            "test_top20_short_recall": rl_test_m["top20_short_recall"],
            "test_proxy_ltr_mct": rl_test_m["proxy_ltr_mct"],
            "test_proxy_reduction_vs_fcfs": rl_test_m["proxy_reduction_vs_fcfs"],
            "test_proxy_sjf_gap_closed": rl_test_m["proxy_sjf_gap_closed"],
            "infer_ms_per_req": round(infer_ms, 4),
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    (RESULT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(RESULT_DIR / "tables" / "rl_finetune_comparison.csv", index=False, encoding="utf-8-sig")
    (RESULT_DIR / "tables" / "rl_finetune_history.json").write_text(
        json.dumps(rl_history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Stage 1 (Supervised HTS-LTR) vs Stage 2 (RL PG-Rank Fine-Tuned) ===")
    print(comp_df.to_string(index=False))
    return {"comparison": comp_rows, "history": rl_history, "best_epoch": best_epoch}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plackett-Luce REINFORCE fine-tuning for LLM scheduling.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=8)
    args = parser.parse_args()
    rl_finetune_hts_ltr(epochs=args.epochs, num_rollouts=args.rollouts)


if __name__ == "__main__":
    main()

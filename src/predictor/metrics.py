"""排序与调度对齐评估指标模块。

除经典 Learning-to-Rank 指标（Kendall's tau-b、Spearman's rho、Pairwise Accuracy、NDCG@k）外，
额外引入面向 LLM 调度的理论 SJF 延迟代理指标（Mean Turnaround Time & Normalized Regret），
将第四章的排序模型精度与第五章的调度收益建立定量桥梁。
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def compute_ndcg_short_first(
    scores: np.ndarray,
    output_lengths: np.ndarray,
    k: int = 100,
) -> float:
    """计算“短请求优先”的 NDCG@k：真实输出越短，相关性增益越高。"""
    n = len(scores)
    k = min(k, n)
    # 相关性定义：将输出长度反向映射至 [0, 1]（最短=1，最长=0）
    max_len = float(np.max(output_lengths))
    min_len = float(np.min(output_lengths))
    denom = max(max_len - min_len, 1.0)
    rel = (max_len - output_lengths.astype(np.float64)) / denom

    pred_order = np.argsort(scores, kind="mergesort")[:k]
    ideal_order = np.argsort(output_lengths, kind="mergesort")[:k]

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum((2.0 ** rel[pred_order] - 1.0) * discounts))
    idcg = float(np.sum((2.0 ** rel[ideal_order] - 1.0) * discounts))
    return dcg / idcg if idcg > 0 else 0.0


def compute_top_quantile_short_recall(
    scores: np.ndarray,
    output_lengths: np.ndarray,
    quantile: float = 0.2,
) -> float:
    """衡量模型预测最优先的前 q 比例请求中，命中真实最短 q 比例请求的召回率。"""
    n = len(scores)
    k = max(1, int(round(n * quantile)))
    pred_top = set(np.argsort(scores, kind="mergesort")[:k].tolist())
    true_top = set(np.argsort(output_lengths, kind="mergesort")[:k].tolist())
    return len(pred_top & true_top) / float(k)


def compute_sjf_scheduling_proxy(
    scores: np.ndarray,
    output_lengths: np.ndarray,
    batch_size: int = 32,
    num_trials: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """轻量单机非抢占批内 SJF 调度理论延迟代理评估。

    在每个试验中随机抽取 batch_size 条同时到达的请求，比较：
      - FCFS（随机到达顺序）
      - LTR（按 predicted_score 升序执行）
      - ORACLE_SJF（按真实 output_length 升序执行）
    的平均完成时间（Mean Completion Time, 单位：仿真步/token），
    并计算 LTR 相比 FCFS 的延迟降幅与相对于 Oracle SJF 的归一化遗憾（Regret）。
    """
    rng = np.random.default_rng(seed)
    n = len(scores)
    fcfs_times, ltr_times, oracle_times = [], [], []

    for _ in range(num_trials):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        lengths = output_lengths[idx].astype(np.float64)
        sc = scores[idx]

        # FCFS: 当前随机顺序的累积完成时间均值
        fcfs_times.append(float(np.mean(np.cumsum(lengths))))
        # LTR: 按预测分数升序排列
        ltr_order = np.argsort(sc, kind="mergesort")
        ltr_times.append(float(np.mean(np.cumsum(lengths[ltr_order]))))
        # Oracle SJF: 按真实长度升序排列
        oracle_order = np.argsort(lengths, kind="mergesort")
        oracle_times.append(float(np.mean(np.cumsum(lengths[oracle_order]))))

    mean_fcfs = float(np.mean(fcfs_times))
    mean_ltr = float(np.mean(ltr_times))
    mean_oracle = float(np.mean(oracle_times))
    gap_closed = (mean_fcfs - mean_ltr) / max(mean_fcfs - mean_oracle, 1e-9)
    reduction_vs_fcfs = (mean_fcfs - mean_ltr) / max(mean_fcfs, 1e-9)

    return {
        "proxy_fcfs_mct": mean_fcfs,
        "proxy_ltr_mct": mean_ltr,
        "proxy_oracle_mct": mean_oracle,
        "proxy_reduction_vs_fcfs": reduction_vs_fcfs,
        "proxy_sjf_gap_closed": gap_closed,
    }


def evaluate_ranking(
    scores: np.ndarray,
    output_lengths: np.ndarray,
    buckets: np.ndarray | None = None,
) -> dict[str, float]:
    """计算全套排序与调度代理指标。"""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    output_lengths = np.asarray(output_lengths, dtype=np.float64).reshape(-1)

    tau_len, _ = kendalltau(scores, output_lengths)
    rho_len, _ = spearmanr(scores, output_lengths)
    metrics = {
        "kendall_tau_b": float(tau_len),
        "spearman_rho": float(rho_len),
        "pairwise_acc": float((tau_len + 1.0) / 2.0),
        "ndcg_at_50": compute_ndcg_short_first(scores, output_lengths, k=50),
        "ndcg_at_200": compute_ndcg_short_first(scores, output_lengths, k=200),
        "top20_short_recall": compute_top_quantile_short_recall(scores, output_lengths, quantile=0.2),
    }
    if buckets is not None:
        tau_bkt, _ = kendalltau(scores, np.asarray(buckets, dtype=np.float64).reshape(-1))
        metrics["bucket_kendall_tau_b"] = float(tau_bkt)

    metrics.update(compute_sjf_scheduling_proxy(scores, output_lengths))
    return metrics

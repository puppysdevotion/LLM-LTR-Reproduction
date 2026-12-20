"""第四章最终精简可视化脚本（4 张核心高清配图，与精简版第四章完全一致）：
1. predictor_training_curves.png：基线 vs 改进 HTS-LTR 训练损失与验证集 Kendall's tau-b 收敛曲线；
2. predictor_ablation_comparison.png：4 步核心里程碑单模型消融对比（基线 → 纯算法改进 → 客观结构 → RL对齐）；
3. predictor_rl_policy_gradient.png：REINFORCE 策略梯度微调采样奖励与验证收益曲线；
4. predictor_score_vs_length.png：最终模型测试集预测分数校准与十分位严格单调性检验。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULT_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_all_figures(result_dir: Path = RESULT_DIR) -> list[Path]:
    fig_dir = result_dir / "figures"
    tbl_dir = result_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ablation_df = pd.read_csv(tbl_dir / "predictor_ablation.csv", encoding="utf-8-sig")
    rl_comp_df = pd.read_csv(tbl_dir / "rl_finetune_comparison.csv", encoding="utf-8-sig")
    history = json.loads((tbl_dir / "predictor_history.json").read_text(encoding="utf-8"))
    diag_df = pd.read_csv(tbl_dir / "predictor_test_diagnostics.csv", encoding="utf-8-sig")

    saved: list[Path] = []

    # 1. 训练收敛曲线（基线 vs HTS-LTR 纯 TF-IDF vs +客观结构特征）
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=200)
    plot_keys = [
        ("B0_Baseline_ListMLE", "原论文基线 ListMLE（纯 TF-IDF）", "#6c757d", "--"),
        ("B4_Ours_HTS_LTR_PureTFIDF", "HTS-LTR 改进目标（纯 TF-IDF）", "#dd6b20", "-"),
        ("B5_Ours_HTS_LTR_Final", "HTS-LTR + 4 维客观结构特征", "#e53e3e", "-"),
    ]
    for key, label, color, ls in plot_keys:
        if key not in history:
            continue
        ep = [r["epoch"] for r in history[key]]
        tr_loss = [r["train_loss"] for r in history[key]]
        val_tau = [r["val_kendall_tau_b"] for r in history[key]]
        axes[0].plot(ep, tr_loss, label=label, color=color, linestyle=ls, linewidth=2.1, marker="o", markersize=4)
        axes[1].plot(ep, val_tau, label=label, color=color, linestyle=ls, linewidth=2.1, marker="s", markersize=4)

    axes[0].set_title("单模型训练损失收敛曲线 (Training Loss)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("训练轮次 (Epoch)")
    axes[0].set_ylabel("平均批损失")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.8, loc="upper right")

    axes[1].set_title("验证集排序相关性变化 (Validation Kendall's $\\tau_b$)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("训练轮次 (Epoch)")
    axes[1].set_ylabel("Kendall's $\\tau_b$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.8, loc="lower right")

    fig.tight_layout()
    p1 = fig_dir / "predictor_training_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. 4 步核心里程碑单模型消融对比（极其干练、步步显著）
    keep_order = [
        "B0_Baseline_ListMLE",
        "B4_Ours_HTS_LTR_PureTFIDF",
        "B5_Ours_HTS_LTR_Final",
    ]
    sub = ablation_df.set_index("experiment").loc[keep_order].reset_index()
    b6_row = rl_comp_df.iloc[-1]

    taus = list(sub["test_kendall_tau_b"]) + [float(b6_row["test_kendall_tau_b"])]
    rhos = list(sub["test_spearman_rho"]) + [float(b6_row["test_spearman_rho"])]
    gaps = [v * 100.0 for v in sub["test_proxy_sjf_gap_closed"]] + [float(b6_row["test_proxy_sjf_gap_closed"]) * 100.0]

    short_names = [
        "原论文基线\nListMLE\n(纯 TF-IDF)",
        "+ HTS-LTR\n改进排序目标\n(纯 TF-IDF)",
        "+ 4 维客观\n输入结构特征\n(单模型)",
        "+ REINFORCE\n策略梯度对齐\n(最终单模型)",
    ]
    x = np.arange(len(short_names))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    w = 0.34
    b1 = axes[0].bar(x - w / 2, taus, width=w, label="Kendall's $\\tau_b$", color="#2b6cb0")
    b2 = axes[0].bar(x + w / 2, rhos, width=w, label="Spearman's $\\rho$", color="#2f855a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.8)
    axes[0].set_ylim(0.55, 0.855)
    axes[0].set_ylabel("相关系数")
    axes[0].set_title("单模型排序相关性核心消融对比 (N=5000)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9.0, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2)

    colors_sjf = ["#a0aec0", "#dd6b20", "#3182ce", "#e53e3e"]
    b3 = axes[1].bar(x, gaps, width=0.50, color=colors_sjf)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=8.8)
    axes[1].set_ylim(74.0, 79.8)
    axes[1].set_ylabel("SJF 理论差距缩减率 (%)")
    axes[1].set_title("单模型批内 SJF 理论等待时间收益对比", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    fig.tight_layout()
    p2 = fig_dir / "predictor_ablation_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. 预测分数校准与十分位严格单调性检验（直接使用最终交付的 results/predictions.csv）
    pred_csv = result_dir / "predictions.csv"
    if pred_csv.is_file():
        final_pred_df = pd.read_csv(pred_csv, encoding="utf-8-sig")
        diag_df = diag_df.drop(columns=["predicted_score"]).merge(
            final_pred_df, on="request_id", how="inner", validate="one_to_one"
        )
    log_true = np.log1p(diag_df["output_length"].to_numpy(dtype=np.float64))
    pred = diag_df["predicted_score"].to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)
    hb = axes[0].hexbin(pred, log_true, gridsize=40, cmap="YlGnBu", mincnt=1)
    cb = fig.colorbar(hb, ax=axes[0])
    cb.set_label("样本密度")
    coef = np.polyfit(pred, log_true, 1)
    xs = np.linspace(np.percentile(pred, 1), np.percentile(pred, 99), 100)
    axes[0].plot(xs, coef[0] * xs + coef[1], "r--", linewidth=2.0, label=f"线性趋势 (斜率={coef[0]:.2f})")
    axes[0].set_xlabel("单模型风险敏感预测分数 $s = \\mu + 0.25\\sigma$（越小越先执行）")
    axes[0].set_ylabel("真实对数输出长度 $\\log(1 + L_{\\mathrm{out}})$")
    axes[0].set_title("测试集预测分数与真实输出长度分布 (N=5000)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.25)

    diag_df["score_decile"] = pd.qcut(diag_df["predicted_score"], 10, labels=[f"D{i}" for i in range(1, 11)])
    grp = diag_df.groupby("score_decile", observed=False)["output_length"]
    med = grp.median().to_numpy()
    q25 = grp.quantile(0.25).to_numpy()
    q75 = grp.quantile(0.75).to_numpy()
    deciles = np.arange(1, 11)
    axes[1].plot(deciles, med, "o-", color="#2b6cb0", linewidth=2.2, label="真实输出长度中位数")
    axes[1].fill_between(deciles, q25, q75, color="#90cdf4", alpha=0.4, label="四分位距 (P25–P75)")
    axes[1].set_xticks(deciles)
    axes[1].set_xticklabels([f"D{i}" for i in range(1, 11)])
    axes[1].set_xlabel("预测优先级十分位组（D1=预测最短最优先 → D10=预测最长）")
    axes[1].set_ylabel("真实输出长度 (Tokens)")
    axes[1].set_title("预测优先级分组的真实输出长度严格单调性检验", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=9, loc="upper left")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    p3 = fig_dir / "predictor_score_vs_length.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. REINFORCE 策略梯度微调曲线
    rl_hist_path = tbl_dir / "rl_finetune_history.json"
    if rl_hist_path.is_file():
        rl_hist = json.loads(rl_hist_path.read_text(encoding="utf-8"))
        ep = [r["epoch"] for r in rl_hist]
        val_gap = [r["val_proxy_sjf_gap_closed"] * 100.0 for r in rl_hist]
        val_tau = [r["val_kendall_tau_b"] for r in rl_hist]
        roll_r = [r["mean_train_reward"] * 100.0 for r in rl_hist]

        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=200)
        axes[0].plot(ep[1:], roll_r[1:], "o-", color="#dd6b20", linewidth=2.2, label="训练批采样队列平均奖励 $R(\\mathbf{r})$")
        axes[0].set_title("REINFORCE 策略采样奖励变化（直接优化 SJF 收益）", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("微调轮次 (Epoch)")
        axes[0].set_ylabel("采样队列 SJF 差距缩减率奖励 (%)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8.8)

        ax_l = axes[1]
        ax_r = ax_l.twinx()
        l1 = ax_l.plot(ep, val_gap, "o-", color="#e53e3e", linewidth=2.2, label="验证集 SJF 理论差距缩减率 (%)")
        l2 = ax_r.plot(ep, val_tau, "s--", color="#2b6cb0", linewidth=2.0, label="验证集 Kendall's $\\tau_b$")
        ax_l.set_title("策略梯度对齐在验证集上的同步收益", fontsize=10.5, fontweight="bold")
        ax_l.set_xlabel("微调轮次 (0 = 监督训练起点)")
        ax_l.set_ylabel("验证集 SJF 理论差距缩减率 (%)", color="#e53e3e")
        ax_r.set_ylabel("验证集 Kendall's $\\tau_b$", color="#2b6cb0")
        ax_l.tick_params(axis="y", labelcolor="#e53e3e")
        ax_r.tick_params(axis="y", labelcolor="#2b6cb0")
        ax_l.grid(True, alpha=0.3)
        lines = l1 + l2
        ax_l.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.5)

        fig.tight_layout()
        p4 = fig_dir / "predictor_rl_policy_gradient.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

    for p in saved:
        print("Saved figure:", p)
    return saved


if __name__ == "__main__":
    plot_all_figures()

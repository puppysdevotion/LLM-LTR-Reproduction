"""绘制第四章 HTS-LTR 单模型排序与策略梯度对齐架构图（矢量风格 PNG）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import RESULT_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _box(ax, x, y, w, h, title, body="", fc="#ebf8ff", ec="#3182ce", title_color="#1a365d", title_fs=10.0, body_fs=8.4, lw=1.6, ls="-", title_y=0.66, body_y=0.30):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center", fontsize=body_fs, color="#2d3748", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, color="#4a5568", lw=1.6, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(arr)


def plot_architecture(out_path: Path = RESULT_DIR / "figures" / "predictor_architecture.png") -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 顶部标题
    ax.text(
        0.5,
        0.955,
        "HTS-LTR 单模型排序与策略梯度对齐整体框架（单条 CPU 推理仅 0.016 ms）",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1a202c",
    )

    # ===== 上半区：在线前向推理主干（实线区域） =====
    bg_inf = FancyBboxPatch(
        (0.015, 0.48),
        0.97,
        0.42,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f7fafc",
        edgecolor="#cbd5e0",
        linewidth=1.2,
    )
    ax.add_patch(bg_inf)
    ax.text(0.03, 0.875, "在线推理主干（单个轻量模型 · 265K 参数 · 零多模型集成）", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#2b6cb0")

    # 1. 输入特征
    _box(ax, 0.035, 0.70, 0.165, 0.125, "提示词 TF-IDF 特征", "2000 维字符级稀疏矩阵\n(data/features/X_*.npz)", fc="#edf2f7", ec="#4a5568", title_color="#2d3748", title_fs=9.3, body_fs=7.8)
    _box(ax, 0.035, 0.525, 0.165, 0.125, "客观输入结构特征", "4 维无词典偏置统计\n(长度/字符/换行结构)", fc="#edf2f7", ec="#4a5568", title_color="#2d3748", title_fs=9.3, body_fs=7.8)

    # 2. 轻量编码骨干
    _box(ax, 0.255, 0.555, 0.215, 0.24, "轻量特征编码骨干", "Concat → 2004 维输入\nLinear(2004→128) + LN + SiLU\nLinear(128→64) + LN + SiLU\n(Dropout=0.25)", fc="#ebf8ff", ec="#3182ce", title_color="#1a365d", title_fs=9.8, body_fs=8.1, title_y=0.80, body_y=0.38)

    # 3. 异方差双输出头
    _box(ax, 0.525, 0.70, 0.145, 0.12, "位置头 μ(x)", "预期对数输出长度", fc="#e6fffa", ec="#319795", title_color="#234e52", title_fs=9.5, body_fs=8.0)
    _box(ax, 0.525, 0.53, 0.145, 0.12, "波动头 log σ(x)", "提问固有随机波动", fc="#fefcbf", ec="#d69e2e", title_color="#744210", title_fs=9.5, body_fs=8.0)

    # 4. 风险敏感打分 & 输出
    _box(ax, 0.72, 0.59, 0.12, 0.17, "风险敏感打分", "s = μ + 0.25σ\n越小越先执行", fc="#fff5f5", ec="#e53e3e", title_color="#9b2c2c", title_fs=9.3, body_fs=8.0)
    _box(ax, 0.875, 0.59, 0.095, 0.17, "调度输入", "predictions.csv\n→ 第五章仿真", fc="#f0fff4", ec="#38a169", title_color="#22543d", title_fs=9.2, body_fs=7.8)

    # 主干箭头
    _arrow(ax, 0.205, 0.76, 0.252, 0.71)
    _arrow(ax, 0.205, 0.59, 0.252, 0.64)
    _arrow(ax, 0.473, 0.71, 0.522, 0.76)
    _arrow(ax, 0.473, 0.64, 0.522, 0.59)
    _arrow(ax, 0.673, 0.76, 0.717, 0.70)
    _arrow(ax, 0.673, 0.59, 0.717, 0.65)
    _arrow(ax, 0.843, 0.675, 0.872, 0.675, color="#2f855a", lw=1.8)

    # ===== 下半区：离线训练优化闭环（虚线区域） =====
    bg_tr = FancyBboxPatch(
        (0.015, 0.045),
        0.97,
        0.38,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#fffaf0",
        edgecolor="#ed8936",
        linewidth=1.3,
        linestyle="--",
    )
    ax.add_patch(bg_tr)
    ax.text(0.03, 0.40, "离线训练优化（仅训练期执行，不增加任何在线推理延迟）", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#c05621")

    # 左侧：HTS-LTR 混合排序目标
    _box(
        ax,
        0.04,
        0.085,
        0.43,
        0.275,
        "HTS-LTR 混合排序目标（+ 零开销 EMA 权重平滑）",
        "① 保对称 Breslow-ListMLE：同桶共享分母不内卷，短桶反比加权保队首\n"
        "② 异方差瑟斯顿-史密斯成对损失：按等待时间差 log(1+Lj-Li) 加权，\n"
        "    分母引入联合不确定性 √(σi²+σj²) 对模糊提问自动轻罚抗噪\n"
        "③ 异方差高斯 NLL：概率校准 (μ, σ) 并消除 ListMLE 尺度漂移",
        fc="#ffffff",
        ec="#dd6b20",
        title_color="#9c4221",
        title_fs=9.6,
        body_fs=8.0,
        title_y=0.82,
        body_y=0.40,
    )

    # 右侧：REINFORCE 策略梯度对齐
    _box(
        ax,
        0.53,
        0.085,
        0.43,
        0.275,
        "Plackett-Luce REINFORCE 策略梯度对齐（直接优化真实延迟）",
        "① 将同一单模型视为随机排队策略 π(r|B)，Gumbel-Top-k 采样 K=8 条队列\n"
        "② 计算真实不可微批内 SJF 等待时间缩减率作为环境奖励 R(r)\n"
        "③ 批内标准化组相对优势 A(k) + 参考策略锚定正则更新同一单模型\n"
        "    （测试集批内等待时间再降 1.04 步，SJF 差距缩减率达 78.64%）",
        fc="#ffffff",
        ec="#e53e3e",
        title_color="#9b2c2c",
        title_fs=9.6,
        body_fs=8.0,
        title_y=0.82,
        body_y=0.40,
    )

    # 连接上下两区的梯度/采样箭头
    _arrow(ax, 0.473, 0.22, 0.527, 0.22, color="#c05621", lw=1.8)
    ax.text(0.50, 0.27, "初始化\n与锚定", ha="center", va="center", fontsize=7.6, color="#9c4221", fontweight="bold")

    # 从输出头到训练目标的虚线反馈
    _arrow(ax, 0.595, 0.525, 0.35, 0.365, color="#dd6b20", lw=1.4, ls="--", rad=-0.08)
    _arrow(ax, 0.78, 0.585, 0.745, 0.365, color="#e53e3e", lw=1.4, ls="--", rad=0.06)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved architecture diagram:", out_path)
    return out_path


if __name__ == "__main__":
    plot_architecture()

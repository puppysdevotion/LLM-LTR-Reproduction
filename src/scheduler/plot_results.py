"""使用逐请求仿真结果生成第五章的延迟对比图与等待间隔分布图。"""

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
import numpy as np

from config import ALGORITHMS, RANDOM_SEED, RESULT_DIR
from src.scheduler.run import RESULT_PATH, SCENARIOS

REQUEST_COUNT = 300
BATCH_SIZE = 8
SEEDS = range(RANDOM_SEED, RANDOM_SEED + 3)
SCENARIO_NAMES = {"poisson": "泊松到达", "burst": "同刻突发到达"}
BLUE, GREEN, RED = "#2b6cb0", "#2f855a", "#e53e3e"


class Samples(NamedTuple):
    latency_per_token: np.ndarray
    max_waiting_time: np.ndarray


def load_samples(csv_path: Path) -> dict[tuple[str, str], Samples]:
    """选取表 5-1 的配置，并确保每个场景、种子、策略都有完整记录。"""
    scenarios = {
        f"{scenario}-s{seed}-n{REQUEST_COUNT}-b{BATCH_SIZE}": scenario
        for scenario in SCENARIOS
        for seed in SEEDS
    }
    runs: dict[tuple[str, str], dict[int, tuple[float, int]]] = {
        (run_id, algorithm): {} for run_id in scenarios for algorithm in ALGORITHMS
    }
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"run_id", "algorithm", "request_id", "latency_per_token", "max_waiting_time"}
        if not required.issubset(reader.fieldnames or ()):
            missing = required.difference(reader.fieldnames or ())
            raise ValueError(f"{csv_path}: missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            key = row["run_id"], row["algorithm"]
            if key not in runs:
                continue
            sample = runs[key]
            try:
                request_id = int(row["request_id"])
                latency = float(row["latency_per_token"])
                wait = int(row["max_waiting_time"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{csv_path}:{reader.line_num}: invalid result") from error
            if request_id in sample or not np.isfinite(latency) or latency <= 0 or wait <= 0:
                raise ValueError(f"{csv_path}:{reader.line_num}: duplicate request or invalid latency/wait")
            sample[request_id] = latency, wait

    pooled: dict[tuple[str, str], list[tuple[float, int]]] = {
        (scenario, algorithm): [] for scenario in SCENARIOS for algorithm in ALGORITHMS
    }
    for (run_id, algorithm), sample in runs.items():
        if len(sample) != REQUEST_COUNT:
            raise ValueError(f"{run_id} / {algorithm}: expected {REQUEST_COUNT} requests, found {len(sample)}")
        if sample.keys() != runs[run_id, ALGORITHMS[0]].keys():
            raise ValueError(f"{run_id} / {algorithm}: request IDs differ across strategies")
        pooled[scenarios[run_id], algorithm].extend(sample.values())
    return {key: Samples(*np.asarray(values).T) for key, values in pooled.items()}


def plot_latency(samples: dict[tuple[str, str], Samples]) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)
    x = np.arange(len(ALGORITHMS))
    width = 0.34
    for ax, scenario in zip(axes, SCENARIOS):
        scores = [samples[scenario, alg].latency_per_token for alg in ALGORITHMS]
        means = [values.mean() for values in scores]
        p90s = [np.quantile(values, 0.90) for values in scores]
        mean_bars = ax.bar(x - width / 2, means, width, label="均值", color=BLUE)
        p90_bars = ax.bar(x + width / 2, p90s, width, label="P90", color=GREEN)
        for bars in (mean_bars, p90_bars):
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.2)
        ax.set_xticks(x, ALGORITHMS, fontsize=8.8)
        ax.set_ylim(0, 1.15 * max(*means, *p90s))
        ax.set_ylabel("每 token 延迟 (步/token)")
        ax.set_title(f"{SCENARIO_NAMES[scenario]}下的每 token 延迟", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


def plot_wait_cdf(samples: dict[tuple[str, str], Samples]) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200, sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        log_axis = scenario == "poisson"
        left = 0.85 if log_axis else 0
        right = 1.08 * max(samples[scenario, alg].max_waiting_time.max() for alg in ("LTR", "LTR_FAIR"))
        for algorithm, color, linestyle in (("LTR", BLUE, "--"), ("LTR_FAIR", RED, "-")):
            waits = samples[scenario, algorithm].max_waiting_time
            values, counts = np.unique(waits, return_counts=True)
            p90 = np.quantile(waits, 0.90)
            ax.step(
                np.r_[left, values, right], np.r_[0, counts.cumsum() / waits.size, 1],
                where="post", color=color, linestyle=linestyle, linewidth=2.1,
                label=f"{algorithm} (P90={p90:,.2f} 步)",
            )
            ax.vlines(p90, 0, 0.9, color=color, linestyles=":", linewidth=1.3)
        ax.axhline(0.9, color="#6c757d", linestyle="--", linewidth=1)
        if log_axis:
            ax.set_xscale("log")
            ax.set_xlabel("最大等待间隔 (步，对数刻度)")
        else:
            ax.set_xlabel("最大等待间隔 (步)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 0.9, 1]))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlim(left, right)
        ax.set_ylim(0, 1.04)
        ax.set_title(f"{SCENARIO_NAMES[scenario]}下的最大等待间隔分布", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.8, loc="lower right")
    axes[0].set_ylabel("累计请求比例")
    fig.tight_layout()
    return fig


def plot_all_figures(csv_path: Path = RESULT_PATH, output_dir: Path = RESULT_DIR / "figures") -> list[Path]:
    samples = load_samples(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    charts = (
        (plot_latency, "scheduler_latency_comparison.png"),
        (plot_wait_cdf, "scheduler_wait_cdf.png"),
    )
    saved = []
    with plt.rc_context({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }):
        for draw, filename in charts:
            path = output_dir / filename
            fig = draw(samples)
            try:
                fig.savefig(path, bbox_inches="tight")
            finally:
                plt.close(fig)
            saved.append(path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULT_PATH, help="逐请求仿真 CSV 路径")
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR / "figures", help="图片输出目录")
    args = parser.parse_args()
    try:
        for path in plot_all_figures(args.input, args.output_dir):
            print("Saved figure:", path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

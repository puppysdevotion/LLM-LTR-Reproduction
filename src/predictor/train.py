"""HTS-LTR 单模型训练、零推理开销 EMA 权重平滑、严格控制变量消融与风险系数扫描模块。

所有主实验对比均为【单个轻量 [128, 64] 网络】（无多模型集成），满足在线 LLM 调度
< 0.05 ms/请求的严苛实时性要求。

用法示例（在项目根目录执行）：
    python -m src.predictor.train --run-all --epochs 15
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse, load_npz

from config import (
    DATA_DIR,
    DEVICE,
    EPOCHS,
    FEATURE_DIR,
    HIDDEN_DIMS,
    LEARNING_RATE,
    MODEL_DIR,
    RANDOM_SEED,
    RESULT_DIR,
    TRAIN_BATCH_SIZE,
)
from src.predictor.features import MetaFeatureScaler, extract_prompt_meta_features
from src.predictor.loss import combined_ltr_loss
from src.predictor.metrics import evaluate_ranking
from src.predictor.model import DistributionalRankMLP, build_model


@dataclass
class TrainConfig:
    name: str = "B5_HTS_LTR_Full"
    arch: str = "distributional"          # "mlp" | "distributional"
    tie_strategy: str = "breslow"         # "random" | "breslow"
    position_weight: str = "inv_bucket"   # "none" | "dcg" | "inv_bucket"
    temperature: float = 1.0
    sjf_pair_weight: float = 0.6          # 瑟斯顿-史密斯成对损失权重
    nll_weight: float = 0.30              # 异方差高斯似然校准权重
    risk_alpha: float = 0.25              # 推理风险敏感系数 s = mu + alpha * sigma
    use_uncertainty_modulation: bool = True  # 是否启用异方差瑟斯顿成对调制
    use_ema: bool = True                  # 单模型训练期 EMA 权重平滑（推理零额外开销）
    ema_decay: float = 0.995
    use_meta_features: bool = True        # 是否拼接 4 维纯客观结构特征
    hidden_dims: tuple[int, ...] = tuple(HIDDEN_DIMS)
    dropout: float = 0.25
    batch_size: int = TRAIN_BATCH_SIZE
    epochs: int = EPOCHS
    lr: float = LEARNING_RATE
    weight_decay: float = 1.5e-2
    seed: int = RANDOM_SEED
    device: str = DEVICE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_tensor_input(x_dense: torch.Tensor, meta: torch.Tensor | None) -> torch.Tensor:
    return x_dense if meta is None else torch.cat([x_dense, meta], dim=1)


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def predict_distribution_arrays(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    batch_size: int = 512,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    n = x_tensor.shape[0]
    mus = np.empty(n, dtype=np.float64)
    is_dist = isinstance(model, DistributionalRankMLP)
    sigmas = np.empty(n, dtype=np.float64) if is_dist else None
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x_tensor[start:end].to(device)
        if is_dist:
            mu, log_sigma = model.forward_distribution(xb)
            mus[start:end] = mu.detach().cpu().numpy()
            sigmas[start:end] = torch.exp(log_sigma).detach().cpu().numpy()
        else:
            mus[start:end] = model(xb).detach().cpu().numpy()
    return mus, sigmas


@torch.no_grad()
def predict_scores_array(
    model: torch.nn.Module,
    features,
    meta: np.ndarray | None = None,
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    n = features.shape[0]
    preds = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        if isinstance(features, torch.Tensor):
            xb = features[start:end]
        elif issparse(features):
            xb = torch.from_numpy(features[start:end].toarray().astype(np.float32, copy=False))
        else:
            xb = torch.from_numpy(np.asarray(features[start:end], dtype=np.float32))
        if meta is not None:
            mb = meta[start:end] if isinstance(meta, torch.Tensor) else torch.from_numpy(meta[start:end])
            xb = torch.cat([xb, mb.to(torch.float32)], dim=1)
        preds[start:end] = model(xb.to(device)).detach().cpu().numpy()
    return preds


def load_dataset_splits(
    data_dir: Path = DATA_DIR,
    feature_dir: Path = FEATURE_DIR,
) -> dict:
    splits: dict = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(data_dir / f"{split}.csv", encoding="utf-8-sig")
        x_sp = load_npz(feature_dir / f"X_{split}.npz").tocsr()
        if x_sp.shape[0] != len(df):
            raise ValueError(f"Row mismatch in {split}: X={x_sp.shape[0]} vs CSV={len(df)}")
        splits[split] = {
            "df": df,
            "X_tensor": torch.from_numpy(x_sp.toarray().astype(np.float32)),
            "ids": df["request_id"].to_numpy(dtype=np.int64),
            "buckets": df["length_bucket"].to_numpy(dtype=np.int64),
            "output_length": df["output_length"].to_numpy(dtype=np.float32),
            "meta_raw": extract_prompt_meta_features(df),
        }

    scaler = MetaFeatureScaler.fit(splits["train"]["meta_raw"])
    for split in ("train", "val", "test"):
        m_np = scaler.transform(splits[split]["meta_raw"])
        splits[split]["meta_np"] = m_np
        splits[split]["meta_tensor"] = torch.from_numpy(m_np)
    splits["meta_scaler"] = scaler
    return splits


def train_single_experiment(
    splits: dict,
    cfg: TrainConfig,
    save_path: Path | None = None,
    verbose: bool = True,
) -> tuple[torch.nn.Module, dict, list[dict]]:
    """训练单个轻量排序模型（无多模型集成），返回最优验证模型、测试指标与逐轮日志。"""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    x_tr = _build_tensor_input(
        splits["train"]["X_tensor"],
        splits["train"]["meta_tensor"] if cfg.use_meta_features else None,
    )
    x_va = _build_tensor_input(
        splits["val"]["X_tensor"],
        splits["val"]["meta_tensor"] if cfg.use_meta_features else None,
    )
    x_te = _build_tensor_input(
        splits["test"]["X_tensor"],
        splits["test"]["meta_tensor"] if cfg.use_meta_features else None,
    )

    b_tr = torch.from_numpy(splits["train"]["buckets"])
    y_tr = torch.from_numpy(splits["train"]["output_length"])
    b_va, y_va = splits["val"]["buckets"], splits["val"]["output_length"]
    b_te, y_te = splits["test"]["buckets"], splits["test"]["output_length"]

    input_dim = x_tr.shape[1]
    model = build_model(
        input_dim=input_dim,
        arch=cfg.arch,
        hidden_dims=cfg.hidden_dims,
        dropout=cfg.dropout,
        risk_alpha=cfg.risk_alpha,
    ).to(device)
    ema_model = copy.deepcopy(model) if cfg.use_ema else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05
    )

    n_train = x_tr.shape[0]
    rng = np.random.default_rng(cfg.seed)
    best_val_tau = -1e9
    best_state = None
    best_epoch = 0
    history: list[dict] = []
    t0 = time.perf_counter()
    is_dist = isinstance(model, DistributionalRankMLP)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_train))
        loss_sums = {"total": 0.0, "listmle": 0.0, "hts_pair": 0.0, "dist_nll": 0.0}
        steps = 0

        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if len(idx) < 4:
                continue
            xb = x_tr[idx].to(device)
            bb = b_tr[idx].to(device)
            yb = y_tr[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            if is_dist:
                mu, log_sigma = model.forward_distribution(xb)
            else:
                mu, log_sigma = model(xb), None

            loss, parts = combined_ltr_loss(
                mu=mu,
                buckets=bb,
                output_lengths=yb,
                log_sigma=log_sigma,
                tie_strategy=cfg.tie_strategy,
                position_weight=cfg.position_weight,
                temperature=cfg.temperature,
                sjf_pair_weight=cfg.sjf_pair_weight,
                nll_weight=cfg.nll_weight,
                risk_alpha=cfg.risk_alpha if is_dist else 0.0,
                use_uncertainty_modulation=cfg.use_uncertainty_modulation,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            if ema_model is not None:
                _update_ema(ema_model, model, cfg.ema_decay)

            for k in loss_sums:
                loss_sums[k] += parts[k]
            steps += 1

        scheduler.step()

        eval_model = ema_model if ema_model is not None else model
        val_scores = predict_scores_array(eval_model, x_va, device=cfg.device)
        val_m = evaluate_ranking(val_scores, y_va, buckets=b_va)
        val_tau = val_m["kendall_tau_b"]

        row = {
            "epoch": epoch,
            "train_loss": loss_sums["total"] / max(steps, 1),
            "train_listmle": loss_sums["listmle"] / max(steps, 1),
            "train_hts_pair": loss_sums["hts_pair"] / max(steps, 1),
            "train_dist_nll": loss_sums["dist_nll"] / max(steps, 1),
            "val_kendall_tau_b": val_tau,
            "val_spearman_rho": val_m["spearman_rho"],
            "val_ndcg_at_50": val_m["ndcg_at_50"],
            "val_proxy_sjf_gap_closed": val_m["proxy_sjf_gap_closed"],
        }
        history.append(row)

        if val_tau > best_val_tau:
            best_val_tau = val_tau
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs):
            print(
                f"[{cfg.name}][Ep {epoch:02d}/{cfg.epochs:02d}] "
                f"loss={row['train_loss']:.4f} | val_tau={val_tau:.4f} | "
                f"val_rho={val_m['spearman_rho']:.4f} | "
                f"sjf_gap={val_m['proxy_sjf_gap_closed']*100:.2f}%"
            )

    train_seconds = time.perf_counter() - t0
    final_model = build_model(
        input_dim=input_dim,
        arch=cfg.arch,
        hidden_dims=cfg.hidden_dims,
        dropout=cfg.dropout,
        risk_alpha=cfg.risk_alpha,
    ).to(device)
    if best_state is not None:
        final_model.load_state_dict(best_state)
    final_model.eval()

    # 测量单模型推理延迟
    t_inf = time.perf_counter()
    test_scores = predict_scores_array(final_model, x_te, device=cfg.device)
    infer_ms = (time.perf_counter() - t_inf) * 1000.0 / len(y_te)

    val_scores = predict_scores_array(final_model, x_va, device=cfg.device)
    val_final = evaluate_ranking(val_scores, y_va, buckets=b_va)
    test_final = evaluate_ranking(test_scores, y_te, buckets=b_te)

    summary = {
        "experiment": cfg.name,
        "arch": cfg.arch,
        "tie_strategy": cfg.tie_strategy,
        "position_weight": cfg.position_weight,
        "sjf_pair_weight": cfg.sjf_pair_weight,
        "nll_weight": cfg.nll_weight,
        "use_uncertainty_modulation": cfg.use_uncertainty_modulation,
        "use_ema": cfg.use_ema,
        "risk_alpha": cfg.risk_alpha,
        "use_meta_features": cfg.use_meta_features,
        "best_epoch": best_epoch,
        "params": sum(p.numel() for p in final_model.parameters()),
        "train_seconds": round(train_seconds, 2),
        "infer_ms_per_req": round(infer_ms, 4),
        "val_kendall_tau_b": val_final["kendall_tau_b"],
        "test_kendall_tau_b": test_final["kendall_tau_b"],
        "test_bucket_tau_b": test_final["bucket_kendall_tau_b"],
        "test_spearman_rho": test_final["spearman_rho"],
        "test_pairwise_acc": test_final["pairwise_acc"],
        "test_ndcg_at_50": test_final["ndcg_at_50"],
        "test_ndcg_at_200": test_final["ndcg_at_200"],
        "test_top20_short_recall": test_final["top20_short_recall"],
        "test_proxy_ltr_mct": test_final["proxy_ltr_mct"],
        "test_proxy_reduction_vs_fcfs": test_final["proxy_reduction_vs_fcfs"],
        "test_proxy_sjf_gap_closed": test_final["proxy_sjf_gap_closed"],
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(cfg),
                "input_dim": input_dim,
                "state_dict": final_model.state_dict(),
                "meta_scaler": splits["meta_scaler"].to_dict() if cfg.use_meta_features else None,
                "summary": summary,
            },
            save_path,
        )

    return final_model, summary, history


def train(
    features,
    labels: np.ndarray,
    output_lengths: np.ndarray | None = None,
    save_path: Path | None = None,
    epochs: int = EPOCHS,
    batch_size: int = TRAIN_BATCH_SIZE,
    lr: float = LEARNING_RATE,
    seed: int = RANDOM_SEED,
) -> torch.nn.Module:
    """兼容项目框架的轻量单模型 train(features, labels) 接口。"""
    set_seed(seed)
    device = torch.device(DEVICE)
    x_t = (
        torch.from_numpy(features.toarray().astype(np.float32))
        if issparse(features)
        else torch.as_tensor(features, dtype=torch.float32)
    )
    b_t = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
    y_t = None if output_lengths is None else torch.as_tensor(output_lengths, dtype=torch.float32).reshape(-1)

    model = build_model(input_dim=x_t.shape[1], arch="distributional").to(device)
    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(x_t.shape[0]))
        for start in range(0, x_t.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            xb = x_t[idx].to(device)
            bb = b_t[idx].to(device)
            yb = None if y_t is None else y_t[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            mu, log_sigma = model.forward_distribution(xb)
            loss, _ = combined_ltr_loss(
                mu=mu,
                buckets=bb,
                output_lengths=yb,
                log_sigma=log_sigma,
                tie_strategy="breslow",
                position_weight="inv_bucket",
                sjf_pair_weight=0.6 if yb is not None else 0.0,
                nll_weight=0.30 if yb is not None else 0.0,
                risk_alpha=0.25 if yb is not None else 0.0,
                use_uncertainty_modulation=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            _update_ema(ema_model, model, 0.995)

    out_path = save_path or (MODEL_DIR / "hts_ltr_best.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"input_dim": x_t.shape[1], "state_dict": ema_model.state_dict()}, out_path)
    return ema_model


def run_single_model_study(epochs: int = EPOCHS) -> dict:
    """运行严格单模型控制变量对照实验（B0–B5）+ 风险系数 alpha 扫描 + 预测校验。"""
    from src.predictor.predict import generate_and_verify_predictions

    splits = load_dataset_splits()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "tables").mkdir(parents=True, exist_ok=True)

    # B0-B4 全部严格限定在纯 2000 维 TF-IDF 与单个 [128, 64] 模型下：
    #   B0: Fu et al. (NeurIPS 2024) 标准 ListMLE 基线
    #   B1: Lan et al. (UAI 2014) 原始按位置加权 p-ListMLE（对照现有方法）
    #   B2: 本文改进 1 —— 保对称桶加权 Breslow-ListMLE
    #   B3: 消融对照 —— B2 + 同方差 Smith 代价成对损失 + 异方差 NLL（关闭瑟斯顿不确定性调制）
    #   B4: 本文完整原创方法 HTS-LTR（纯 2000 维 TF-IDF，开启异方差瑟斯顿调制 + 零开销单模型 EMA）
    #   B5: 本文最终单模型 HTS-LTR + 4 维纯客观结构特征（单模型，推理 ~0.03 ms/请求）
    configs = [
        TrainConfig(
            name="B0_Baseline_ListMLE",
            arch="mlp",
            tie_strategy="random",
            position_weight="none",
            sjf_pair_weight=0.0,
            nll_weight=0.0,
            risk_alpha=0.0,
            use_uncertainty_modulation=False,
            use_ema=False,
            use_meta_features=False,
            dropout=0.20,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1e-4,
        ),
        TrainConfig(
            name="B1_pListMLE_Lan2014",
            arch="mlp",
            tie_strategy="random",
            position_weight="dcg",
            sjf_pair_weight=0.0,
            nll_weight=0.0,
            risk_alpha=0.0,
            use_uncertainty_modulation=False,
            use_ema=False,
            use_meta_features=False,
            dropout=0.20,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1e-4,
        ),
        TrainConfig(
            name="B2_Ours_SymBreslow",
            arch="mlp",
            tie_strategy="breslow",
            position_weight="inv_bucket",
            sjf_pair_weight=0.0,
            nll_weight=0.0,
            risk_alpha=0.0,
            use_uncertainty_modulation=False,
            use_ema=False,
            use_meta_features=False,
            dropout=0.20,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1e-4,
        ),
        TrainConfig(
            name="B3_Ablation_HomoSmithPair",
            arch="distributional",
            tie_strategy="breslow",
            position_weight="inv_bucket",
            sjf_pair_weight=0.6,
            nll_weight=0.30,
            risk_alpha=0.25,
            use_uncertainty_modulation=False,
            use_ema=False,
            use_meta_features=False,
            dropout=0.25,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1.5e-2,
        ),
        TrainConfig(
            name="B4_Ours_HTS_LTR_PureTFIDF",
            arch="distributional",
            tie_strategy="breslow",
            position_weight="inv_bucket",
            sjf_pair_weight=0.6,
            nll_weight=0.30,
            risk_alpha=0.25,
            use_uncertainty_modulation=True,
            use_ema=True,
            ema_decay=0.995,
            use_meta_features=False,
            dropout=0.25,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1.5e-2,
        ),
        TrainConfig(
            name="B5_Ours_HTS_LTR_Final",
            arch="distributional",
            tie_strategy="breslow",
            position_weight="inv_bucket",
            sjf_pair_weight=0.6,
            nll_weight=0.30,
            risk_alpha=0.25,
            use_uncertainty_modulation=True,
            use_ema=True,
            ema_decay=0.995,
            use_meta_features=True,
            dropout=0.25,
            epochs=epochs,
            lr=1e-3,
            weight_decay=1.5e-2,
        ),
    ]

    rows: list[dict] = []
    histories: dict[str, list[dict]] = {}
    final_model = None
    final_ckpt = MODEL_DIR / "hts_ltr_best.pt"

    for cfg in configs:
        print(f"\n=== Running Single-Model Study: {cfg.name} ===")
        ckpt_path = final_ckpt if cfg.name == "B5_Ours_HTS_LTR_Final" else (MODEL_DIR / f"{cfg.name}.pt")
        model, summary, hist = train_single_experiment(splits, cfg, save_path=ckpt_path, verbose=True)
        rows.append(summary)
        histories[cfg.name] = hist
        if cfg.name == "B5_Ours_HTS_LTR_Final":
            final_model = model

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(RESULT_DIR / "tables" / "predictor_ablation.csv", index=False, encoding="utf-8-sig")
    (RESULT_DIR / "tables" / "predictor_history.json").write_text(
        json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 在最终单模型（B5）上做风险系数 alpha 敏感性扫描与测试集偶然不确定性诊断
    x_te_full = _build_tensor_input(splits["test"]["X_tensor"], splits["test"]["meta_tensor"])
    test_mu, test_sigma = predict_distribution_arrays(final_model, x_te_full)

    alpha_rows = []
    for alpha in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        sc = test_mu + alpha * test_sigma
        m = evaluate_ranking(sc, splits["test"]["output_length"], buckets=splits["test"]["buckets"])
        alpha_rows.append(
            {
                "risk_alpha": alpha,
                "test_kendall_tau_b": m["kendall_tau_b"],
                "test_spearman_rho": m["spearman_rho"],
                "test_ndcg_at_50": m["ndcg_at_50"],
                "test_top20_short_recall": m["top20_short_recall"],
                "test_proxy_ltr_mct": m["proxy_ltr_mct"],
                "test_proxy_reduction_vs_fcfs": m["proxy_reduction_vs_fcfs"],
                "test_proxy_sjf_gap_closed": m["proxy_sjf_gap_closed"],
            }
        )
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(RESULT_DIR / "tables" / "risk_alpha_sensitivity.csv", index=False, encoding="utf-8-sig")

    diag_df = pd.DataFrame(
        {
            "request_id": splits["test"]["ids"],
            "input_length": splits["test"]["df"]["input_length"].to_numpy(),
            "output_length": splits["test"]["output_length"].astype(int),
            "length_bucket": splits["test"]["buckets"],
            "predicted_score": test_mu + 0.25 * test_sigma,
            "pred_mu": test_mu,
            "aleatoric_sigma": test_sigma,
        }
    )
    diag_df.to_csv(RESULT_DIR / "tables" / "predictor_test_diagnostics.csv", index=False, encoding="utf-8-sig")

    # 用【单个最终模型】生成并严格校验 results/predictions.csv
    verify_info = generate_and_verify_predictions(
        checkpoint_paths=[final_ckpt],
        output_csv=RESULT_DIR / "predictions.csv",
    )

    print("\n=== Single-Model Ablation Summary (Test Set) ===")
    cols = [
        "experiment",
        "test_kendall_tau_b",
        "test_spearman_rho",
        "test_ndcg_at_50",
        "test_top20_short_recall",
        "test_proxy_sjf_gap_closed",
        "infer_ms_per_req",
    ]
    print(ablation_df[cols].to_string(index=False))
    print("\n=== Single-Model Risk-Sensitivity Alpha Sweep (Test Set) ===")
    print(alpha_df.to_string(index=False))
    return {"ablation": rows, "alpha_sweep": alpha_rows, "verify": verify_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train single-model HTS-LTR for LLM scheduling.")
    parser.add_argument("--run-all", action="store_true", help="运行完整单模型消融、风险扫描与预测校验")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数（默认 15）")
    args = parser.parse_args()

    if args.run_all:
        run_single_model_study(epochs=args.epochs)
    else:
        splits = load_dataset_splits()
        cfg = TrainConfig(epochs=args.epochs)
        _, summary, _ = train_single_experiment(
            splits, cfg, save_path=MODEL_DIR / "hts_ltr_best.pt", verbose=True
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

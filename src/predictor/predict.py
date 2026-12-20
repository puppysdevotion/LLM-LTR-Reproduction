"""测试集推理、results/predictions.csv 生成与严格接口核对模块。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz

from config import DATA_DIR, DEVICE, FEATURE_DIR, HIDDEN_DIMS, MODEL_DIR, RESULT_DIR
from src.predictor.features import MetaFeatureScaler, extract_prompt_meta_features
from src.predictor.metrics import evaluate_ranking
from src.predictor.model import build_model
from src.predictor.train import predict_scores_array


def predict(
    model: torch.nn.Module,
    features,
    ids: np.ndarray | list[int],
    meta: np.ndarray | None = None,
    device: str = DEVICE,
) -> pd.DataFrame:
    """按 request_id 输出 predicted_score（兼容项目框架接口）。"""
    scores = predict_scores_array(model, features, meta=meta, device=device)
    if len(scores) != len(ids):
        raise ValueError(f"Length mismatch: scores={len(scores)} vs ids={len(ids)}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite values detected in predicted_score.")
    return pd.DataFrame(
        {
            "request_id": np.asarray(ids, dtype=np.int64),
            "predicted_score": scores.astype(np.float64),
        }
    )


def _load_model_from_checkpoint(ckpt_path: Path, device: str = DEVICE):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = build_model(
        input_dim=ckpt["input_dim"],
        arch=cfg.get("arch", "distributional"),
        hidden_dims=tuple(cfg.get("hidden_dims", HIDDEN_DIMS)),
        dropout=cfg.get("dropout", 0.25),
        risk_alpha=cfg.get("risk_alpha", 0.25),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler_dict = ckpt.get("meta_scaler")
    scaler = MetaFeatureScaler.from_dict(scaler_dict) if scaler_dict is not None else None
    return model, scaler, cfg


def verify_predictions_file(
    pred_csv: Path = RESULT_DIR / "predictions.csv",
    test_csv: Path = DATA_DIR / "test.csv",
) -> dict:
    """严格核对 predictions.csv 的编码、字段、有限性、request_id 一一对应及排序方向。"""
    raw_bytes = pred_csv.read_bytes()
    has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    if not has_utf8_bom:
        raise ValueError("predictions.csv must be encoded with UTF-8 BOM (utf-8-sig).")

    pred_df = pd.read_csv(pred_csv, encoding="utf-8-sig")
    test_df = pd.read_csv(test_csv, encoding="utf-8-sig")

    expected_cols = ["request_id", "predicted_score"]
    if list(pred_df.columns) != expected_cols:
        raise ValueError(f"Unexpected columns: {list(pred_df.columns)} != {expected_cols}")

    if len(pred_df) != len(test_df):
        raise ValueError(f"Row count mismatch: {len(pred_df)} != {len(test_df)}")

    if pred_df["request_id"].nunique() != len(pred_df):
        raise ValueError("Duplicate request_id found in predictions.csv.")

    pred_ids = pred_df["request_id"].to_numpy(dtype=np.int64)
    test_ids = test_df["request_id"].to_numpy(dtype=np.int64)
    if set(pred_ids.tolist()) != set(test_ids.tolist()):
        raise ValueError("request_id set mismatch between predictions.csv and test.csv.")

    exact_order_match = bool(np.array_equal(pred_ids, test_ids))
    scores = pred_df["predicted_score"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite predicted_score detected.")

    merged = test_df[["request_id", "output_length", "length_bucket"]].merge(
        pred_df, on="request_id", how="inner", validate="one_to_one"
    )
    if len(merged) != len(test_df):
        raise ValueError("One-to-one merge failed.")

    metrics = evaluate_ranking(
        merged["predicted_score"].to_numpy(),
        merged["output_length"].to_numpy(),
        buckets=merged["length_bucket"].to_numpy(),
    )
    if metrics["kendall_tau_b"] <= 0:
        raise ValueError(f"Direction check failed: kendall_tau_b={metrics['kendall_tau_b']:.4f} <= 0.")

    return {
        "status": "PASS",
        "pred_csv": str(pred_csv),
        "rows": int(len(pred_df)),
        "utf8_bom": has_utf8_bom,
        "exact_order_match": exact_order_match,
        "id_set_match": True,
        "all_finite": True,
        "score_min": float(np.min(scores)),
        "score_median": float(np.median(scores)),
        "score_max": float(np.max(scores)),
        "test_metrics": metrics,
    }


def generate_and_verify_predictions(
    checkpoint_paths: list[Path],
    output_csv: Path = RESULT_DIR / "predictions.csv",
    data_dir: Path = DATA_DIR,
    feature_dir: Path = FEATURE_DIR,
) -> dict:
    """加载单个或多个权重，在测试集上推理、测速、保存并校验 predictions.csv。"""
    test_df = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    x_test = load_npz(feature_dir / "X_test.npz").tocsr()
    ids = test_df["request_id"].to_numpy(dtype=np.int64)
    meta_raw = extract_prompt_meta_features(test_df)

    all_scores = []
    t0 = time.perf_counter()
    for p in checkpoint_paths:
        model, scaler, cfg = _load_model_from_checkpoint(p, device=DEVICE)
        meta = scaler.transform(meta_raw) if (scaler is not None and cfg.get("use_meta_features", False)) else None
        df_pred = predict(model, x_test, ids, meta=meta, device=DEVICE)
        all_scores.append(df_pred["predicted_score"].to_numpy(dtype=np.float64))
    total_infer_sec = time.perf_counter() - t0

    mean_scores = np.mean(all_scores, axis=0)
    out_df = pd.DataFrame(
        {
            "request_id": ids,
            "predicted_score": np.round(mean_scores, 6),
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    verify_res = verify_predictions_file(output_csv, data_dir / "test.csv")
    verify_res["num_models"] = len(checkpoint_paths)
    verify_res["total_inference_sec"] = round(total_infer_sec, 4)
    verify_res["ms_per_request"] = round(total_infer_sec * 1000.0 / len(ids), 4)

    report_path = RESULT_DIR / "tables" / "prediction_verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(verify_res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[VERIFY PASS] {output_csv} | rows={verify_res['rows']} | "
        f"order_match={verify_res['exact_order_match']} | "
        f"tau_b={verify_res['test_metrics']['kendall_tau_b']:.4f} | "
        f"latency={verify_res['ms_per_request']:.4f} ms/req"
    )
    return verify_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify results/predictions.csv.")
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        print(json.dumps(verify_predictions_file(), indent=2, ensure_ascii=False))
        return

    default_rl = MODEL_DIR / "hts_ltr_rl.pt"
    ckpts = args.checkpoints or [default_rl if default_rl.is_file() else (MODEL_DIR / "hts_ltr_best.pt")]
    generate_and_verify_predictions(ckpts)


if __name__ == "__main__":
    main()

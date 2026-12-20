"""无偏提示词客观结构特征模块（零人工词典偏置、零标签泄漏）。

组长生成的 2000 维字符级 TF-IDF 特征经行级 L2 归一化后，消除了两个客观输入属性：
  1) 提示词绝对 token 长度（log(1 + input_length)）；
  2) Alpaca 指令格式中是否携带独立 input 上下文段（由换行结构直接标识，非人工词典）。

本模块仅提取上述 4 维纯客观结构统计量（全部严格来自 prompt 与 input_length），
并仅在训练集上拟合均值与方差，完全避免启发式规则词典与数据泄漏。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OBJECTIVE_META_NAMES = [
    "log_input_length",
    "log_char_length",
    "has_context_newline",
    "log_newline_count",
]


def extract_prompt_meta_features(df: pd.DataFrame) -> np.ndarray:
    """仅从 prompt 与 input_length 提取 4 维客观结构特征（无任何人工关键词规则）。"""
    prompts = df["prompt"].fillna("").astype(str).tolist()
    input_lengths = df["input_length"].to_numpy(dtype=np.float32)

    n = len(prompts)
    feats = np.zeros((n, len(OBJECTIVE_META_NAMES)), dtype=np.float32)
    for i, text in enumerate(prompts):
        nl = text.count("\n")
        feats[i, 0] = np.log1p(max(float(input_lengths[i]), 1.0))
        feats[i, 1] = np.log1p(max(float(len(text)), 1.0))
        feats[i, 2] = 1.0 if nl > 0 else 0.0
        feats[i, 3] = np.log1p(float(nl))
    return feats


@dataclass
class MetaFeatureScaler:
    """仅在训练集上拟合均值与标准差的轻量标准化器（可安全序列化为 JSON 字典）。"""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "MetaFeatureScaler":
        mean = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "MetaFeatureScaler":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )

"""HTS-LTR 排序模型单元测试：验证方向约定、保对称 Breslow 块对称性、异方差瑟斯顿调制特性与模型前向。"""

import unittest

import numpy as np
import pandas as pd
import torch

from src.predictor.features import MetaFeatureScaler, extract_prompt_meta_features
from src.predictor.loss import combined_ltr_loss, listmle, thurstone_smith_pairwise_loss
from src.predictor.model import DistributionalRankMLP


class TestHTSLTRPredictor(unittest.TestCase):
    def test_listmle_direction_smaller_score_first(self):
        buckets = torch.tensor([0, 1, 2, 5, 10], dtype=torch.long)
        good_scores = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0], dtype=torch.float32)
        bad_scores = torch.tensor([8.0, 4.0, 2.0, 1.0, 0.5], dtype=torch.float32)
        for strat in ("random", "breslow"):
            self.assertLess(
                listmle(good_scores, buckets, tie_strategy=strat).item(),
                listmle(bad_scores, buckets, tie_strategy=strat).item(),
            )

    def test_symmetry_preserving_breslow_vs_broken_dcg(self):
        # 相同桶号样本互换预测分数时，本文保对称 Breslow-ListMLE 严格不变
        buckets = torch.tensor([0, 0, 3, 3, 8], dtype=torch.long)
        s1 = torch.tensor([1.0, 2.5, 3.0, 4.2, 6.0], dtype=torch.float32)
        s2 = torch.tensor([2.5, 1.0, 4.2, 3.0, 6.0], dtype=torch.float32)
        l1 = listmle(s1, buckets, tie_strategy="breslow", position_weight="inv_bucket")
        l2 = listmle(s2, buckets, tie_strategy="breslow", position_weight="inv_bucket")
        self.assertAlmostEqual(l1.item(), l2.item(), places=6)

    def test_thurstone_uncertainty_attenuates_noisy_pair_loss(self):
        # 当某逆序对的不确定性 sigma 更大时，异方差瑟斯顿调制应衰减其过度尖锐的梯度惩罚
        lengths = torch.tensor([5.0, 100.0])
        buckets = torch.tensor([0, 10])
        bad_scores = torch.tensor([4.0, 1.0])  # 严重错排
        low_sigma = torch.tensor([0.3, 0.3])
        high_sigma = torch.tensor([1.8, 1.8])
        l_low = thurstone_smith_pairwise_loss(bad_scores, buckets, lengths, sigma=low_sigma, use_uncertainty_modulation=True)
        l_high = thurstone_smith_pairwise_loss(bad_scores, buckets, lengths, sigma=high_sigma, use_uncertainty_modulation=True)
        self.assertGreater(l_low.item(), l_high.item())

    def test_distributional_model_and_hts_loss(self):
        m = DistributionalRankMLP(input_dim=32, hidden_dims=(16, 8), risk_alpha=0.25)
        x = torch.randn(16, 32)
        mu, log_sigma = m.forward_distribution(x)
        lengths = torch.randint(1, 200, (16,)).float()
        buckets = (lengths // 10).long()

        loss, parts = combined_ltr_loss(
            mu=mu,
            buckets=buckets,
            output_lengths=lengths,
            log_sigma=log_sigma,
            tie_strategy="breslow",
            position_weight="inv_bucket",
            sjf_pair_weight=0.6,
            nll_weight=0.3,
            risk_alpha=0.25,
            use_uncertainty_modulation=True,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parts["hts_pair"], 0.0)
        self.assertTrue(np.isfinite(parts["dist_nll"]))

    def test_objective_meta_features(self):
        df = pd.DataFrame({"prompt": ["Hello world", "Task:\nInput text"], "input_length": [2, 4]})
        meta = extract_prompt_meta_features(df)
        self.assertEqual(meta.shape, (2, 4))
        scaler = MetaFeatureScaler.fit(meta)
        self.assertTrue(np.all(np.isfinite(scaler.transform(meta))))


if __name__ == "__main__":
    unittest.main()

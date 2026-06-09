from typing import List
import random
import numpy as np
from src.feature_selectors.base import BaseSelector

class RandomSelector(BaseSelector):
    """基于随机采样的样本筛选器 (Baseline 策略)"""

    def __init__(self, n_samples: int = 128, seed: int = 42) -> None:
        super().__init__(n_samples=n_samples)
        self.seed = seed

    def select(self, features: np.ndarray) -> List[int]:
        """
        Args:
            features: 仅通过其 shape[0] 获取总样本数，不进行任何特征计算
        """
        total_samples = features.shape[0]

        if total_samples <= self.n_samples:
            raise RuntimeError(f"[Error] 候选样本总数 ({total_samples}) <= 目标采样数 ({self.n_samples})")

        rng = random.Random(self.seed)
        selected_indices = rng.sample(range(total_samples), self.n_samples)

        return sorted(selected_indices)

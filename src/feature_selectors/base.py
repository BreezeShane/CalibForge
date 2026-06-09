from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BaseSelector(ABC):
    """特征采样选择器基类"""

    def __init__(self, n_samples: int) -> None:
        self.n_samples = n_samples

    @abstractmethod
    def select(self, features: np.ndarray) -> List[int]:
        """统一接口：输入全局特征矩阵，输出精选后的绝对索引列表"""

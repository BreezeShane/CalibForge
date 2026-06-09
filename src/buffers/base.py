import torch
import numpy as np
from typing import List, Any
from abc import ABC, abstractmethod

class BaseBuffer(ABC):
    """模态特定的样本与特征缓存容器，负责将 batch 展平为单样本三元组"""

    @abstractmethod
    def add(self, batch: Any, features: torch.Tensor) -> None:
        """接收一个 batch 及其对应的特征张量 [B, D]，内部展平存储每个样本"""

    @abstractmethod
    def get_features(self) -> np.ndarray:
        """返回全局特征矩阵，形状 [Total_Samples, D]"""

    @abstractmethod
    def get_samples(self, indices: List[int]) -> List[Any]:
        """根据全局索引列表返回对应的原始样本（单模态数据）"""

    @abstractmethod
    def __len__(self) -> int:
        """当前已缓存的样本总数"""

    @abstractmethod
    def clear(self) -> None:
        """清理机制"""

from abc import ABC, abstractmethod
from typing import Any
import torch

from src.utils.types import Modality

class BaseEmbedder(ABC):
    """特征嵌入器抽象基类 (Abstract Base Class for Embedders)

    所有对接进入 CalibrationDatasetBuilder 的特征提取模型（无论是开源生态还是本地路径加载）
    都必须实现该接口。这确保了 selectors 模块在跑聚类或筛选时，能够以完全一致的方式获取特征向量。
    """

    def __init__(
            self,
            model_path_or_name: str,
            modality: Modality,
            device: str,
            **kwargs: Any
        ) -> None:
        """初始化特征提取模型"""
        self._modality = modality

        self.model = self._load_model(model_path_or_name, **kwargs)
        self.model.to(device)
        self.model.eval()

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def device(self) -> torch.device:
        """动态获取模型当前所在的真实设备"""
        return next(self.model.parameters()).device

    @abstractmethod
    def _load_model(self, model_path_or_name: str, **kwargs: Any) -> Any:
        """模型加载逻辑，由`BaseEmbedder.__init__`方法调用"""

    @abstractmethod
    def embed(self, batch: Any) -> torch.Tensor:
        """核心统一接口：输入一个 batch 的张量数据，返回对应的特征张量。

        注意：本模块不负责数据预处理（如 Tokenize 或 Image Resize/Normalize）。
        传入的数据必须是已转换完毕的 Tensor。

        Args:
            batch:
                - 对于视觉模型：预处理后的图像张量，形状如 [B, C, H, W]
                - 对于文本模型：包含 token 信息的字典，如 {"input_ids": tensor, "attention_mask": tensor}

        Returns:
            torch.Tensor: 二维特征矩阵，形状为 [B, Feature_Dim]
        """

    def __call__(self, batch: Any) -> torch.Tensor:
        """使 Embedder 实例像标准 PyTorch Module 一样可直接调用"""
        return self.embed(batch)

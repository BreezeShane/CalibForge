import torch
import numpy as np
from pathlib import Path
from typing import List, Any, Tuple

from src.buffers.base import BaseBuffer


class TextBuffer(BaseBuffer):
    """文本模态缓存：拆解 token 字典 batch 为单个 token 字典"""

    def __init__(self) -> None:
        self.samples: List[dict] = []
        self.features_list: List[torch.Tensor] = []

    def add(self, batch: dict, features: torch.Tensor) -> None:
        # batch 是 tokenizer 的返回，例如 {"input_ids": [B, L], "attention_mask": [B, L]}
        # 确定 batch size（假设所有 value 第一维相同）
        batch_size = features.shape[0]
        assert batch_size > 0, "空 batch 不应被添加"

        for k, v in batch.items():
            assert isinstance(v, torch.Tensor) and v.shape[0] == batch_size, \
                f"batch 中 key '{k}' 的维度与特征 batch_size 不匹配"

        for i in range(batch_size):
            sample = {k: v[i] for k, v in batch.items()}
            self.samples.append(sample)
            self.features_list.append(features[i])

    def get_features(self) -> np.ndarray:
        return torch.stack(self.features_list, dim=0).numpy()

    def get_samples(self, indices: List[int]) -> List[dict]:
        return [self.samples[i] for i in indices]

    def __len__(self) -> int:
        return len(self.samples)


class LazyTextBuffer(BaseBuffer):
    """大规模文本缓存：仅存特征与 (文件路径, 字节偏移, 长度)，按需恢复原始文本块"""

    def __init__(self) -> None:
        self.refs: List[Tuple[Path, int, int]] = []
        self.features_list: List[torch.Tensor] = []

    def add(self, batch: Any, features: torch.Tensor,
            refs: List[Tuple[Path, int, int]]) -> None:
        assert len(refs) == features.shape[0]
        for i in range(features.shape[0]):
            self.features_list.append(features[i])
            self.refs.append(refs[i])

    def get_features(self) -> np.ndarray:
        return torch.stack(self.features_list, dim=0).numpy()

    def get_samples(self, indices: List[int]) -> List[Any]:
        samples = []
        for idx in indices:
            path, offset, length = self.refs[idx]
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    f.seek(offset)
                    chunk = f.read(length)
                samples.append(chunk)
            except Exception as e:
                raise RuntimeError(f"恢复文本失败: {path}, offset={offset}, 错误: {e}")
        return samples

    def __len__(self) -> int:
        return len(self.features_list)

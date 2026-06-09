from pathlib import Path
from typing import List, Any

import numpy as np
from PIL import Image
from bisect import bisect_right
import torch
import zarr
from zarr.storage import ZipStore

from src.buffers.base import BaseBuffer


# 暂时仅对小规模数据集保留
class VisionBuffer(BaseBuffer):
    """
    视觉模态缓存。

    策略：
    - 原始样本以批次为单位存储，避免 Python 对象碎片化
    - 特征立即转为 numpy, 避免 PyTorch 张量持续占用内存
    - get_features() 采用预分配写入，将峰值从 2 times 降至 1 time.
    - get_samples() 返回 clone, 确保 batch 存储可被 GC 回收
    """

    def __init__(self) -> None:
        self.batch_samples: List[torch.Tensor] = []   # List of [B_i, C, H, W]
        self.batch_features: List[np.ndarray] = []    # List of [B_i, D]
        self.total_samples: int = 0
        self.index_boundaries: List[int] = [0]

    def add(self, batch: torch.Tensor, features: torch.Tensor) -> None:
        assert batch.ndim == 4, f"视觉 batch 应为 4D 张量，实际得到维度 {batch.ndim}"
        assert features.ndim == 2 and features.shape[0] == batch.shape[0], \
            "特征维度与 batch 大小不匹配"

        # 处理 pin_memory 场景：pinned tensor .cpu() 不产生普通拷贝
        batch_cpu = batch.detach().cpu()
        if batch_cpu.is_pinned():
            batch_cpu = batch_cpu.clone()

        # contiguous() 保证非连续张量（transpose 等操作后）可以安全 .numpy()
        features_np = features.detach().cpu().contiguous().numpy().copy()

        self.batch_samples.append(batch_cpu)
        self.batch_features.append(features_np)

        self.total_samples += batch.shape[0]
        self.index_boundaries.append(self.total_samples)

    def get_features(self) -> np.ndarray:
        """
        预分配一次，逐批写入，峰值内存 = 1 time 特征总量 (concatenate 为 2 times)
        """
        if not self.batch_features:
            return np.array([])

        dim = self.batch_features[0].shape[1]
        dtype = self.batch_features[0].dtype
        result = np.empty((self.total_samples, dim), dtype=dtype)

        offset = 0
        for feat in self.batch_features:
            n = feat.shape[0]
            result[offset : offset + n] = feat
            offset += n

        return result

    def get_samples(self, indices: List[int]) -> List[torch.Tensor]:
        if not indices:
            return []

        selected: List[torch.Tensor] = []
        for idx in indices:
            if idx < 0 or idx >= self.total_samples:
                raise IndexError(
                    f"索引 {idx} 超出范围 [0, {self.total_samples - 1}]"
                )

            batch_idx = bisect_right(self.index_boundaries, idx) - 1
            local_idx = idx - self.index_boundaries[batch_idx]

            # clone() 让返回的张量独立存活，不持有整个 batch 的 storage
            selected.append(self.batch_samples[batch_idx][local_idx].clone())

        return selected

    def clear(self) -> None:
        """selection 完成后主动释放缓存，避免 CalibrationDataset 之外的内存占用"""
        self.batch_samples.clear()
        self.batch_features.clear()

    def __len__(self) -> int:
        return self.total_samples


class VisionDiskBuffer(BaseBuffer):
    _CACHE_PATH = Path(".cache.zip")
    def __init__(self) -> None:
        self._CACHE_PATH.unlink(missing_ok=True)
        self._zip_store = ZipStore(self._CACHE_PATH, mode="w")
        self._store = None # Lazy Load

        self.batch_features: List[np.ndarray] = []
        self.total_samples: int = 0

    def add(self, batch: torch.Tensor, features: torch.Tensor) -> None:
        batch_np = batch.detach().cpu().contiguous().numpy()

        if self._store is None:
            image_shape = batch_np.shape[1:] # 忽略 batch 维度 (B, C, H, W) -> (C, H, W)
            self._store = zarr.open(
                store=self._zip_store,
                shape=(0, *image_shape),
                chunks=(1, *image_shape),
                dtype=batch_np.dtype # 动态推断数据类型，比写死 float32 更鲁棒
            )

        self._store.append(batch_np, axis=0) # 写盘，RAM 立刻可回收
        self.batch_features.append(
            features.detach().cpu().contiguous().numpy().copy()
        )
        self.total_samples += batch.shape[0]

    def get_features(self) -> np.ndarray:
        if not self.batch_features:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(self.batch_features, axis=0)

    def get_samples(self, indices: List[int]) -> List[np.ndarray]:
        if self._store is None:
            return []
        return [self._store[i] for i in indices] # 按需读盘

    def __len__(self):
        return self.total_samples

    def clear(self):
        self._zip_store.close()
        self._CACHE_PATH.unlink(missing_ok=True)


# TODO: 应该添加新base class BaseLazyBuffer，同时也应该检查是否存在OOM问题
class LazyVisionBuffer(BaseBuffer):
    """大规模视觉缓存：仅存特征与文件路径，按需从磁盘恢复图像"""

    def __init__(self) -> None:
        self.paths: List[Path] = []
        self.features_list: List[torch.Tensor] = []

    def add(self, batch: Any, features: torch.Tensor, paths: List[Path]) -> None:
        assert len(paths) == features.shape[0]
        for i in range(features.shape[0]):
            self.features_list.append(features[i])
            self.paths.append(paths[i])

    def get_features(self) -> np.ndarray:
        return torch.stack(self.features_list, dim=0).numpy()

    def get_samples(self, indices: List[int]) -> List[Any]:
        samples = []
        for idx in indices:
            path = self.paths[idx]
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                # 注意：此处返回的是原始 RGB 图像，未经过 operators，
                # 若需要与训练时一致的预处理，需在外部重新应用算子链。
                # 推荐做法是校准数据集保存未处理的图像，下游使用时自行处理。
                samples.append(img)
            except Exception as e:
                raise RuntimeError(f"恢复图像失败: {path}, 错误: {e}")
        return samples

    def __len__(self) -> int:
        return len(self.features_list)

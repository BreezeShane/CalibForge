from typing import Any, Dict, List
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.embedders.base import BaseEmbedder
from src.feature_selectors.base import BaseSelector
from src.buffers.base import BaseBuffer


class CalibrationDataset:
    """校准数据集容器"""
    def __init__(self, samples: List[Any], features: np.ndarray, metadata: Dict[str, Any]):
        self.samples = samples
        self.features = features
        self.metadata = metadata


class CalibrationPipeline:
    """
    校准数据集生成管道。

    通过依赖注入将数据加载、特征提取、样本筛选、缓存管理完全解耦，
    管道本身不包含任何模态分支或防御性代码。
    """

    def __init__(
        self,
        dataloader: DataLoader,
        embedder: BaseEmbedder,
        selector: BaseSelector,
        buffer: BaseBuffer,
    ) -> None:
        self.dataloader = dataloader
        self.embedder = embedder
        self.selector = selector
        self.buffer = buffer

    def run(self) -> CalibrationDataset:
        try:
            for batch in tqdm(
                self.dataloader,
                desc="[Calibration] Extracting features",
                leave=True
            ):
                features = self.embedder(batch)          # [B, D]
                self.buffer.add(batch, features)

            print("[Calibration] Selecting best candidates...")
            all_features = self.buffer.get_features()    # [Total, D]
            selected_indices = self.selector.select(all_features)

            selected_samples = self.buffer.get_samples(selected_indices)
            selected_features = all_features[selected_indices]

            metadata = {
                "modality": self.embedder.modality.name,
                "num_selected": len(selected_indices),
                "total_candidates": len(self.buffer),
                "selector": type(self.selector).__name__,
            }

            print(f"[Calibration] Done! Selected {len(selected_indices)} samples.")

            return CalibrationDataset(
                samples=selected_samples,
                features=selected_features,
                metadata=metadata,
            )
        finally:
            self.buffer.clear()

from typing import List, Optional
from datasets import load_dataset
from torch.utils.data import IterableDataset, get_worker_info

from src.operators.base import BaseOperator
from src.utils.types import Modality


class HubIterableDataset(IterableDataset):
    """社区 Hub 统一多模态数据集"""

    def __init__(
        self,
        dataset_path: str,
        modality: Modality,
        operators: Optional[List[BaseOperator]] = None,
        split: str = "train",
        column: str = "text",
    ) -> None:
        super().__init__()
        self.dataset_path = dataset_path
        self.modality = modality
        self.operators = operators or []
        self.split = split
        self.column = column

    def __iter__(self):
        print(
            f"[HubDataset] 开始流式拉取数据集: {self.dataset_path} ({self.split}, 目标列: {self.column})"
        )

        raw_dataset = load_dataset(self.dataset_path, split=self.split, streaming=True)

        worker_info = get_worker_info()
        if worker_info is not None:
            raw_dataset = raw_dataset.shard(
                num_shards=worker_info.num_workers, index=worker_info.id
            )

        for row in raw_dataset:
            processed = row[self.column]

            for op in self.operators:
                processed = op(processed)

            is_batched_tensor = (
                hasattr(processed, "shape") and len(processed.shape) == 4
            )
            is_valid_list = isinstance(processed, list) and len(processed) > 0

            if is_batched_tensor or is_valid_list:
                for item in processed:
                    yield item
            else:
                yield processed

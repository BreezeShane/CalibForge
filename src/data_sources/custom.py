from pathlib import Path
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info
from typing import List, Optional, Any

from src.operators.base import BaseOperator
from src.utils.types import Modality


class LocalTextIterableDataset(IterableDataset):
    """本地文本校准数据集"""
    def __init__(
        self,
        folder_path: Any,
        modality: Modality,
        operators: Optional[List[BaseOperator]] = None,
        buffer_size: int = 1024 * 1024,  # 1MB 块
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.folder_path = Path(folder_path)
        self.modality = modality
        self.operators = operators or []
        self.buffer_size = buffer_size

        if not self.folder_path.exists():
            raise FileNotFoundError(f"本地数据目录不存在: {self.folder_path}")

        self.txt_files = sorted([
            p for p in self.folder_path.iterdir()
            if p.is_file() and p.suffix.lower() == '.txt'
        ])
        if not self.txt_files:
            raise FileNotFoundError(f"路径下未找到 .txt 文件: {self.folder_path}")

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            worker_files = self.txt_files
        else:
            worker_files = self.txt_files[worker_info.id::worker_info.num_workers]

        for file_path in worker_files:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    while True:
                        text_chunk = f.read(self.buffer_size)
                        if not text_chunk:
                            break

                        processed = text_chunk
                        for op in self.operators:
                            processed = op(processed)

                        if isinstance(processed, list) and len(processed) > 0:
                            for item in processed:
                                yield item
                        else:
                            yield processed
            except IOError as e:
                print(f"[Warning] 跳过损坏的本地文本文件: {file_path}. 错误: {e}")


class LocalVisionIterableDataset(IterableDataset):
    """本地视觉校准数据集"""
    def __init__(
        self,
        folder_path: Any,
        modality: Modality,
        operators: Optional[List[BaseOperator]] = None,
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.folder_path = Path(folder_path)
        self.modality = modality
        self.operators = operators or []

        if not self.folder_path.exists():
            raise FileNotFoundError(f"本地图像目录不存在: {self.folder_path}")

        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.img_files = sorted([
            p for p in self.folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in valid_exts
        ])

        if not self.img_files:
            raise FileNotFoundError(f"路径下未找到支持的图像文件: {self.folder_path}")

    # TODO: 其他IterableDataset也需要加__len__方法
    def __len__(self) -> int:
        """返回数据集的总样本数"""
        return len(self.img_files)

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            worker_files = self.img_files
        else:
            worker_files = self.img_files[worker_info.id::worker_info.num_workers]

        for file_path in worker_files:
            try:
                with Image.open(file_path) as img:
                    img = img.convert("RGB")

                processed = img
                for op in self.operators:
                    processed = op(processed)

                is_batched_tensor = hasattr(processed, "shape") and len(processed.shape) == 4
                is_valid_list = isinstance(processed, list) and len(processed) > 0

                if is_batched_tensor:
                    for i in range(processed.shape[0]):
                        yield processed[i]
                elif is_valid_list:
                    for item in processed:
                        yield item
                else:
                    yield processed

            except Exception as e:
                print(f"[Warning] 跳过损坏的图像文件: {file_path}. 错误: {e}")

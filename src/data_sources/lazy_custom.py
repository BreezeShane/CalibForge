from pathlib import Path
from typing import List, Optional, Any
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from src.operators.base import BaseOperator
from src.utils.types import Modality


class LazyLocalTextIterableDataset(IterableDataset):
    """
    带定位信息的本地文本数据集，每个样本 yield 为 (processed_chunk, file_path, offset, length)
    """

    def __init__(
        self,
        folder_path: str,
        modality: Modality,
        operators: Optional[List[BaseOperator]] = None,
        buffer_size: int = 1024 * 1024, # 1MB
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.folder_path = Path(folder_path)
        self.modality = modality
        self.operators = operators or []
        self.buffer_size = buffer_size

        if not self.folder_path.exists():
            raise FileNotFoundError(f"本地数据目录不存在: {folder_path}")

        self.txt_files = sorted(
            [f for f in self.folder_path.iterdir() if f.suffix == '.txt']
        )
        if not self.txt_files:
            raise FileNotFoundError(f"路径下未找到 .txt 文件: {folder_path}")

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
                        offset = f.tell()
                        text_chunk = f.read(self.buffer_size)
                        if not text_chunk:
                            break
                        length = len(text_chunk.encode('utf-8'))  # 实际字节数，用于后续 seek

                        processed = text_chunk
                        for op in self.operators:
                            processed = op(processed)

                        if isinstance(processed, list) and len(processed) > 0:
                            for item in processed:
                                yield (item, file_path, offset, length)
                        else:
                            yield (processed, file_path, offset, length)
            except IOError as e:
                print(f"[Warning] 跳过损坏的本地文本文件: {file_path}. 错误: {e}")


class LazyLocalVisionIterableDataset(IterableDataset):
    """
    带定位信息的本地图像数据集，每个样本 yield 为 (processed_image, file_path)
    """

    def __init__(
        self,
        folder_path: str,
        modality: Modality,
        operators: Optional[List[BaseOperator]] = None,
        **kwargs: Any
    ) -> None:
        super().__init__()
        self.folder_path = Path(folder_path)
        self.modality = modality
        self.operators = operators or []

        if not self.folder_path.exists():
            raise FileNotFoundError(f"本地图像目录不存在: {folder_path}")

        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.img_files = sorted(
            [f for f in self.folder_path.iterdir() if f.suffix.lower() in valid_exts]
        )
        if not self.img_files:
            raise FileNotFoundError(f"路径下未找到支持的图像文件: {folder_path}")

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
                        yield (processed[i], file_path)
                elif is_valid_list:
                    for item in processed:
                        yield (item, file_path)
                else:
                    yield (processed, file_path)

            except Exception as e:
                print(f"[Warning] 跳过损坏的图像文件: {file_path}. 错误: {e}")

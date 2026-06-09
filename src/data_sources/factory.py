from typing import Callable, List, Optional, Tuple, Any
from torch.utils.data import DataLoader, IterableDataset

from src.utils.types import Modality
from src.operators.base import BaseOperator

from src.data_sources.hub import HubIterableDataset
from src.data_sources.custom import LocalTextIterableDataset, LocalVisionIterableDataset
from src.data_sources.lazy_custom import LazyLocalTextIterableDataset, LazyLocalVisionIterableDataset

from src.buffers.base import BaseBuffer
from src.buffers.vision_buffer import VisionDiskBuffer, LazyVisionBuffer
from src.buffers.text_buffer import TextBuffer, LazyTextBuffer


class DatasetFactory:
    """
    自动化量化校准数据集路由工厂，返回 DataLoader 与模态特定 Buffer 的装配体。

    支持通过注册表动态扩展数据集和 Buffer 类型。
    针对视觉模态提供默认 collate 函数（普通模式用 torch.stack，lazy 模式委托给 Buffer）。
    文本模态必须显式传入 collate_fn（通常来自 tokenizer）。
    """

    # 键: (Modality, lazy: bool)
    _DATASET_REGISTRY = {
        (Modality.TEXT, False): LocalTextIterableDataset,
        (Modality.VISION, False): LocalVisionIterableDataset,
        (Modality.TEXT, True): LazyLocalTextIterableDataset,
        (Modality.VISION, True): LazyLocalVisionIterableDataset,
    }
    _BUFFER_REGISTRY = {
        (Modality.TEXT, False): TextBuffer, # TODO: 需要修改成Disk缓存策略
        (Modality.VISION, False): VisionDiskBuffer,
        (Modality.TEXT, True): LazyTextBuffer,
        (Modality.VISION, True): LazyVisionBuffer,
    } # TODO: 考虑合并Lazy和非Lazy的模式

    @staticmethod
    def from_hub(
        data_path: str,
        modality: Modality,
        operators: List[BaseOperator],
        column: str,
        batch_size: int,
        collate_fn: Optional[callable] = None,
        **loader_kwargs: Any
    ) -> Tuple[DataLoader, BaseBuffer]:
        """
        从生态社区 Hub 流式加载数据集，装配为 DataLoader + Buffer。
        当前不支持 lazy 模式，始终使用 normal 缓冲。
        """
        if modality == Modality.TEXT and collate_fn is None:
            raise ValueError(
                "文本模态必须显式提供 collate_fn（通常为 tokenizer 的 collator）"
            )
        dataset = HubIterableDataset(
            dataset_path=data_path,
            modality=modality,
            operators=operators,
            column=column
        )
        return DatasetFactory._assemble(
            dataset=dataset,
            modality=modality,
            batch_size=batch_size,
            collate_fn=collate_fn,
            lazy=False,
            **loader_kwargs
        )

    @staticmethod
    def from_local(
        folder_path: str,
        modality: Modality,
        operators: List[BaseOperator],
        batch_size: int,
        collate_fn: Optional[Callable] = None,
        lazy: bool = False,
        dataset_kwargs: Optional[dict] = None,
        **loader_kwargs: Any
    ) -> Tuple[DataLoader, BaseBuffer]:
        """
        从本地文件系统加载特定模态的流式数据集，装配为 DataLoader + Buffer。

        Args:
            folder_path: 数据集文件夹路径。
            modality: 数据模态（TEXT / VISION）。
            operators: 预处理算子序列。
            batch_size: DataLoader 批次大小。
            collate_fn: 自定义 batch 合并函数（文本模态必须提供）。
            lazy: 若为 True，则使用 Lazy 模式（仅存特征和文件定位，按需恢复原始样本）。
            dataset_kwargs: 传递给 Dataset 构造函数的额外参数（如 max_length）。
            **loader_kwargs: 传递给 DataLoader 的其他参数（如 num_workers, pin_memory 等）。
        """
        if modality == Modality.TEXT and collate_fn is None:
            raise ValueError(
                "文本模态必须显式提供 collate_fn（通常为 tokenizer 的 collator），"
                "否则无法正确堆叠 token 序列。"
            )

        key = (modality, lazy)
        dataset_cls = DatasetFactory._DATASET_REGISTRY.get(key)
        if dataset_cls is None:
            supported = ", ".join(
                f"{m.name}(lazy={lz})"
                for (m, lz) in DatasetFactory._DATASET_REGISTRY
            )
            raise ValueError(
                f"未找到本地数据集类：模态={modality.name}, lazy={lazy}。当前支持: {supported}"
            )

        ds_kwargs = dataset_kwargs.copy() if dataset_kwargs else {}
        ds_kwargs.update({
            "folder_path": folder_path,
            "operators": operators,
            "modality": modality,
        })
        dataset = dataset_cls(**ds_kwargs)

        return DatasetFactory._assemble(
            dataset=dataset,
            modality=modality,
            batch_size=batch_size,
            collate_fn=collate_fn,
            lazy=lazy,
            **loader_kwargs
        )

    @staticmethod
    def _assemble(
        dataset: IterableDataset,
        modality: Modality,
        batch_size: int,
        collate_fn: Optional[callable] = None,
        lazy: bool = False,
        **loader_kwargs: Any
    ) -> Tuple[DataLoader, BaseBuffer]:
        if collate_fn is None:
            collate_fn = DatasetFactory._get_collate_fn(modality, lazy)

        buffer_cls = DatasetFactory._BUFFER_REGISTRY.get((modality, lazy))
        if buffer_cls is None:
            supported = ", ".join(
                f"{m.name}(lazy={lz})"
                for (m, lz) in DatasetFactory._BUFFER_REGISTRY
            )
            raise ValueError(
                f"未找到 Buffer 类：模态={modality.name}, lazy={lazy}。当前支持: {supported}"
            )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            **loader_kwargs
        )
        buffer = buffer_cls()
        return dataloader, buffer

    @staticmethod
    def _get_collate_fn(modality: Modality, lazy: bool) -> Callable:
        """
        返回适用于给定模态和模式的默认 collate 函数。
        视觉 lazy 模式由 Buffer 类提供 collate 实现（避免工厂假设内部结构）。
        普通视觉模式使用 torch.stack。
        文本模态不会进入此分支（已在上层强制传入）。
        """
        if modality == Modality.VISION:
            if lazy:
                # 委托给 LazyVisionBuffer 的静态 collate 方法
                # 如果 Buffer 类没有实现，则回退到简单的 (tensor, path) 分离
                buffer_cls = DatasetFactory._BUFFER_REGISTRY.get((Modality.VISION, True))
                if buffer_cls and hasattr(buffer_cls, "collate_fn"):
                    return buffer_cls.collate_fn
                # 默认实现
                import torch
                def _fallback_lazy_vision_collate(batch):
                    images = [item[0] for item in batch]
                    paths = [item[1] for item in batch]
                    return torch.stack(images), paths
                return _fallback_lazy_vision_collate
            import torch
            return torch.stack

        # 此分支理论上不会到达，因为文本模态已强制要求传入 collate_fn
        raise RuntimeError(
            f"未预期的模态 {modality} 进入默认 collate 分支，"
            "文本模态请显式提供 collate_fn。"
        )
import torch
from torch import nn
import importlib.util
from typing import Optional, Dict, Any
from pathlib import Path

from src.embedders.base import BaseEmbedder
from src.utils.types import Modality

class TorchScriptEmbedder(BaseEmbedder):
    """专门用于加载 TorchScript 静态图模型的 Embedder"""

    def __init__(self, model_path: str, modality: Modality, device: str = "cpu") -> None:
        super().__init__(
            model_path,
            modality,
            device
        )

    def _load_model(self, model_path: str, **kwargs) -> torch.jit.ScriptModule:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"静态图模型文件不存在: {path}")
        try:
            return torch.jit.load(path, map_location="cpu")
        except Exception as e:
            raise RuntimeError(f"加载 TorchScript 静态图失败: {path}") from e

    def embed(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(batch)

class DynamicSourceEmbedder(BaseEmbedder):
    """通过 importlib 动态加载 Python 源码和独立权重构建的 Embedder"""

    def __init__(
        self,
        model_path: str,
        modality: Modality,
        entrypoint: str,
        device: str = "cpu",
        weights_path: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None
    ) -> None:
        super().__init__(
            model_path,
            modality,
            device,
            entrypoint=entrypoint,
            weights_path=weights_path,
            model_kwargs=model_kwargs or {}
        )

    def _load_model(
        self,
        source_path: str,
        entrypoint: str,
        weights_path: Optional[str],
        model_kwargs: Dict[str, Any]
    ) -> nn.Module:
        src_path = Path(source_path)
        if not src_path.exists():
            raise FileNotFoundError(f"源码文件不存在: {src_path}")

        try:
            module_name, class_name = entrypoint.split(":")
        except ValueError as exc:
            raise ValueError(f"entrypoint 格式错误，应为 'module:ClassName', 实际为: '{entrypoint}'") from exc

        spec = importlib.util.spec_from_file_location(module_name, str(src_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"无法从 {src_path} 创建模块规范")

        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        if not hasattr(mod, class_name):
            raise AttributeError(f"模块 {module_name} 中找不到类 {class_name}")

        model_cls = getattr(mod, class_name)
        model = model_cls(**model_kwargs)

        if weights_path:
            w_path = Path(weights_path)
            if not w_path.exists():
                raise FileNotFoundError(f"权重文件不存在: {w_path}")
            model.load_state_dict(
                torch.load(
                    w_path,
                    map_location="cpu",
                    weights_only=True
            ))

        return model

    def embed(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(batch)

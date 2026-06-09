from pathlib import Path
from typing import Any, List
import numpy as np
import torch

def _tensors_to_numpy(samples: List[torch.Tensor]) -> np.ndarray:
    """
    将 List[Tensor] 逐张写入预分配数组，避免 torch.stack 的 2× 峰值内存。

    torch.stack 在合并前需同时持有原列表与新分配的连续张量，内存峰值 = 2×；
    此函数预分配目标数组后原地写入，峰值始终 = 结果数组本身（1×）。
    .contiguous() 保证 transpose/permute 等操作后的非连续张量可安全调用 .numpy()。
    """
    first = samples[0].detach().cpu()
    arr = np.empty((len(samples), *first.shape), dtype=np.float32)
    for i, t in enumerate(samples):
        arr[i] = t.detach().cpu().contiguous().numpy()
    return arr


class BaseSerializer:
    """序列化器基类，定义数据契约与通用行为"""

    def save(self, dataset: Any, path: Path) -> Path:
        """子类必须实现此方法以执行具体的落盘逻辑，返回实际写入路径"""
        raise NotImplementedError

    def write_sidecar_metadata(self, dataset: Any, path: Path) -> None:
        """统一的侧车元数据写入逻辑"""
        meta_path = path.with_suffix(".meta.txt")

        with open(meta_path, "w", encoding="utf-8") as f:
            # 写入基础元数据
            for k, v in dataset.metadata.items():
                f.write(f"{k}: {v}\n")

            # 内部消化 Lazy 模式的判断逻辑
            # 如果是文本路径引用，剥离出来写入 meta 文件
            if dataset.samples and isinstance(dataset.samples[0], str):
                f.write("\n[Lazy Selected Samples Indices / Texts]\n")
                for idx, path_or_str in enumerate(dataset.samples):
                    f.write(f"{idx}: {path_or_str}\n")


class SafetensorsSerializer(BaseSerializer):
    """Safetensors 专用序列化器"""

    def save(self, dataset: Any, path: Path) -> Path:
        try:
            from safetensors.torch import save_file
        except ImportError as e:
            raise ImportError("需安装 safetensors: pip install safetensors") from e

        # 默认必然保存特征
        features_tensor = torch.from_numpy(dataset.features)
        tensor_dict = {"calib_features": features_tensor}

        # 内部嗅探：如果不是 Lazy 模式（即包含物理 Tensor），则一并打包
        is_lazy_string = dataset.samples and isinstance(dataset.samples[0], str)
        if not is_lazy_string:
            if isinstance(dataset.samples, list) and isinstance(dataset.samples[0], torch.Tensor):
                # 预分配 numpy → from_numpy 零拷贝复用内存，避免 torch.stack 的 2× 峰值
                arr = _tensors_to_numpy(dataset.samples)
                tensor_dict["calib_samples"] = torch.from_numpy(arr)
            elif isinstance(dataset.samples, torch.Tensor):
                tensor_dict["calib_samples"] = dataset.samples

        save_file(tensor_dict, path)
        self.write_sidecar_metadata(dataset, path)
        return path


class TorchSerializer(BaseSerializer):
    """PyTorch (.pt/.pth) 专用序列化器"""

    def save(self, dataset: Any, path: Path) -> Path:
        save_payload = {"features": dataset.features}
        is_lazy_string = dataset.samples and isinstance(dataset.samples[0], str)

        if is_lazy_string:
            save_payload["samples_path_or_text"] = dataset.samples
        else:
            if isinstance(dataset.samples, list) and isinstance(dataset.samples[0], torch.Tensor):
                # 预分配 numpy → from_numpy 零拷贝复用内存，避免 torch.stack 的 2× 峰值
                arr = _tensors_to_numpy(dataset.samples)
                save_payload["samples"] = torch.from_numpy(arr)
            else:
                save_payload["samples"] = dataset.samples

        torch.save(save_payload, path)
        self.write_sidecar_metadata(dataset, path)
        return path


class NpzSerializer(BaseSerializer):
    """
    NumPy 专用序列化器，输出 .npz 格式。

    原 NpySerializer 使用 np.save(path, dict) 依赖 pickle 序列化整个字典，
    加载时必须 allow_pickle=True，格式不透明且存在安全风险。
    改用 np.savez：每个数组作为独立的 npy 条目打包进 zip，无需 pickle，
    加载方式: data = np.load(path); data['features'], data['samples']。
    """

    def save(self, dataset: Any, path: Path) -> Path:
        # np.savez 对非 .npz 后缀会强制追加，提前对齐避免 .npy.npz 双后缀
        actual_path = path.with_suffix(".npz")

        save_kwargs: dict = {"features": dataset.features}
        is_lazy_string = dataset.samples and isinstance(dataset.samples[0], str)

        if not is_lazy_string:
            if isinstance(dataset.samples, list) and isinstance(dataset.samples[0], torch.Tensor):
                save_kwargs["samples"] = _tensors_to_numpy(dataset.samples)
            else:
                save_kwargs["samples"] = np.asarray(dataset.samples)
        # Lazy 字符串路径不写入 npz 主体，由 sidecar metadata 承接

        np.savez(actual_path, **save_kwargs)
        self.write_sidecar_metadata(dataset, actual_path)
        return actual_path


class CalibrationDatasetIO:
    """门面类 (Facade)：根据后缀自动路由，彻底剥离业务逻辑"""

    # 策略注册表
    # npy 路由至 NpzSerializer：实际写出 .npz，避免 np.save+pickle 的格式问题
    _serializers = {
        "safetensors": SafetensorsSerializer(),
        "st": SafetensorsSerializer(),
        "pt": TorchSerializer(),
        "pth": TorchSerializer(),
        "npz": NpzSerializer(),
    }

    @classmethod
    def save(cls, dataset: Any, save_path: str, output_format: str = "auto") -> None:
        path = Path(save_path)
        if path.parent:
            path.parent.mkdir(parents=True, exist_ok=True)

        fmt = output_format.lower().strip()
        if fmt == "auto":
            ext = path.suffix
            if not ext:
                raise ValueError(f"无法从路径 '{save_path}' 中推断格式，请显式指定 --output_format。")
            fmt = ext.lstrip('.').lower()

        serializer = cls._serializers.get(fmt)
        if not serializer:
            valid_fmts = list(cls._serializers.keys())
            raise ValueError(f"不支持的保存格式: '{fmt}'。支持的格式: {valid_fmts}")

        # 调用具体的策略执行保存，以实际写入路径（可能含后缀对齐）为准打印
        actual_path = serializer.save(dataset, path)
        print(f"[Success] 校准数据集已成功导出至: {actual_path} (格式: {actual_path.suffix.lstrip('.')})")
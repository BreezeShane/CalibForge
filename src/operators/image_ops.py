import torch
from typing import Tuple, Any, Callable

from src.operators.base import BaseOperator


class DynamicImagePreprocessOp(BaseOperator):
    """动态视觉预处理算子 (Adapter for Vision Transforms)

    作为一个极简的 Wrapper，将来自 timm 或 torchvision 的标准图像预处理流
    （如 Resize, CenterCrop, Normalize, ToTensor）。
    """

    def __init__(self, transform: Callable) -> None:
        """
        Args:
            transform: 由底层的具体视觉模型（如 timm）动态解析并生成的 transform 管道
        """
        self.transform = transform

    def __call__(self, sample: Any) -> Any:
        """
        执行张量变换。
        支持智能解包：如果数据集吐出的是纯 Image，直接变换；
        如果吐出的是 (Image, Label) 或多模态 Tuple，只对索引 0 的图像做变换。
        """
        # 兼容处理：如果上游 Dataset 返回的是带有 Label 的元组 (image, label)
        if isinstance(sample, (tuple, list)):
            if len(sample) == 0:
                return sample

            img = sample[0]
            # 执行核心变换 (PIL / Numpy -> Tensor)
            img_tensor = self.transform(img)

            # 将变换后的张量与其余元素（如 label）重新打包返回
            return (img_tensor, *sample[1:])

        # 纯净模式：如果输入仅仅是一张图
        return self.transform(sample)


class ImagePatchExtractOp(BaseOperator):
    """图像切片算子 (High-performance Image Patch Extractor)
    使用零拷贝的 unfold 视图机制，将大尺寸张量切割为固定大小的 Patch。
    """

    def __init__(
        self,
        patch_size: Tuple[int, int] = (224, 224),
        stride: Tuple[int, int] = (224, 224)
    ) -> None:
        self.patch_size = patch_size
        self.stride = stride

    def __call__(self, sample: Any) -> Any:
        is_tuple = isinstance(sample, (tuple, list))
        raw_image = sample[0] if is_tuple else sample

        if not isinstance(raw_image, torch.Tensor):
            raise TypeError(f"PatchExtractOp 期望处理 Tensor，却收到了 {type(raw_image)}")

        # 2. 维度对齐 [B, C, H, W]
        img = raw_image.unsqueeze(0) if raw_image.ndim == 3 else raw_image
        c = img.shape[1]
        ph, pw = self.patch_size
        sh, sw = self.stride

        # 3. 核心切片：连续的 unfold (零拷贝提取窗口)
        # 此时形状: [B, C, num_H, num_W, ph, pw]
        patches = img.unfold(2, ph, sh).unfold(3, pw, sw)

        # 将 Batch 与 空间数量(num_H, num_W) 集中在头部 -> [B, num_H, num_W, C, ph, pw]
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()

        # 安全展平为: [Total_Patches, C, ph, pw]
        final_patches = patches.view(-1, c, ph, pw)

        if is_tuple:
            # 注意：一张图裂变成了多张图，原有的单维度 label 在这里其实会失效（Shape Mismatch）。
            # 如果你在 Pipeline 中做无监督聚类/量化，建议算子链剥离 label 仅保留特征。
            return (final_patches, *sample[1:])

        return final_patches


#!/usr/bin/env python3
"""
CalibrationDatasetBuilder 主入口脚本

融合优化版：
    1. 了解 PTQ 量化工程痛点，同时保存或推导物理样本（Samples）与选择特征（Features）。
    2. 修正初始化拓扑顺序：优先构建 Embedder 获取底层模型元配置，再精确组装 Preprocess Operators。
    3. 规范化 CLI 解析，解耦 argparse 逻辑至独立函数。
"""

import argparse
import warnings

import torch
from transformers import AutoTokenizer, DataCollatorWithPadding

from src.data_sources.factory import DatasetFactory
from src.embedders.hub import VisionEmbedder, TextEmbedder
from src.operators.text_ops import TokenizeOp, TokenWindowExtractOp
from src.operators.image_ops import DynamicImagePreprocessOp, ImagePatchExtractOp
from src.feature_selectors.random import RandomSelector
from src.feature_selectors.clustering import ClusteringSelector
from src.pipelines.pipeline import CalibrationPipeline
from src.utils.io import CalibrationDatasetIO
from src.utils.types import Modality


def parse_args():
    """集中管理所有命令行参数解析逻辑"""
    parser = argparse.ArgumentParser(
        description="量化校准数据集构建流水线 (Calibration Dataset Builder CLI)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 核心通用参数
    parser.add_argument("--modality", required=True, choices=["text", "vision"], help="数据模态")
    parser.add_argument("--data-source", required=True, choices=["local", "hub"], help="数据源类型")
    parser.add_argument("--data-path", required=True, help="本地文件夹路径 或 HuggingFace Hub 数据集名称")
    parser.add_argument("--embedder-model", required=True, help="特征提取后端模型名称 (如 resnet18 或 bert-base-uncased)")
    parser.add_argument("--output", required=True, help="校准集输出文件路径 (如 ./output/calib.pt)")
    parser.add_argument("--output-format", default="auto", choices=["auto", "npy", "pt", "safetensors"],
                        help="导出格式 (auto 将根据后缀名自动推断)")

    # 管道控制参数
    parser.add_argument("--n-samples", type=int, default=128, help="最终筛选的校准样本总数")
    parser.add_argument("--batch-size", type=int, default=16, help="DataLoader 批次大小")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 线程并发数")
    parser.add_argument("--lazy", action="store_true", help="启用 Lazy 模式 (仅索引文件引用，不常驻内存)")
    parser.add_argument("--selector", default="random", choices=["random", "clustering"], help="样本筛选策略")

    # 文本模态特有参数
    parser.add_argument("--column", default="text", help="Hub 数据集中的目标文本列名")
    parser.add_argument("--chunk-size", type=int, default=512, help="文本滑动窗口分块大小 (Tokens)")
    parser.add_argument("--chunk-overlap", type=int, default=64, help="文本分块重叠 Token 数")

    # 视觉模态特有参数
    parser.add_argument("--patch-size", type=str, default=None, help="图像切片尺寸，格式如 '224,224'")

    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modality = Modality.VISION if args.modality == "vision" else Modality.TEXT

    print(f"[Main] 初始化流水线 | 模态: {args.modality} | 设备: {device}")

    # ==========================================
    # 步骤 1: 初始化 Embedder (获取底层骨干网元信息)
    # ==========================================
    tokenizer = None
    timm_transform = None

    if modality == Modality.TEXT: # TODO: 补充 Local Model 的逻辑
        print(f"[Main] 加载文本特征提取后端及 Tokenizer: {args.embedder_model}")
        embedder = TextEmbedder(model_name=args.embedder_model, device=device)
        tokenizer = AutoTokenizer.from_pretrained(args.embedder_model)
    else:
        print(f"[Main] 加载视觉特征提取后端: {args.embedder_model}")
        embedder = VisionEmbedder(model_name=args.embedder_model, device=device)
        import timm.data
        timm_transform = timm.data.create_transform(
            **timm.data.resolve_data_config(embedder.model.default_cfg)
        )

    # ==========================================
    # 步骤 2: 基于模型元信息装配算子链 (Operators) 与批构造器 (Collate Fn)
    # ==========================================
    operators = []
    collate_fn = None

    if modality == Modality.TEXT:
        operators.append(TokenizeOp(tokenizer))
        if args.chunk_size:
            operators.append(TokenWindowExtractOp(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap))
        collate_fn = DataCollatorWithPadding(tokenizer=tokenizer)
    else:
        operators.append(DynamicImagePreprocessOp(transform=timm_transform))
        if args.patch_size:
            try:
                h, w = map(int, args.patch_size.split(','))
                operators.append(ImagePatchExtractOp(patch_size=(h, w), stride=(h, w)))
            except ValueError:
                raise ValueError("--patch_size 格式必须为 'height,width'，例如 '224,224'")

    # ==========================================
    # 步骤 3: 通过工厂解耦装配 DataLoader 与 Buffer
    # ==========================================
    print(f"[Main] 装配数据流源. 来源: {args.data_source.upper()} (Lazy={args.lazy})")
    if args.data_source == "local":
        dataloader, buffer = DatasetFactory.from_local(
            folder_path=args.data_path,
            modality=modality,
            operators=operators,
            batch_size=args.batch_size,
            collate_fn=collate_fn,
            lazy=args.lazy,
            num_workers=args.num_workers,
        )
    else:
        if modality == Modality.VISION:
            raise NotImplementedError("Hub 视觉数据源暂未完全就绪，请优先采用本地 local 模式。")
        dataloader, buffer = DatasetFactory.from_hub(
            data_path=args.data_path,
            modality=modality,
            operators=operators,
            column=args.column,
            batch_size=args.batch_size,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
        )

    # ==========================================
    # 步骤 4: 构建 Selector 策略
    # ==========================================
    if args.selector == "random":
        selector = RandomSelector(n_samples=args.n_samples, seed=42)
    elif args.selector == "clustering":
        selector = ClusteringSelector(n_samples=args.n_samples, random_seed=42)
    else:
        raise ValueError(f"暂未支持 {args.selector} 筛选策略")

    # ==========================================
    # 步骤 5: 执行流水线
    # ==========================================
    pipeline = CalibrationPipeline(
        dataloader=dataloader,
        embedder=embedder,
        selector=selector,
        buffer=buffer,
    )
    print("[Main] 流水线装配完毕，开始前向特征提取与样本筛选...")
    calib_dataset = pipeline.run()

    # ==========================================
    # 步骤 6: 打包 PTQ 导出产物 (Samples + Features)
    # ==========================================
    print(f"[Main] 筛选收敛。选中样本数: {len(calib_dataset.samples)}，交由底座执行序列化...")

    CalibrationDatasetIO.save(
        dataset=calib_dataset,
        save_path=args.output,
        output_format=args.output_format,
    )

if __name__ == "__main__":
    # 专门屏蔽 zipfile 模块针对重复文件名的警告
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="zipfile",
        message="Duplicate name.*"
    )
    main()

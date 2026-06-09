import random
from os import makedirs
from pathlib import Path
import numpy as np
from PIL import Image

def generate_vision_fixtures(output_dir: Path, num_samples: int = 5, size: tuple = (224, 224)):
    """生成极小体积的纯色视觉测试假图片"""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Vision] 正在生成 {num_samples} 张假图片至 {output_dir} ...")

    for i in range(num_samples):
        color = [random.randint(0, 255) for _ in range(3)]
        solid_array = np.full((size[0], size[1], 3), color, dtype=np.uint8)

        img = Image.fromarray(solid_array)
        file_path = output_dir / f"dummy_image_{i:03d}.jpg"
        img.save(file_path, format="JPEG", quality=70)

    print(f"[Vision] 图片生成完毕！(尺寸: {size})")

def generate_text_fixtures(output_dir: Path, num_samples: int = 5):
    """生成用于文本管道测试的假语料文件"""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Text] 正在生成 {num_samples} 个假文本文件至 {output_dir} ...")

    for i in range(num_samples):
        file_path = output_dir / f"dummy_text_{i:03d}.txt"

        # 模拟长文本，重复几次句子来满足 TokenWindowExtractOp 的窗口切分需求
        raw_text = (f"Sample_{i}: This is a dummy elite training corpus designed "
                     "specifically for pipeline automation testing. " * 10)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(raw_text)

    print("[Text] 文本生成完毕！")

def main():
    project_root = Path(__file__).resolve().parent.parent
    dummy_datasets_dir = project_root / "outputs" / "dummy_datasets"

    vision_dir = dummy_datasets_dir / "vision"
    text_dir = dummy_datasets_dir / "text"

    makedirs(vision_dir)
    makedirs(text_dir)

    print("="*40)
    print("[INFO] 开始构建本地测试夹具 (Test Fixtures)")
    print("="*40)

    generate_vision_fixtures(vision_dir, num_samples=500)
    generate_text_fixtures(text_dir, num_samples=500)

    print("="*40)
    print(f"[INFO] 成功生成 Dummy Datasets: {dummy_datasets_dir}")

if __name__ == "__main__":
    main()
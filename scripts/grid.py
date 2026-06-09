import sys
import shutil
import itertools
from pathlib import Path

import pexpect

models = ["resnet50"]
# data_paths = ["./tests/dummy_datasets/vision"]
data_paths = ["~/Datasets/imagenet-val/"]
# samples = [3]
samples = [1000, 2500, 5000]
selectors = ["random", "clustering"]
formats = ["npz"]

experiments = list(itertools.product(models, data_paths, samples, selectors, formats))

print(f"检测到总共需要运行 {len(experiments)} 组配置...")

for i, (model, data_path, sample, selector, fmt) in enumerate(experiments, 1):
    resolved_data_path = Path(data_path).expanduser()
    dataset_name = resolved_data_path.name
    output_dir = Path("./outputs") / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"calib_m-{model}_s-{selector}_n-{sample}.{fmt}"

    cmd = [
        "uv", "run", "python", "-m", "src.main",
        "--modality", "vision",
        "--data-source", "local",
        "--data-path", str(resolved_data_path),
        "--embedder-model", model,
        "--n-samples", str(sample),
        "--selector", selector,
        "--output", str(output_path)
    ]

    print(f"\n[进度 {i}/{len(experiments)}] 正在执行: {' '.join(cmd)}")

    term_size = shutil.get_terminal_size()
    try:
        child = pexpect.spawn(
            cmd[0],
            cmd[1:],
            dimensions=(term_size.lines, term_size.columns)
        )
        child.logfile_read = sys.stdout.buffer
        child.expect(pexpect.EOF, timeout=None)
        child.close()
        if child.exitstatus != 0:
            print(f"\n[ERROR] 警告: 配置 {model}-s-{selector}-n-{sample} 运行失败！状态码: {child.exitstatus}")
            error_log = child.before.decode('utf-8', errors='replace')
            error_log_path = output_dir / f"error_m-{model}_s-{selector}_n-{sample}.log"
            error_log_path.write_text(error_log)
            print(f"\n[INFO] 详细错误日志已保存至: {error_log_path}")

    except KeyboardInterrupt:
        print("\n[INFO] 接收到中断信号，正在终止当前流水线任务...")
        child.terminate(force=True)
        print("\n[INFO] 子进程已清理，退出自动化网格搜索。")
        sys.exit(130)



# import os
# import sys
# import shutil
# import subprocess
# def run_cmd_with_stream(cmd: list[str]) -> tuple[int, str]:
#     """
#     执行命令，完美兼容 tqdm 等进度条的原地刷新，并在结束时返回完整日志。
#     """
#     env = os.environ.copy()
#     env["PYTHONUNBUFFERED"] = "1"
#     try:
#         columns, _ = shutil.get_terminal_size()
#         env["COLUMNS"] = str(columns)
#     except Exception:
#         pass

#     process = subprocess.Popen(
#         cmd,
#         stdout=subprocess.PIPE,
#         stderr=subprocess.STDOUT,
#         env=env
#     )

#     full_output_bytes = bytearray()

#     try:
#         while True:
#             chunk = process.stdout.read1(1024)
#             if not chunk:
#                 break

#             sys.stdout.buffer.write(chunk)
#             sys.stdout.buffer.flush()

#             full_output_bytes.extend(chunk)

#         process.wait()

#     except KeyboardInterrupt:
#         print("\n\n 接收到中断信号，正在终止当前流水线任务...")
#         process.terminate()
#         try:
#             process.wait(timeout=5)
#         except subprocess.TimeoutExpired:
#             process.kill()
#         print("子进程已清理，退出自动化网格搜索。")
#         sys.exit(130)
#     return process.returncode, full_output_bytes.decode('utf-8', errors='replace')

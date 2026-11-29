"""
基准脚本：测一下 CPU 跑一次矩阵乘法要多久
==========================================
对应需求文档 7.4：正式开发前必须先做基准实验。
只用 torch 和 Python 自带的标准库，不需要额外装东西。

运行方式（在项目根目录执行）：
  python scripts/bench_torch.py
"""

import time       # 用来计时（记录开始和结束的时刻）
import platform   # 用来读电脑硬件信息
import os         # 用来读 CPU 核心数
import torch      # PyTorch：做矩阵计算的库

print("=" * 50)

# ---- 第一部分：读硬件信息 ----
# platform.processor() 读出 CPU 型号；os.cpu_count() 读出逻辑核心数
print("CPU 型号:", platform.processor())
print("逻辑核心数:", os.cpu_count())
print("PyTorch 版本:", torch.__version__)

print("=" * 50)

# ---- 第二部分：测矩阵乘法耗时 ----
# 矩阵就是"一堆数字排成方阵"。AI 计算的核心动作就是矩阵乘法。
# 造两个 2048x2048 的矩阵，每个格子里是一个随机小数。
size = 2048
print(f"正在造两个 {size}x{size} 的矩阵……")
a = torch.randn(size, size)
b = torch.randn(size, size)

# 计时：记下开始时刻
start = time.time()
# 做矩阵乘法（这一步最耗 CPU，AI 训练/推理主要就是它）
result = torch.mm(a, b)
# 记下结束时刻
end = time.time()

# 两个时刻相减，就是这次计算花的秒数
elapsed = end - start
print(f"一次 {size}x{size} 矩阵乘法耗时: {elapsed:.3f} 秒")

# ---- 第三部分：说明 ----
print("=" * 50)
print("基准完成。把上面的 CPU 型号 / 核心数 / 耗时抄进 docs/基准报告.md")

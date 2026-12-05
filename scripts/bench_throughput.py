"""
Day 13：CPU 推理吞吐基准（对应需求 7.4）
=========================================
前面测的"矩阵乘法 0.052 秒"只是 CPU 原始算力，不是真正处理视频的速度。
这个脚本测真实链路的速度，产出报告要的三块硬数据 + 100GB 估算：

  1. 图像编码吞吐：batch=1/8/32 各是多少帧/秒
  2. 文本编码吞吐：单条中文查询耗时
  3. 峰值内存：进程内存最高占用
  4. 结论：按实测吞吐估算 100GB 素材要处理多久

怎么跑：在项目目录的 cmd 里敲   python scripts/bench_throughput.py
注意：模型加载要等几秒，中间没输出是正常的。
"""

import glob
import os
import platform
import time
import ctypes
from ctypes import wintypes

import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize


# ---- 读进程峰值内存（Windows 自带功能，不用额外装包）----
class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_memory_mb():
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        # 64 位 Windows 上句柄是 8 字节，必须声明返回类型，否则被截断成 4 字节就读失败
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        if ok:
            return pmc.PeakWorkingSetSize / 1024 / 1024
    except Exception as e:
        print(f"  (内存读取失败: {e})")
    return None


def main():
    print("=" * 62)
    print("CPU 推理吞吐基准  ——  需求 7.4")
    print("=" * 62)
    print("CPU       :", platform.processor())
    print("逻辑核心  :", os.cpu_count())
    print("PyTorch   :", torch.__version__)
    print()

    # ---- 第 1 步：加载模型（加载时间不计入编码耗时）----
    print("正在加载 RN50 模型...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()
    print("模型加载完成！")
    print()

    # ---- 第 2 步：准备一张图，用它反复编码来测速度 ----
    files = sorted(glob.glob("data/frames_real/frame_*.png"))
    if not files:
        print("没找到图！确认 data/frames_real/ 里有 frame_01.png 等文件")
        return
    img = preprocess(Image.open(files[0]))
    print(f"用 {files[0]} 做速度测试（测的是速度，图的内容不影响结果）")
    print()

    with torch.no_grad():
        # 预热一次：第一次编码会有初始化开销，不算进正式测量
        _ = model.encode_image(img.unsqueeze(0))

        # ---- 第 3 步：图像编码吞吐 ----
        print("=" * 62)
        print("[1] 图像编码吞吐（batch = 一次喂几张）")
        print("=" * 62)
        fps_by_batch = {}
        for batch, repeats in [(1, 10), (8, 5), (32, 3)]:
            x = torch.stack([img] * batch)
            t0 = time.time()
            for _ in range(repeats):
                _ = model.encode_image(x)
            seconds_per_batch = (time.time() - t0) / repeats
            fps = batch / seconds_per_batch
            fps_by_batch[batch] = fps
            ms_per_frame = seconds_per_batch / batch * 1000
            print(
                f"  batch={batch:<3} → {fps:6.1f} 帧/秒"
                f"   （单帧 {ms_per_frame:.0f} 毫秒，测 {repeats} 次取平均）"
            )

        print()
        # ---- 第 4 步：文本编码吞吐 ----
        print("=" * 62)
        print("[2] 文本编码吞吐（用户打一个词要等多久）")
        print("=" * 62)
        text_input = tokenize(["猫"])
        t0 = time.time()
        for _ in range(20):
            _ = model.encode_text(text_input)
        text_ms = (time.time() - t0) / 20 * 1000
        print(f"  单条中文查询：{text_ms:.0f} 毫秒（测 20 次取平均）")

    print()
    # ---- 第 5 步：峰值内存 ----
    print("=" * 62)
    print("[3] 峰值内存")
    print("=" * 62)
    mem = peak_memory_mb()
    if mem:
        print(f"  进程峰值内存：{mem:.0f} MB（约 {mem / 1024:.2f} GB）")
        print(f"  占 15.7GB 物理内存的：{mem / 1024 / 15.7 * 100:.0f}%")
    else:
        print("  没读到（不影响其他数据）")

    # ---- 第 6 步：用实测吞吐估算 100GB ----
    print()
    print("=" * 62)
    print("[4] 结论：100 GB 素材全量处理要多久？")
    print("=" * 62)
    # 假设一：视频码率。1080p 网络视频常见 2~8 Mbps，取中间值 4
    Mbps = 4
    total_hours = 100 * 1024 * 8 / Mbps / 3600
    # 假设二：抽帧密度。当前脚本用 fps=1，即每秒抽 1 帧
    total_frames = total_hours * 3600
    # 自动挑实测最快的 batch —— 不要想当然认为"越大越好"
    best_batch = max(fps_by_batch, key=fps_by_batch.get)
    fps = fps_by_batch[best_batch]
    encode_seconds = total_frames / fps
    encode_hours = encode_seconds / 3600

    print(f"  假设 1：视频平均码率 {Mbps} Mbps（1080p 常见值）")
    print(f"          → 100 GB ≈ {total_hours:.0f} 小时视频")
    print(f"  假设 2：每秒抽 1 帧（当前 fps=1 策略）")
    print(f"          → 共约 {int(total_frames):,} 帧")
    print(f"  实测  ：batch={best_batch} 最快，{fps:.1f} 帧/秒")
    print(f"          → 纯编码耗时约 {encode_hours:.1f} 小时")
    print()
    print("  对照需求硬指标：1 小时视频端到端 ≤ 30 分钟（上限 60 分钟）")
    one_hour_frames = 3600
    one_hour_minutes = one_hour_frames / fps / 60
    print(f"  按本次实测：1 小时视频编码约 {one_hour_minutes:.1f} 分钟")
    print()
    print("  注意：这是纯编码的理想估算，还没算解码抽帧、写库等开销。")
    print("=" * 62)
    print("把上面的硬数据抄进 docs/基准报告.md，结论用你自己的话写。")


if __name__ == "__main__":
    main()

"""
Day 10：换成真实视频帧，再测一次图文相似度

昨天喂给模型的是人造纯色块，分数只差 0.008。今天换成从真实视频抽出来的帧，
看分数差距会不会变大——用来验证你昨天下的判断："这是数据问题"。

这个文件做什么：
  1. 读 data/frames/ 目录下你抽好的真实帧（抽帧是上一条 ffmpeg 命令做的）
  2. 把每一帧编码成向量（跟 Day 8 一样的 encode_image）
  3. 把几个中文词编码成向量（跟 Day 9 一样的 encode_text）
  4. 两两算余弦相似度，并算出每个词的最大分差

怎么跑：在项目目录的 cmd 里敲   python scripts/compare_frames.py
"""

import glob
import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize


def cos_sim(a, b):
    """余弦相似度：长度归一到 1 后点积，越接近 1 越像。"""
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return (a @ b.T).item()


def main():
    # ---- 第 1 步：找到你抽好的帧 ----
    frame_files = sorted(glob.glob("data/frames/frame_*.jpg"))
    if not frame_files:
        print("没找到帧！先在 cmd 跑抽帧命令，生成 data/frames/frame_*.jpg")
        return
    print(f"找到 {len(frame_files)} 张真实帧：{frame_files}")

    # ---- 第 2 步：加载模型 ----
    print("正在加载 RN50 模型...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()
    print("模型加载完成！")

    # ---- 第 3 步：真实帧 → 向量 ----
    with torch.no_grad():
        frame_vecs = [
            model.encode_image(preprocess(Image.open(f)).unsqueeze(0))
            for f in frame_files
        ]
    print(f"帧向量数量：{len(frame_vecs)}，每个维度：{tuple(frame_vecs[0].shape)}")

    # ---- 第 4 步：中文词 → 向量 ----
    # 测试视频是彩条测试图，里面有红、绿、蓝等色条和一个数字
    words = ["红色", "绿色", "蓝色", "数字"]
    text_input = tokenize(words)
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)
    print(f"文字向量维度：{tuple(text_vecs.shape)}")

    # ---- 第 5 步：算相似度 + 最大分差 ----
    print("=" * 66)
    print("相似度表（数字越大越像；最后一列 = 最大分差）")
    print("=" * 66)
    header = "词".ljust(8) + "".join(f"第{i+1}帧".ljust(10) for i in range(len(frame_files))) + "最大分差"
    print(header)
    for i, word in enumerate(words):
        scores = [cos_sim(text_vecs[i], fv) for fv in frame_vecs]
        spread = max(scores) - min(scores)          # 最大分 - 最小分 = 拉开的距离
        cells = "".join(f"{s:.3f}".ljust(10) for s in scores)
        print(word.ljust(8) + cells + f"{spread:.3f}")

    print("=" * 66)
    print("对比昨天：纯色块那次分差只有 0.008。看今天的分差是不是变大了。")


if __name__ == "__main__":
    main()

"""
Day 9：让电脑"看懂"中文词——文字编码 + 图文相似度

这个文件做什么：
  1. 加载 RN50 模型（Day 8 已经下载过权重，这次直接读本地，很快）
  2. 造 3 张纯色图：红色、蓝色、黄色
  3. 把 3 个中文词（"红色""蓝色""黄色"）也编码成向量
  4. 两两算相似度，看"红色"这个词的数字，是不是跟红图的数字最像

为什么能比？因为文字和图片被同一个模型翻译成"同一种数字语言"（都是 1024 维向量），
放在同一个空间里，所以可以比距离——这就是"用文字搜图"的核心。

怎么跑：在项目目录的 cmd 里敲   python scripts/encode_text.py
"""

import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize   # tokenize：把中文词切成模型认识的数字编号


def cos_sim(a, b):
    """余弦相似度：先把两个向量"长度"归一到 1，再比方向。
    结果在 -1 到 1 之间，越接近 1 表示越像。"""
    a = a / a.norm(dim=-1, keepdim=True)   # 除以自己的长度 → 长度变成 1
    b = b / b.norm(dim=-1, keepdim=True)
    return (a @ b.T).item()                # 点积：方向越一致，数字越大


def main():
    # ---- 第 1 步：加载模型 ----
    print("正在加载 RN50 模型（这次读本地缓存，很快）...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()                            # 考试模式：不训练，只推理
    print("模型加载完成！")

    # ---- 第 2 步：造 3 张纯色图 ----
    colors = {
        "红色": (220, 60, 60),
        "蓝色": (60, 80, 200),
        "黄色": (240, 220, 80),
    }
    image_inputs = {}
    for name, rgb in colors.items():
        img = Image.new("RGB", (224, 224), color=rgb)
        image_inputs[name] = preprocess(img).unsqueeze(0)
    print("测试图已生成：红、蓝、黄各一张")

    # ---- 第 3 步：图片 → 向量 ----
    # 跟 Day 8 一模一样的做法
    with torch.no_grad():
        image_vecs = {name: model.encode_image(x) for name, x in image_inputs.items()}

    # ---- 第 4 步：文字 → 向量（今天的新东西）----
    words = ["红色", "蓝色", "黄色"]
    text_input = tokenize(words)            # 中文词 → 数字编号（模型只认数字）
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)
    print("文字向量维度:", tuple(text_vecs.shape))   # 应该也是 (3, 1024)

    # ---- 第 5 步：两两比相似度 ----
    print("=" * 60)
    print("相似度表（数字越大越像；1.0 = 完全一样）")
    print("=" * 60)
    for i, word in enumerate(words):
        parts = []
        for img_name in colors:
            sim = cos_sim(text_vecs[i], image_vecs[img_name])
            parts.append(f"{img_name}: {sim:.3f}")
        print(f"词「{word}」 → " + "   ".join(parts))


if __name__ == "__main__":
    main()

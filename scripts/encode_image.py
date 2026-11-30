"""
Day 8：让电脑"看懂"一张图——Chinese-CLIP 单图编码

这个文件做什么：
  1. 加载 RN50 模型（第一次运行会自动下载约 300MB 权重）
  2. 造一张测试图（先不碰视频，抽帧是 Day 11 的事）
  3. 把图变成一串数字（向量）——这就是"电脑看懂图片"的样子
  4. 跑两次，看结果是不是一模一样（需求里的"确定性"）

怎么跑：在项目目录的 cmd 里敲   python scripts/encode_image.py
"""

import torch                              # PyTorch，负责张量计算和模型运行
from PIL import Image, ImageDraw          # Pillow，负责造一张测试图片
from cn_clip.clip import load_from_name, image_transform   # Chinese-CLIP 的加载和预处理函数


def main():
    # ---- 第 1 步：加载模型 ----
    # device="cpu"：明确用 CPU（咱们全程不依赖显卡）
    # use_modelscope=True：从国内 ModelScope 下载权重，比国外快
    # 第一次运行会下载 clip_cn_rn50.pt（约 300MB），慢是正常的，等它跑完
    print("正在加载 RN50 模型（第一次会下载约 300MB，请耐心等）...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()                          # 切到"考试模式"：不训练，只做推理，结果才稳定
    print("模型加载完成！")

    # ---- 第 2 步：造一张测试图 ----
    # 先不碰视频，用 Pillow 画一张带色块的图，保证脚本能独立跑通
    img = Image.new("RGB", (224, 224), color=(30, 60, 120))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 180, 180], fill=(220, 60, 60))   # 画一个红色方块
    draw.ellipse([80, 80, 160, 160], fill=(240, 220, 80))    # 画一个黄色圆
    print("测试图已生成（224x224，带红色方块和黄色圆）")

    # ---- 第 3 步：图 → 向量 ----
    # preprocess：把图片缩放、裁剪、转成模型认识的数字格式
    # unsqueeze(0)：在最前面加一个"批次"维度（模型习惯一次处理一批图，哪怕只有一张）
    image_input = preprocess(img).unsqueeze(0)

    # torch.no_grad()：告诉 PyTorch"别记录计算过程"，推理时更快、更省内存
    with torch.no_grad():
        vector = model.encode_image(image_input)

    # ---- 第 4 步：打印结果 ----
    print("=" * 50)
    print("向量维度:", tuple(vector.shape))       # 看它有多少维
    print("向量前 10 个数字:", [round(x, 4) for x in vector[0][:10].tolist()])
    print("=" * 50)

    # ---- 第 5 步：确定性验证 ----
    # 同一张图再编码一次，两次结果必须完全一样（这就是需求里的"确定性"）
    with torch.no_grad():
        vector_again = model.encode_image(image_input)
    same = torch.equal(vector, vector_again)
    print("同一张图跑两次，结果完全一样吗:", same)
    print("（True = 确定性成立，这正是检索系统需要的：同一张图每次都得到同一个向量）")


if __name__ == "__main__":
    main()

"""
Day 12：换成内容不同的真实画面，验收"检索效果"

昨天彩条图四帧雷同，三个词都返回同一张——链路通了但效果没验证。
今天换成三张内容完全不同的图（猫 / 面 / 车），验证：
  "数据要不一样，模型才分得出" —— 也就是需求里的"相关"验收。

这个文件做什么：
  1. 读 data/frames_real/ 里的三张图（内容各不相同）
  2. 编码成向量，存进 Qdrant
  3. 用"猫 / 汽车 / 面条"三个词查询，返回最像的帧
  4. 打印完整相似度表 + 最大分差，看分数是不是拉开了

怎么跑：在项目目录的 cmd 里敲   python scripts/mvp1_real.py
"""

import glob
import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

COLLECTION = "video_frames_real"     # 用新集合名，不跟昨天的彩条数据混
QDRANT_PATH = "data/qdrant_local"


def main():
    # ---- 第 1 步：加载模型 ----
    print("正在加载 RN50 模型...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()
    print("模型加载完成！")

    # ---- 第 2 步：读真实图 → 编码成向量 ----
    frame_files = sorted(glob.glob("data/frames_real/frame_*.png"))
    if not frame_files:
        print("没找到图！确认 data/frames_real/ 里有 frame_01.png 等文件")
        return
    print(f"读到 {len(frame_files)} 张内容不同的图：{frame_files}")

    with torch.no_grad():
        frame_vecs = [
            model.encode_image(preprocess(Image.open(f)).unsqueeze(0)).squeeze(0)
            for f in frame_files
        ]
    print(f"每张图的向量维度：{tuple(frame_vecs[0].shape)}")

    # ---- 第 3 步：存进 Qdrant ----
    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=v.tolist(), payload={"frame_path": f})
        for i, (v, f) in enumerate(zip(frame_vecs, frame_files))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"已把 {len(points)} 条向量存进 Qdrant")

    # ---- 第 4 步：中文词查询 ----
    # 用跟图对应的词：猫、汽车、面条
    words = ["猫", "汽车", "面条"]
    text_input = tokenize(words)
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)

    print("=" * 66)
    print("中文搜图结果（每个词返回最像的一张图）")
    print("=" * 66)
    for word, tvec in zip(words, text_vecs):
        try:
            hits = client.query_points(
                collection_name=COLLECTION, query=tvec.tolist(), limit=3
            ).points
        except AttributeError:
            hits = client.search(
                collection_name=COLLECTION, query_vector=tvec.tolist(), limit=3
            )
        top = hits[0]
        print(f"「{word}」 → 最像 {top.payload['frame_path']}，相似度 {top.score:.3f}")

    # ---- 第 5 步：完整相似度表 ----
    # 手算每个词对每张图的余弦相似度，让你看到"分数拉开了"
    print("=" * 66)
    print("完整相似度表（数字越大越像；最后一列 = 最大分差）")
    print("=" * 66)

    def cos_sim(a, b):
        a = a / a.norm()
        b = b / b.norm()
        return float(a @ b)

    header = "词".ljust(8) + "".join(f"图{i+1}".ljust(10) for i in range(len(frame_files))) + "最大分差"
    print(header)
    for word, tvec in zip(words, text_vecs):
        scores = [cos_sim(tvec, fv) for fv in frame_vecs]
        spread = max(scores) - min(scores)
        cells = "".join(f"{s:.3f}".ljust(10) for s in scores)
        print(word.ljust(8) + cells + f"{spread:.3f}")

    print("=" * 66)
    print("图1=猫  图2=面条  图3=汽车")
    print("对比昨天彩条图：那时最大分差只有 0.008，三个词都返回同一张。")
    print("今天看两点：① 三个词是不是返回了三张不同的图？② 分差是不是明显变大了？")


if __name__ == "__main__":
    main()

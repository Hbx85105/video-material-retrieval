"""
Day 11：MVP1 最小链路 —— 向量入库 + 中文搜图

这个文件做什么（串起之前所有步骤）：
  1. 加载 RN50 模型
  2. 读 data/frames/ 里抽好的帧，编码成向量（Day 8/10 的活）
  3. 把向量 + 帧的路径存进 Qdrant（本地模式，数据落盘到 data/qdrant/）
  4. 输入中文词，编码成向量，去 Qdrant 里搜最像的帧（Day 9 的活）
  5. 打印召回结果——这就是"文字搜图"的完整闭环

怎么跑：在项目目录的 cmd 里敲   python scripts/mvp1_search.py
前置：先 pip install qdrant-client
"""

import glob
import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

COLLECTION = "video_frames"          # 集合名：Qdrant 里装向量的"表"
QDRANT_PATH = "data/qdrant_local"    # 本地数据库存哪儿


def main():
    # ---- 第 1 步：加载模型 ----
    print("正在加载 RN50 模型...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()
    print("模型加载完成！")

    # ---- 第 2 步：读帧 → 编码成向量 ----
    frame_files = sorted(glob.glob("data/frames/frame_*.jpg"))
    if not frame_files:
        print("没找到帧！先跑 Day 10 的抽帧命令生成 data/frames/frame_*.jpg")
        return
    print(f"读到 {len(frame_files)} 张帧，正在编码...")

    with torch.no_grad():
        frame_vecs = [
            model.encode_image(preprocess(Image.open(f)).unsqueeze(0)).squeeze(0)
            for f in frame_files
        ]
    print(f"每张帧的向量维度：{tuple(frame_vecs[0].shape)}")

    # ---- 第 3 步：把向量存进 Qdrant（本地模式）----
    # QdrantClient(path=...) 是本地模式：数据存硬盘，不用装服务器、不用联网
    client = QdrantClient(path=QDRANT_PATH)

    # 如果集合已存在就先删掉，保证每次跑都是干净的（避免重复插入）
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

    # PointStruct = 一条记录：id（编号）+ vector（向量）+ payload（附带的原图路径）
    points = [
        PointStruct(
            id=i,
            vector=vec.tolist(),
            payload={"frame_path": f},   # 存原图路径，召回后能知道是哪张图
        )
        for i, (vec, f) in enumerate(zip(frame_vecs, frame_files))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"已把 {len(points)} 条向量存进 Qdrant（{QDRANT_PATH}）")

    # ---- 第 4 步：中文词 → 向量 → 搜 ----
    words = ["红色", "数字", "蓝色"]
    text_input = tokenize(words)
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)

    print("=" * 60)
    print("中文搜图结果（每个词返回最像的一张帧）")
    print("=" * 60)
    for word, tvec in zip(words, text_vecs):
        # 新版本用 query_points；老版本用 search，这里做兼容
        try:
            hits = client.query_points(
                collection_name=COLLECTION,
                query=tvec.tolist(),
                limit=1,
            ).points
        except AttributeError:
            hits = client.search(
                collection_name=COLLECTION,
                query_vector=tvec.tolist(),
                limit=1,
            )
        top = hits[0]
        path = top.payload["frame_path"]
        print(f"「{word}」 → 最像 {path}，相似度 {top.score:.3f}")

    print("=" * 60)
    print("链路走完了：抽帧 → 向量 → 存库 → 中文查询 → 返回帧路径")
    print("注意：现在是彩条测试图，四帧雷同，相似度差别很小。")
    print("换成内容不同的真实画面，召回结果才会有明显区分——这是数据问题，不是代码问题。")


if __name__ == "__main__":
    main()

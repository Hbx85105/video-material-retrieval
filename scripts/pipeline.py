"""
Day 14：批处理流水线 —— 一条命令跑完全程
==========================================
前面几天你是分三次手动跑：抽帧(Day10) → 编码存库(Day11) → 查询(Day12)。
今天把这三步串成一条自动流水线：给一支视频，自动完成
  抽帧 → 去重 → 编码 → 存库 → 查询，并且每一步都打印耗时。

这就是需求文档里"离线批处理管线"的雏形，也是从"一堆脚本"到"一个系统"的第一步。

怎么跑：在项目目录的 cmd 里敲   python scripts/pipeline.py
"""

import glob
import os
import subprocess
import time

import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

VIDEO = "data/samples/real_scenes.mp4"   # 待处理的视频
FRAME_DIR = "data/frames_pipeline"       # 抽出来的帧放这里
COLLECTION = "video_pipeline"            # Qdrant 里的集合名
QDRANT_PATH = "data/qdrant_local"

WORDS = ["猫", "汽车", "面条"]           # 查询词，对应视频里三段画面


def step(title, fn):
    """跑一步并打印耗时。fn 是一个函数，这里调用它并计时。"""
    t0 = time.time()
    print(f"\n--- {title} ---")
    result = fn()
    print(f"耗时 {time.time() - t0:.2f} 秒")
    return result


def extract_frames():
    """第1步：用 ffmpeg 从视频抽帧（每秒 1 帧）。"""
    os.makedirs(FRAME_DIR, exist_ok=True)
    for old in glob.glob(f"{FRAME_DIR}/*.jpg"):
        os.remove(old)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", VIDEO,
         "-vf", "fps=1", f"{FRAME_DIR}/frame_%03d.jpg"],
        check=True,
    )
    files = sorted(glob.glob(f"{FRAME_DIR}/*.jpg"))
    print(f"抽出 {len(files)} 帧")
    return files


def dedupe(files):
    """第2步：去掉内容相同的帧。静态画面会抽出很多一模一样的帧，没必要都编码。"""
    seen = set()
    unique = []
    for f in files:
        # 把图缩成 8x8 灰度，算一个"指纹"；指纹一样的视为同一张
        img = Image.open(f).convert("L").resize((9, 8))
        px = list(img.getdata())
        bits = tuple(
            px[r * 9 + c] > px[r * 9 + c + 1]
            for r in range(8) for c in range(8)
        )
        if bits not in seen:
            seen.add(bits)
            unique.append(f)
    print(f"去重后剩 {len(unique)} 张不同画面（原来 {len(files)} 帧）")
    return unique


def encode(files, model, preprocess):
    """第3步：把每张图编码成 1024 维向量。"""
    vecs = []
    with torch.no_grad():
        for f in files:
            img = preprocess(Image.open(f)).unsqueeze(0)
            vec = model.encode_image(img).squeeze(0)
            vecs.append(vec)
    print(f"编码出 {len(vecs)} 条向量，每条 {tuple(vecs[0].shape)}")
    return vecs


def store(vecs, files):
    """第4步：把向量和对应的帧路径存进 Qdrant。"""
    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=v.tolist(), payload={"frame_path": f})
        for i, (v, f) in enumerate(zip(vecs, files))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"存进 Qdrant {len(points)} 条")
    return client


def query(client, model):
    """第5步：输入中文词，返回最像的帧。"""
    text_vec = tokenize(WORDS)
    with torch.no_grad():
        text_vecs = model.encode_text(text_vec)
    print("=" * 60)
    print("中文词召回结果")
    print("=" * 60)
    for word, tvec in zip(WORDS, text_vecs):
        try:
            hits = client.query_points(
                collection_name=COLLECTION, query=tvec.tolist(), limit=1
            ).points
        except AttributeError:
            hits = client.search(
                collection_name=COLLECTION, query_vector=tvec.tolist(), limit=1
            )
        top = hits[0]
        print(f"「{word}」 → {top.payload['frame_path']}，相似度 {top.score:.3f}")


def main():
    print("=" * 60)
    print(f"批处理流水线  |  输入视频：{VIDEO}")
    print("=" * 60)

    # 注意：加载模型不算在流水线耗时里，它是准备工作
    print("加载 RN50 模型（准备工作，不计入流水线耗时）...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()

    total = time.time()
    files = step("[1/5] 抽帧", extract_frames)
    files = step("[2/5] 去重", lambda: dedupe(files))
    vecs = step("[3/5] 编码", lambda: encode(files, model, preprocess))
    client = step("[4/5] 存库", lambda: store(vecs, files))
    step("[5/5] 查询", lambda: query(client, model))

    print("\n" + "=" * 60)
    print(f"流水线全程耗时（不含模型加载）：{time.time() - total:.2f} 秒")
    print("=" * 60)
    print("看重点：① 三个词有没有召回三张不同的帧？② 哪一步最耗时？")


if __name__ == "__main__":
    main()

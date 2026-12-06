"""
Day 16：带时间定位的检索 —— 从"找一张图"到"找一个片段"
========================================================
前面的检索只返回帧图片路径，剪辑师拿到图却不知道它在视频第几秒，没法用。
今天建立"帧 → 时间戳"映射，让每条检索结果输出：视频路径 + 起止时间 + 代表帧。

对应需求 P0：
  "建立 video → segment → 时间范围 → 关键帧 的映射，检索结果可直接生成片段时间定位"
  "任一命中项可输出：视频路径、起止时间、代表帧"

关键做法：时间戳必须在抽帧那一刻算出来，跟着帧一起存进向量库——事后补不回来。

怎么跑：在项目目录的 cmd 里敲   python scripts/segment_search.py
"""

import glob
import os
import re
import subprocess

import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

VIDEO = "data/samples/real_scenes.mp4"   # 3 段画面：猫(0-3s) → 面(3-6s) → 车(6-10s)
FRAME_DIR = "data/frames_segment"
COLLECTION = "video_segments"
QDRANT_PATH = "data/qdrant_local"
FPS = 1                                   # 每秒抽 1 帧

WORDS = ["猫", "面条", "汽车"]


def frame_to_time(path):
    """从文件名 frame_005.jpg 解析出帧号 5，换算成时间戳。

    第 1 帧对应 0 秒，第 2 帧对应 1 秒……所以 时间 = (帧号 - 1) / FPS。
    这就是"帧号 ↔ 时间戳"的可逆映射（需求里的 VFR 归一化思路简化版）。
    """
    number = int(re.search(r"(\d+)", os.path.basename(path)).group(1))
    return (number - 1) / FPS


def extract_frames():
    """抽帧，返回 [(帧路径, 时间戳), ...]。抽的那一刻就算好时间。"""
    os.makedirs(FRAME_DIR, exist_ok=True)
    for old in glob.glob(f"{FRAME_DIR}/*.jpg"):
        os.remove(old)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", VIDEO,
         "-vf", f"fps={FPS}", f"{FRAME_DIR}/frame_%03d.jpg"],
        check=True,
    )
    files = sorted(glob.glob(f"{FRAME_DIR}/*.jpg"))
    items = [(f, frame_to_time(f)) for f in files]
    print(f"抽出 {len(items)} 帧，时间戳从 {items[0][1]:.1f}s 到 {items[-1][1]:.1f}s")
    return items


def dedupe(items):
    """去掉内容相同的帧，但保留这一画面第一次出现的时间戳。"""
    seen, unique = set(), []
    for f, t in items:
        img = Image.open(f).convert("L").resize((9, 8))
        px = list(img.getdata())
        bits = tuple(px[r * 9 + c] > px[r * 9 + c + 1] for r in range(8) for c in range(8))
        if bits not in seen:
            seen.add(bits)
            unique.append((f, t))
    print(f"去重后剩 {len(unique)} 张，时间戳：{[round(t, 1) for _, t in unique]}")
    return unique


def encode(items, model, preprocess):
    vecs = []
    with torch.no_grad():
        for f, _ in items:
            img = preprocess(Image.open(f)).unsqueeze(0)
            vecs.append(model.encode_image(img).squeeze(0))
    return vecs


def store(items, vecs):
    """存库时把时间戳写进 payload —— 这是今天最关键的一步。"""
    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    half = 1.0 / FPS / 2          # 抽帧间隔的一半：这一帧代表前后各 0.5 秒
    points = []
    for i, ((f, t), v) in enumerate(zip(items, vecs)):
        points.append(PointStruct(
            id=i,
            vector=v.tolist(),
            payload={
                "video": VIDEO,           # 视频路径
                "frame_path": f,          # 代表帧
                "timestamp": round(t, 3), # 时间点（秒，3 位小数 —— 需求要求）
                "start": round(max(0, t - half), 3),  # 片段起点
                "end": round(t + half, 3),            # 片段终点
            },
        ))
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"存进 Qdrant {len(points)} 条，每条都带 video / start / end / frame_path")
    return client


def query(client, model):
    text_input = tokenize(WORDS)
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)
    print("=" * 68)
    print("带时间定位的检索结果")
    print("=" * 68)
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
        p = top.payload
        print(f"「{word}」 → 视频 {p['video']}")
        print(f"        片段 {p['start']:.1f}s – {p['end']:.1f}s（命中 {p['timestamp']:.1f}s）")
        print(f"        代表帧 {p['frame_path']}  相似度 {top.score:.3f}")


def main():
    print("=" * 68)
    print(f"时间定位检索  |  视频：{VIDEO}")
    print("=" * 68)
    print("加载 RN50 模型...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()

    items = extract_frames()
    items = dedupe(items)
    vecs = encode(items, model, preprocess)
    client = store(items, vecs)
    query(client, model)

    print("=" * 68)
    print("自己判断：猫 / 面 / 车 命中的时间是不是依次靠后？")
    print("（视频内容顺序：猫 0-3s → 面 3-6s → 车 6-10s）")
    print("=" * 68)


if __name__ == "__main__":
    main()

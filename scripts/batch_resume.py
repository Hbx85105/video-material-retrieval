"""
Day 15：断点续处理流水线 —— 中断重来，不重复干活
==================================================
Day 14 的流水线能跑，但它是"一次性"的：重跑一次，所有视频从头再来。
今天加一个"记录本"（data/processed.json）：
  - 处理一支视频前，先算它的 SHA-256 指纹（Day 1 学的），查记录本
  - 指纹在记录里且标记完成 → 跳过，不重复编码
  - 不在 → 走完整流水线，完成后把指纹和完成标记写回记录本

对应需求 P0：强制中断后重启，已完成视频不重复向量化（依据文件哈希 + 阶段完成标记）。
另外加了异常隔离：一支视频失败不影响批次里其他视频。

怎么跑：在项目目录的 cmd 里敲   python scripts/batch_resume.py
验证断点续处理：连跑两次。第一次处理 3 支，第二次应该全部跳过。
"""

import glob
import hashlib
import json
import os
import subprocess
import time

import torch
from PIL import Image
from cn_clip.clip import load_from_name, tokenize
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

VIDEO_DIR = "data/samples"           # 待处理视频目录（整批）
STATE_FILE = "data/processed.json"   # 记录本：记下已完成视频的指纹
FRAME_ROOT = "data/frames_pipeline"  # 抽出的帧，按视频名分子目录
QDRANT_PATH = "data/qdrant_local"
WORDS = ["猫", "汽车", "面条"]


def sha256_of_file(path):
    """文件指纹：内容一样指纹就一样，内容改了指纹就变。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state():
    """读记录本；第一次跑时文件不存在，返回空字典。"""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    """写回记录本——写到磁盘上，程序关了也不丢。"""
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def process_video(video, model, preprocess):
    """完整处理一支视频：抽帧 → 去重 → 编码 → 存库。"""
    stem = os.path.splitext(os.path.basename(video))[0]
    frame_dir = os.path.join(FRAME_ROOT, stem)
    collection = "video_" + stem

    # 第1步：抽帧
    os.makedirs(frame_dir, exist_ok=True)
    for old in glob.glob(os.path.join(frame_dir, "*.jpg")):
        os.remove(old)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", video,
         "-vf", "fps=1", os.path.join(frame_dir, "frame_%03d.jpg")],
        check=True,
    )
    files = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))

    # 第2步：去重（内容相同的静态帧只留一张）
    seen, unique = set(), []
    for f in files:
        img = Image.open(f).convert("L").resize((9, 8))
        px = list(img.getdata())
        bits = tuple(px[r * 9 + c] > px[r * 9 + c + 1] for r in range(8) for c in range(8))
        if bits not in seen:
            seen.add(bits)
            unique.append(f)

    # 第3步：编码
    vecs = []
    with torch.no_grad():
        for f in unique:
            img = preprocess(Image.open(f)).unsqueeze(0)
            vecs.append(model.encode_image(img).squeeze(0))

    # 第4步：存库（每支视频一个集合，互不覆盖）
    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=v.tolist(), payload={"frame_path": f})
        for i, (v, f) in enumerate(zip(vecs, unique))
    ]
    client.upsert(collection_name=collection, points=points)
    print(f"    抽帧 {len(files)} → 去重 {len(unique)} → 入库 {len(points)} 条")


def query_demo(model):
    """在真实画面那支视频的库里查询，确认检索还正常。"""
    collection = "video_real_scenes"
    client = QdrantClient(path=QDRANT_PATH)
    if not client.collection_exists(collection):
        print("  real_scenes 还没入库，跳过查询演示")
        return
    text_input = tokenize(WORDS)
    with torch.no_grad():
        text_vecs = model.encode_text(text_input)
    print("=" * 60)
    print("检索演示（在 real_scenes 这支视频里查）")
    print("=" * 60)
    for word, tvec in zip(WORDS, text_vecs):
        try:
            hits = client.query_points(
                collection_name=collection, query=tvec.tolist(), limit=1
            ).points
        except AttributeError:
            hits = client.search(
                collection_name=collection, query_vector=tvec.tolist(), limit=1
            )
        top = hits[0]
        print(f"「{word}」 → {top.payload['frame_path']}，相似度 {top.score:.3f}")


def main():
    print("=" * 60)
    print("断点续处理流水线  |  整批处理 data/samples/")
    print("=" * 60)
    videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
    print(f"找到 {len(videos)} 支视频：{[os.path.basename(v) for v in videos]}")

    state = load_state()
    print(f"记录本里已有 {len(state)} 条完成记录")

    print("加载 RN50 模型（准备工作）...")
    model, preprocess = load_from_name("RN50", device="cpu", use_modelscope=True)
    model.eval()

    done = skipped = failed = 0
    t0 = time.time()
    for video in videos:
        name = os.path.basename(video)
        digest = sha256_of_file(video)
        print(f"\n--- {name} ---")
        # 查记录本：指纹在、且标记完成 → 跳过
        if state.get(digest, {}).get("status") == "done":
            print("  跳过：指纹在记录本里，已处理过")
            skipped += 1
            continue
        try:
            process_video(video, model, preprocess)
            state[digest] = {"video": name, "status": "done"}
            save_state(state)     # 立刻写盘：就算下一支中断，这支也算完成了
            print("  已写入记录本")
            done += 1
        except Exception as e:
            # 异常隔离：这支失败不影响后面几支
            print(f"  失败（不影响其他视频）：{e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"本轮汇总：处理 {done} 支，跳过 {skipped} 支，失败 {failed} 支，耗时 {time.time() - t0:.2f} 秒")
    print("=" * 60)
    query_demo(model)
    print("\n验证断点续处理：把上面这条命令原样再跑一次，应该全部显示'跳过'。")


if __name__ == "__main__":
    main()

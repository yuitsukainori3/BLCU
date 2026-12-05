# -*- coding: utf-8 -*-
"""扫描候选视频：每段里能检出多少「没戴帽」和「戴帽」的人，判断值不值得标。

用法：
    python scan_candidates.py "D:\候选素材"          # 扫整个文件夹
    python scan_candidates.py a.mp4 b.mp4             # 扫指定文件
    python scan_candidates.py "D:\候选素材" --out 登记表.csv

判定（输出里的"建议"列）：
    ✅ 值得标   head ≥10 且 helmet ≥10（有对比，能练召回）
    ⚠️ 只能专项 head ≥10 但 helmet 很少（只能补裸头样本）
    ❌ 不建议   head 很少（只能当误报测试）

需要项目环境（torch + ultralytics）。找不到权重时会提示。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# ==================== 可调参数 ====================
SAMPLES = 40          # 每段视频采样多少帧
IMGSZ = 1280
PERSON_IMGSZ = 960
CONF = 0.25
PERSON_CONF = 0.30
PERSON_FILTER = True  # 只统计「挂在人身上」的框
# ==================================================

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_root() -> Path:
    """找到项目根目录（含 artifacts/weights/helmet_v0.1.0.pt 的那一级）。"""
    env = os.environ.get("COMP_ROOT")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parent, *here.parents]
    for p in candidates:
        if (p / "artifacts" / "weights" / "helmet_v0.1.0.pt").is_file():
            return p
    raise SystemExit(
        "找不到项目根目录。请设置环境变量 COMP_ROOT 指向仓库根目录，例如：\n"
        "  set COMP_ROOT=F:\\Competition"
    )


def iou_mat(a, b):
    import numpy as np

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def scan_one(model, video: Path, samples: int) -> dict:
    import cv2
    import numpy as np

    det, person = model
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"file": video.name, "error": "打不开"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0:
        cap.release()
        return {"file": video.name, "error": "读不到帧数"}

    idxs = [round(i * (total - 1) / max(1, samples - 1)) for i in range(samples)]
    heads = helms = frames_head = frames_both = 0
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        r = det.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        x = r.boxes.xyxy.cpu().numpy().astype(float) if len(r.boxes) else np.zeros((0, 4))
        c = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros(0, int)
        if PERSON_FILTER and len(x):
            rp = person.predict(frame, imgsz=PERSON_IMGSZ, conf=PERSON_CONF, classes=[0], verbose=False)[0]
            pb = rp.boxes.xyxy.cpu().numpy().astype(float)
            keep = iou_mat(x, pb).max(axis=1) > 0.01 if len(pb) else np.zeros(len(x), bool)
            x, c = x[keep], c[keep]
        nh = int((c == 0).sum()); nm = int((c == 1).sum())
        heads += nh; helms += nm
        frames_head += 1 if nh else 0
        frames_both += 1 if (nh and nm) else 0
    cap.release()

    if heads >= 10 and helms >= 10:
        verdict = "✅ 值得标"
    elif heads >= 10:
        verdict = "⚠️ 只能补裸头"
    else:
        verdict = "❌ 只能当误报测试"

    return {
        "file": video.name, "duration_s": round(total / fps, 1), "size": f"{w}x{h}",
        "head": heads, "helmet": helms, "frames_with_head": frames_head,
        "frames_with_both": frames_both, "verdict": verdict,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="扫描候选视频，判断值不值得标")
    p.add_argument("paths", nargs="+", type=Path, help="文件夹或视频文件")
    p.add_argument("--out", type=Path, default=None, help="结果写成 CSV")
    p.add_argument("--samples", type=int, default=SAMPLES)
    args = p.parse_args(argv)

    videos = []
    for item in args.paths:
        item = item.expanduser()
        if item.is_dir():
            videos += sorted(f for f in item.iterdir() if f.suffix.lower() in VIDEO_EXT)
        elif item.is_file() and item.suffix.lower() in VIDEO_EXT:
            videos.append(item)
    if not videos:
        print("没有找到视频文件（支持 mp4/avi/mov/mkv/webm）")
        return 1

    root = find_root()
    sys.path.insert(0, str(root))
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ 没装 ultralytics。请在项目环境里运行（conda activate yolo）")
        return 1

    weights = root / "artifacts" / "weights" / "helmet_v0.1.0.pt"
    person_path = root / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "yolo11s.pt"
    person_name = str(person_path) if person_path.is_file() else "yolo11s.pt"
    print(f"权重：{weights.name} + {Path(person_name).name}")
    print(f"待扫描 {len(videos)} 段，每段采样 {args.samples} 帧\n")

    det = YOLO(str(weights)); person = YOLO(person_name)
    rows = []
    t0 = time.time()
    for i, v in enumerate(videos, 1):
        r = scan_one((det, person), v, args.samples)
        rows.append(r)
        if "error" in r:
            print(f"[{i}/{len(videos)}] {r['file']}  ❌ {r['error']}")
        else:
            print(f"[{i}/{len(videos)}] {r['file']}  {r['duration_s']}s {r['size']}  "
                  f"head {r['head']:>3}  helmet {r['helmet']:>3}  {r['verdict']}")

    print(f"\n用时 {time.time() - t0:.1f} 秒")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        keys = ["file", "duration_s", "size", "head", "helmet", "frames_with_head", "frames_with_both", "verdict"]
        with args.out.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

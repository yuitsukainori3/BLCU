#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按「尺寸 × 亮度」分桶评测 helmet 的识别率（SHWD val）。

背景：模型在「小尺寸 + 深色」安全帽上明显偏弱（基线 74.6%，大目标 96.7%），
这个脚本专门量这个子类，用来验证数据增强或补数据有没有打中痛点。

    python scripts/eval_small_dark.py --weights artifacts/weights/helmet_v0.1.0.pt
    python scripts/eval_small_dark.py --weights runs/aug_ab/a/weights/best.pt --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from _ui import die, echo_config, progress, require_torch  # noqa: E402

# ==================== 可调参数 ====================
DATA_DIR = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "datasets" / "shwd"
SPLIT = "val"
IMGSZ = 1280
CONF = 0.25
IOU = 0.45
SMALL_PX = 30        # 宽 < 30px 算「小」
DARK_MEAN = 100      # 亮度均值 < 100 算「暗」
# ==================================================


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        die(f"权重不存在：{weights}")

    echo_config("分桶评测 · SHWD val", [
        ("权重", weights.name),
        ("桶", f"小 <{SMALL_PX}px / 暗 <{DARK_MEAN} / 大"),
        ("参数", f"imgsz {IMGSZ} conf {CONF} IoU {IOU}"),
    ])

    require_torch("分桶评测")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    stats = {"small_dark": [0, 0], "small_bright": [0, 0], "big": [0, 0]}
    imgs = sorted((DATA_DIR / "images" / SPLIT).glob("*.jpg"))
    for pth in progress(imgs, desc="评测", unit="img"):
        lp = DATA_DIR / "labels" / SPLIT / (pth.stem + ".txt")
        if not lp.is_file():
            continue
        img = cv2.imread(str(pth))
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gt = []
        for line in lp.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if len(q) < 5 or int(q[0]) != 1:
                continue
            _, x, y, bw, bh = map(float, q[:5])
            gt.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
        if not gt:
            continue
        r = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        px = r.boxes.xyxy.cpu().numpy().astype(float)
        pc = r.boxes.cls.cpu().numpy().astype(int)
        for b in gt:
            pw = b[2] - b[0]
            patch = gray[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
            bright = float(patch.mean()) if patch.size else 255
            key = "small_dark" if (pw < SMALL_PX and bright < DARK_MEAN) else (
                "small_bright" if pw < SMALL_PX else "big")
            hit = any(iou(q, b) >= IOU and pc[j] == 1 for j, q in enumerate(px))
            stats[key][1] += 1
            stats[key][0] += 1 if hit else 0

    print()
    out = {}
    for k, (hit, tot) in stats.items():
        rate = hit / tot if tot else 0.0
        out[k] = {"hit": hit, "total": tot, "rate": round(rate, 4)}
        label = {"small_dark": "小 + 暗", "small_bright": "小但亮", "big": "大目标"}[k]
        print(f"  {label:6s} {hit:4d}/{tot:4d} = {rate:.1%}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"weights": str(weights), **out}, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

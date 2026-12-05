#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在「YOLO 格式的帧目录」上跑视频级评测：召回 / 误合规 / 误检。

用途：回归集（如 datasets/regression_moira150）每次换权重都跑一遍，看真实视频上有没有退化。

    python scripts/eval_frames.py --images datasets/regression_moira150/images \
        --labels datasets/regression_moira150/labels \
        --weights artifacts/weights/helmet_v0.1.0.pt --imgsz 1280

口径（与 docs/实验规范.md 一致）：
- GT `head` 被同位置（IoU≥--iou）的预测 `head` 匹配 → 违规召回
- GT `head` 被预测 `helmet` 匹配 → 误合规（最危险的方向）
- 预测框与任何 GT 的 IoU 都 < --iou → 误检
- 另外报：合规召回（GT helmet 判对）、按 GT 尺寸分档的召回、误检里「附近无 GT」的占比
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

# ==================== 可调参数（只改这里） ====================
REGRESSION_DIR = ROOT / "datasets" / "regression_moira150"
WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
IMGSZ = 1280
CONF = 0.25
IOU = 0.45
DEVICE = "0"
# ============================================================


def read_image(path: Path) -> np.ndarray | None:
    """支持中文路径（cv2.imread 在 Windows 上读不了非 ASCII 路径）。"""
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def load_gt(label_path: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if len(q) >= 5:
                c = int(q[0]); x, y, bw, bh = map(float, q[1:5])
                rows.append([c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(rows, dtype=float).reshape(-1, 5)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=REGRESSION_DIR / "images")
    p.add_argument("--labels", type=Path, default=REGRESSION_DIR / "labels")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--conf", type=float, default=CONF)
    p.add_argument("--iou", type=float, default=IOU)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--json", type=Path, default=None, help="把结果写成 JSON")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    images = args.images.expanduser().resolve()
    labels = args.labels.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    if not images.is_dir():
        die(f"图片目录不存在：{images}")
    if not weights.is_file():
        die(f"权重不存在：{weights}")
    frames = sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not frames:
        die(f"{images} 下没有图片")

    echo_config("帧级回归评测", [
        ("图片", f"{images}（{len(frames)} 张）"),
        ("标签", labels),
        ("权重", weights),
        ("参数", f"imgsz {args.imgsz}    conf {args.conf}    IoU {args.iou}"),
    ])

    require_torch("回归评测")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    s = {"head_gt": 0, "head_hit": 0, "head_as_helmet": 0, "head_miss": 0,
         "helm_gt": 0, "helm_hit": 0, "helm_as_head": 0,
         "pred": 0, "fp": 0, "fp_far": 0, "fp_helmet": 0, "fp_head": 0}
    buckets = {"<15": [0, 0], "15—45": [0, 0], ">45": [0, 0]}

    bar = progress(frames, desc="评测", unit="img", disable=args.quiet)
    for path in bar:
        img = read_image(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_gt(labels / f"{path.stem}.txt", w, h)
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        px = r.boxes.xyxy.cpu().numpy().astype(float)
        pc = r.boxes.cls.cpu().numpy().astype(int)
        s["pred"] += len(px)

        m = iou_mat(px, gt[:, 1:5]) if len(px) and len(gt) else np.zeros((len(px), len(gt)))
        if len(px):
            if len(gt):
                mx = m.max(axis=1)
                bad = mx < args.iou
                s["fp"] += int(bad.sum())
                s["fp_far"] += int((mx < 0.1).sum())
            else:
                bad = np.ones(len(px), bool)
                s["fp"] += len(px)
                s["fp_far"] += len(px)
            s["fp_helmet"] += int((pc[bad] == 1).sum())
            s["fp_head"] += int((pc[bad] == 0).sum())

        for i in range(len(gt)):
            cls = int(gt[i, 0])
            if not len(px):
                if cls == 0:
                    s["head_gt"] += 1
                    s["head_miss"] += 1
                else:
                    s["helm_gt"] += 1
                continue
            j = int(np.argmax(m[:, i]))
            ok = m[j, i] >= args.iou
            if cls == 0:
                s["head_gt"] += 1
                wgt = gt[i, 3] - gt[i, 1]
                key = "<15" if wgt < 15 else ("15—45" if wgt < 45 else ">45")
                buckets[key][1] += 1
                if ok and pc[j] == 0:
                    s["head_hit"] += 1
                    buckets[key][0] += 1
                elif ok and pc[j] == 1:
                    s["head_as_helmet"] += 1
                else:
                    s["head_miss"] += 1
            else:
                s["helm_gt"] += 1
                if ok and pc[j] == 1:
                    s["helm_hit"] += 1
                elif ok and pc[j] == 0:
                    s["helm_as_head"] += 1

    n_head, n_helm = s["head_gt"], s["helm_gt"]
    lines = [
        f"帧数 {len(frames)}，GT head {n_head} / helmet {n_helm}，预测框 {s['pred']}",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 违规召回（head 判对） | {s['head_hit']}/{n_head} = {s['head_hit'] / max(1, n_head):.1%} |",
        f"| 误合规（head 判成 helmet） | {s['head_as_helmet']}/{n_head} = {s['head_as_helmet'] / max(1, n_head):.1%} |",
        f"| 完全漏检（head 未匹配） | {s['head_miss']}/{n_head} = {s['head_miss'] / max(1, n_head):.1%} |",
        f"| 合规召回（helmet 判对） | {s['helm_hit']}/{n_helm} = {s['helm_hit'] / max(1, n_helm):.1%} |",
        f"| 误检 | {s['fp']} 个（{s['fp'] / len(frames):.2f}/帧），其中 {s['fp_far']} 个附近无 GT |",
        f"| 误检的预测类别 | helmet {s['fp_helmet']} / head {s['fp_head']} |",
        "",
        "按 GT head 宽度分档的召回：" + "；".join(
            f"{k} {v[0]}/{v[1]}={v[0] / v[1]:.1%}" for k, v in buckets.items() if v[1]),
    ]
    report = "\n".join(lines)
    print(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"frames": len(frames), **s, "buckets": buckets}, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"[已写入] {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

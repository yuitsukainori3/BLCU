#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""两路推理：person（COCO 预训练）+ head/helmet（自训），按「人物归属」过滤。

判定规则
--------
一个 head/helmet 框，只有在**与某个 person 框有重叠**（IoU > 0）时才保留；
否则视为背景纹理误检（如钢筋捆上的红色浆果），丢弃。

用法
----
    # 跑视频，输出带框图 + 耗时
    python scripts/two_path_infer.py --video datasets/Pexels_11798561_workers_steel_frame_HD.mp4 --bench

    # 在标注帧上评测（带过滤 / 不带过滤对比）
    python scripts/two_path_infer.py --images datasets/regression_moira150/images \
        --labels datasets/regression_moira150/labels --eval

    # 只测速度，不落盘
    python scripts/two_path_infer.py --video <mp4> --bench --no-save
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from _ui import die, echo_config, progress, require_torch  # noqa: E402

# ==================== 可调参数（只改这里） ====================
DET_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
PERSON_WEIGHTS = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "yolo11s.pt"
IMGSZ = 1280
PERSON_IMGSZ = 960
CONF = 0.25
PERSON_CONF = 0.25
DEVICE = "0"
FILTER = True
IOU_EVAL = 0.45
# ============================================================


def read_image(path: Path):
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
            if len(q) >= 5 and q[0].isdigit():
                c = int(q[0]); x, y, bw, bh = map(float, q[1:5])
                rows.append([c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(rows, dtype=float).reshape(-1, 5)


class TwoPath:
    def __init__(self, det_path: Path, person_path: Path, device: str = DEVICE, person_imgsz: int = PERSON_IMGSZ):
        require_torch("两路推理")
        from ultralytics import YOLO

        self.det = YOLO(str(det_path))
        self.person = YOLO(str(person_path))
        self.device = device
        self.person_imgsz = person_imgsz
        self.t_det: list[float] = []
        self.t_person: list[float] = []

    def run(self, img, filter_on: bool = True):
        t0 = time.perf_counter()
        rp = self.person.predict(img, imgsz=self.person_imgsz, conf=PERSON_CONF, classes=[0],
                                 device=self.device, verbose=False)[0]
        t1 = time.perf_counter()
        rd = self.det.predict(img, imgsz=IMGSZ, conf=CONF, device=self.device, verbose=False)[0]
        t2 = time.perf_counter()
        self.t_person.append((t1 - t0) * 1000)
        self.t_det.append((t2 - t1) * 1000)

        px = rd.boxes.xyxy.cpu().numpy().astype(float)
        pc = rd.boxes.cls.cpu().numpy().astype(int)
        per = rp.boxes.xyxy.cpu().numpy().astype(float)
        if filter_on and len(px) and len(per):
            keep = iou_mat(px, per).max(axis=1) > 0.01
            px, pc = px[keep], pc[keep]
        return px, pc, per


def eval_frames(model: TwoPath, images: Path, labels: Path, filter_on: bool) -> dict:
    frames = sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    s = dict(head_gt=0, head_hit=0, head_as_helmet=0, helm_gt=0, helm_hit=0, pred=0, fp=0)
    bar = progress(frames, desc=f"评测({'过滤' if filter_on else '不过滤'})", unit="img")
    for p in bar:
        img = read_image(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_gt(labels / f"{p.stem}.txt", w, h)
        px, pc, _ = model.run(img, filter_on)
        s["pred"] += len(px)
        m = iou_mat(px, gt[:, 1:5]) if len(px) and len(gt) else np.zeros((len(px), len(gt)))
        if len(px):
            s["fp"] += int((m.max(axis=1) < IOU_EVAL).sum()) if len(gt) else len(px)
        for i in range(len(gt)):
            cls = int(gt[i, 0])
            if cls == 0:
                s["head_gt"] += 1
            else:
                s["helm_gt"] += 1
            if not len(px):
                continue
            j = int(np.argmax(m[:, i]))
            if m[j, i] < IOU_EVAL:
                continue
            if cls == 0 and pc[j] == 0:
                s["head_hit"] += 1
            elif cls == 1 and pc[j] == 1:
                s["helm_hit"] += 1
            elif cls == 0 and pc[j] == 1:
                s["head_as_helmet"] += 1
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None, help="配合 --images 做评测")
    p.add_argument("--out", type=Path, default=ROOT / ".tmp" / "two_path", help="输出目录")
    p.add_argument("--bench", action="store_true", help="打印分阶段耗时")
    p.add_argument("--no-save", action="store_true", help="不落盘，只跑")
    p.add_argument("--eval", action="store_true", help="在带标签的帧目录上评测（过滤/不过滤各跑一遍）")
    p.add_argument("--det-weights", type=Path, default=DET_WEIGHTS)
    p.add_argument("--person-weights", type=Path, default=PERSON_WEIGHTS)
    p.add_argument("--person-imgsz", type=int, default=PERSON_IMGSZ)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if not args.video and not args.images:
        die("至少给 --video 或 --images")
    model = TwoPath(args.det_weights, args.person_weights, person_imgsz=args.person_imgsz)

    if args.eval:
        if not args.images or not args.labels:
            die("--eval 需要同时给 --images 和 --labels")
        echo_config("两路推理 · 评测", [
            ("图片", str(args.images)), ("标签", str(args.labels)),
            ("检测", f"{args.det_weights.name} @{IMGSZ}"),
            ("人物", f"{args.person_weights.name} @{args.person_imgsz}"),
        ])
        res = {}
        for flag, name in ((False, "不过滤"), (True, "过滤")):
            model.t_det.clear(); model.t_person.clear()
            s = eval_frames(model, args.images, args.labels, flag)
            n_h = s["head_gt"]; n_m = s["helm_gt"]
            res[name] = {
                "召回": f"{s['head_hit']}/{n_h} = {s['head_hit'] / max(1, n_h):.1%}",
                "误合规": f"{s['head_as_helmet']}/{n_h} = {s['head_as_helmet'] / max(1, n_h):.1%}",
                "合规召回": f"{s['helm_hit']}/{n_m} = {s['helm_hit'] / max(1, n_m):.1%}",
                "误检": f"{s['fp']}（{s['fp'] / max(1, len(list(args.images.glob('*.jpg')))):.2f}/帧）",
                "平均耗时": f"检测 {statistics.mean(model.t_det):.1f}ms + 人物 {statistics.mean(model.t_person):.1f}ms"
                            f" = {statistics.mean(model.t_det) + statistics.mean(model.t_person):.1f}ms",
            }
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if not args.video:
        die("--video 用于跑视频；只有 --images 时请加 --eval")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        die(f"打不开视频：{args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    limit = args.max_frames or total

    echo_config("两路推理 · 视频", [
        ("视频", f"{args.video.name}（{total} 帧 @ {fps:.0f} fps）"),
        ("检测", f"{args.det_weights.name} @{IMGSZ}"),
        ("人物", f"{args.person_weights.name} @{PERSON_IMGSZ}"),
        ("过滤", "开" if FILTER else "关"),
    ])

    writer = None
    out_path = None
    if not args.no_save:
        args.out.mkdir(parents=True, exist_ok=True)
        out_path = args.out / f"{args.video.stem}_two_path.mp4"

    total_t = []
    frames = 0
    bar = progress(total=limit, desc="推理", unit="帧", disable=args.quiet)
    while frames < limit:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        px, pc, per = model.run(frame, FILTER)
        total_t.append((time.perf_counter() - t0) * 1000)

        if not args.no_save:
            for b in per:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
            for b, c in zip(px, pc):
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if c == 0 else (0, 255, 0), 2)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)

        frames += 1
        bar.update(1)
        if args.bench and frames % 50 == 0 and hasattr(bar, "set_postfix_str"):
            bar.set_postfix_str(f"{statistics.mean(total_t[-50:]):.1f} ms/帧")
    bar.close()
    cap.release()
    if writer is not None:
        writer.release()

    if total_t:
        warm = total_t[10:] if len(total_t) > 20 else total_t
        wd = model.t_det[10:] if len(model.t_det) > 20 else model.t_det
        wp = model.t_person[10:] if len(model.t_person) > 20 else model.t_person
        print(f"\n处理 {frames} 帧（已跳过前 10 帧预热）")
        print(f"  端到端 ： 均值 {statistics.mean(warm):.1f} ms/帧   中位 {statistics.median(warm):.1f} ms"
              f"   P95 {sorted(warm)[int(len(warm) * 0.95) - 1]:.1f} ms  → {1000 / statistics.mean(warm):.1f} fps")
        print(f"  检测路 ： 均值 {statistics.mean(wd):.1f} ms")
        print(f"  人物路 ： 均值 {statistics.mean(wp):.1f} ms（imgsz {args.person_imgsz}）")
    if out_path and out_path.exists():
        print(f"  视频已存：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

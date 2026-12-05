#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成标注包：切时段 → 抽帧 → 模型预标注（可选人物归属过滤）→ 写 README 与清单。

产出目录：
    <out>/images/NNNN.jpg      抽出的帧
    <out>/labels/NNNN.txt      YOLO 预标注（0 head / 1 helmet），人工修正后即为真值
    <out>/classes.txt
    <out>/manifest.json        来源、时段、抽帧规则、每帧时间戳
    <out>/README.md            标注说明（可直接转发组员）

用法：
    python scripts/build_annotation_pack.py --video <视频> --start 0 --end 150 --num 150 \
        --out datasets/moira_train_150 --title "Moira 0—150 秒（训练用）"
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
VIDEO = Path(r"F:\qq\public_stock\Commons_Moira_Close_construction_workers_720p_CC-BY-SA-4.0.webm")
START_SEC = 0.0
END_SEC = 150.0
NUM_FRAMES = 150
OUT_DIR = ROOT / "datasets" / "moira_train_150"
TITLE = "Moira 0—150 秒（训练用，与回归集不重叠）"

DET_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
PERSON_WEIGHTS = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "yolo11s.pt"
IMGSZ = 1280
PERSON_IMGSZ = 960
PRE_CONF = 0.30
PERSON_FILTER = True
# ============================================================


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


README_TMPL = """# {title}

## 这是什么

从 `{video_name}` 的 **{start:.1f}—{end:.1f} 秒** 抽取 {num} 帧，用于**训练数据**（不是回归集）。

## ⚠️ 先看这一条：`labels/` 里已经有框了，但那是**模型的预标注，不是答案**

生成脚本会先跑一遍现役模型，把框填进 `labels/`，目的是省你们画框的时间。它有两个特点：

- **只保留了"挂在人身上"的框**（背景纹理误检已被过滤掉）；
- **一定会漏**——被树枝挡住的、深色便帽贴深色背景的，模型本来就看不见，而这恰恰是我们要补的数据。

所以：**每一帧都要逐个确认、删错框、补漏框，不能直接拿来训练。**

## 素材与许可

| 项 | 内容 |
|---|---|
| 源视频 | `{video_name}` |
| 许可证 | **CC BY-SA 4.0**（Wikimedia Commons），对外材料须署名 |
| 时间范围 | {start:.1f}—{end:.1f} 秒 |
| 抽帧 | 约每 {every:.2f} 秒 1 帧，共 {num} 帧 |
| 已排除 | 片头字幕/淡入转场帧放在 `excluded/`，**不用标**（文字和双重曝光会教坏模型） |

## 怎么标

规则以 [docs/标签规则.md](../../docs/标签规则.md) 为准，重点三条：

1. **同一颗头只能有一个框**：`helmet`（戴着劳保安全帽）或 `head`（没戴，含裸头、便帽、毛线帽、头巾、网兜帽、骑行盔）。
2. **框只框头/帽**，不框脖子和肩膀。
3. **安全帽拿在手里、放地上、挂墙上都不算 helmet**；那个人的头该标 `head` 就标 `head`。

**预标注的说明**：`labels/` 里的框来自现役模型，并**只保留了"挂在人身上"的框**（去掉了背景纹理误检）。
所以：**它很可能漏掉一些头，尤其是被树枝挡住的、深色便帽贴深色背景的**——这些正是我们要的数据，别只删框，记得补框。

## 验收标准

- [ ] 每帧都有同名 `.txt`（这一帧确实没人也要留空文件）
- [ ] 抽查 15 帧，漏标 ≤1 个/帧
- [ ] 没有同一颗头同时出现 `head` 和 `helmet`
- [ ] 没有把便帽/毛线帽/骑行盔标成 `helmet`
- [ ] 标完报三个数：总框数 / head 框数 / helmet 框数

## 别做的事

- ❌ 不要把这些帧混进回归集（回归集是 `datasets/regression_moira150`，时间从 153 秒开始）
- ❌ 不要把没修正的预标注直接当训练标签
- ❌ 不要删帧、改文件名（文件名和 txt 必须一一对应）

## 交回方式

打包 `images/` + `labels/` + 一个 `统计.txt`（三个数），命名 `标注_moira_train_150_<你的名字>_<日期>.zip`。
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=VIDEO)
    p.add_argument("--start", type=float, default=START_SEC)
    p.add_argument("--end", type=float, default=END_SEC)
    p.add_argument("--num", type=int, default=NUM_FRAMES)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--title", default=TITLE)
    p.add_argument("--no-prelabel", action="store_true")
    p.add_argument("--pre-conf", type=float, default=PRE_CONF)
    p.add_argument("--no-filter", action="store_true", help="预标注不做人物归属过滤")
    args = p.parse_args(argv)

    video = args.video.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not video.is_file():
        die(f"视频不存在：{video}")
    if args.end <= args.start:
        die("--end 必须大于 --start")

    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        die(f"打不开视频：{video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    every = (args.end - args.start) / args.num

    echo_config("标注包", [
        ("视频", f"{video.name}（{total} 帧 @ {fps:.0f} fps）"),
        ("时段", f"{args.start:.1f}—{args.end:.1f} 秒，抽 {args.num} 帧（每 {every:.2f} 秒一帧）"),
        ("输出", str(out)),
        ("预标注", "关" if args.no_prelabel else f"开（conf {args.pre_conf}，{'不过滤' if args.no_filter else '人物归属过滤'}）"),
    ])

    times = [args.start + (i + 0.5) * every for i in range(args.num)]
    frames = []
    bar = progress(times, desc="抽帧", unit="帧")
    for i, t in enumerate(bar):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"{i:04d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        frames.append({"name": name, "t_sec": round(t, 2), "idx": int(t * fps)})
    bar.close()
    cap.release()

    if not frames:
        die("没抽到任何帧，检查时间范围")
    print(f"抽帧完成：{len(frames)} 张")

    n_head = n_helm = 0
    if not args.no_prelabel:
        require_torch("预标注")
        from ultralytics import YOLO

        det = YOLO(str(DET_WEIGHTS))
        per = YOLO(str(PERSON_WEIGHTS))
        bar = progress(frames, desc="预标注", unit="帧")
        for fr in bar:
            img = cv2.imdecode(np.fromfile(str(out / "images" / f"{fr['name']}.jpg"), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            r = det.predict(img, imgsz=IMGSZ, conf=args.pre_conf, verbose=False)[0]
            lines = []
            if len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy().astype(float)
                cls = r.boxes.cls.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy().astype(float)
                if args.no_filter:
                    keep = np.ones(len(xyxy), bool)
                else:
                    rp = per.predict(img, imgsz=PERSON_IMGSZ, conf=0.25, classes=[0], verbose=False)[0]
                    pb = rp.boxes.xyxy.cpu().numpy().astype(float)
                    keep = iou_mat(xyxy, pb).max(axis=1) > 0.01 if len(pb) else np.zeros(len(xyxy), bool)
                # 跨类别去重：同一颗头不能既 head 又 helmet（预标注常见），按置信度保留一个
                idx = np.where(keep)[0]
                picked: list[int] = []
                for i in idx[np.argsort(-conf[idx])]:
                    if all(iou_mat(xyxy[i:i + 1], xyxy[j:j + 1])[0, 0] <= 0.7 for j in picked):
                        picked.append(int(i))
                h, w = img.shape[:2]
                for i in picked:
                    b, c = xyxy[i], cls[i]
                    x1, y1, x2, y2 = b
                    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                    bw, bh = (x2 - x1) / w, (y2 - y1) / h
                    lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    if c == 0:
                        n_head += 1
                    else:
                        n_helm += 1
            (out / "labels" / f"{fr['name']}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        bar.close()

    (out / "classes.txt").write_text("head\nhelmet\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "source": str(video), "fps": fps, "start_sec": args.start, "end_sec": args.end,
        "num_frames": len(frames), "interval_sec": round(every, 3),
        "prelabel": not args.no_prelabel, "person_filter": (not args.no_filter) and (not args.no_prelabel),
        "frames": frames,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "README.md").write_text(README_TMPL.format(
        title=args.title, video_name=video.name, start=args.start, end=args.end,
        num=len(frames), every=every), encoding="utf-8")

    print(f"\n输出目录：{out}")
    print(f"  images/ {len(frames)} 张    labels/ {len(list((out / 'labels').glob('*.txt')))} 个")
    if not args.no_prelabel:
        print(f"  预标注框：head {n_head}、helmet {n_helm}")
        print("  注意：预标注只保留挂在人身上的框，可能漏；标注时必须补")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

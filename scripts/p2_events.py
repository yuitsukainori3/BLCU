#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P2 Demo：视频 → 跟踪 → 事件 → events.json + 抓拍图 + 静态网页。

流程
----
1. person 用 COCO 权重 + ByteTrack 跟踪，给每个人一个 track_id；
2. head/helmet 用现役权重检测，按「与 person 框有重叠」归属到人；
3. 每人维护最近 15 帧的状态（1=没戴 / 0=戴了）；
4. 窗口内 ≥60% 判「没戴」→ 生成事件；同一 track 冷却 30 秒；
5. 生成事件时存一张抓拍（person 框外扩 25%）；
6. 输出 events.json / captures/ / index.html。

用法
----
    python scripts/p2_events.py --video <mp4> --start 512 --end 540 \
        --out demo/p2_demo --camera moira

    python scripts/p2_events.py --video <mp4> --max-frames 300 --no-html
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from _ui import die, echo_config, progress, require_torch  # noqa: E402
from app.evt import EventDeduper, capture_region  # noqa: E402
from app.roi import allowed as roi_allowed  # noqa: E402
from app.roi import load as roi_load  # noqa: E402

# ==================== 判定参数（写死，不中途改） ====================
DET_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
PERSON_WEIGHTS = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "yolo11s.pt"
IMGSZ = 1280
PERSON_IMGSZ = 960
CONF = 0.25
PERSON_CONF = 0.30
DEVICE = "0"

WINDOW = 15                 # 判定窗口（帧）
VIOLATION_RATIO = 0.60      # 窗口内「没戴」比例
COOLDOWN_SEC = 30.0         # 同一 track 冷却
CAPTURE_PAD = 0.25          # 抓拍外扩比例
DEDUPE_SEC = 30.0           # 跨轨迹去重的时间窗（秒）
DEDUPE_IOU = 0.3            # 两个人框重叠多少算同一个人
MIN_TRACK_FRAMES = 15       # 轨迹至少出现这么久才判（防一闪而过）
MIN_PERSON_H_RATIO = 0.08   # 人体框高度至少占画面 8%，太小的不算（避免把远处杂物当人）
# ============================================================


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


class SimpleTracker:
    """极简 IoU 跟踪器：给每个 person 框分配一个跨帧稳定的 id。

    为什么不直接用 ByteTrack：`ultralytics` 的 ByteTrack 依赖 `lap` 包，
    本机环境装不上（无外网）。演示阶段用贪心 IoU 匹配够用；
    正式版请 `pip install lap` 后换回 `model.track(tracker="bytetrack.yaml")`。
    """

    def __init__(self, iou_thr: float = 0.3, max_age: int = 30):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.tracks: dict[int, dict] = {}
        self._next_id = 1

    def update(self, boxes: np.ndarray, frame_idx: int) -> list[int]:
        alive = {tid: t for tid, t in self.tracks.items() if frame_idx - t["last"] <= self.max_age}
        assigned: list[int] = [-1] * len(boxes)
        if len(boxes) and alive:
            tids = list(alive)
            tboxes = np.array([alive[t]["box"] for t in tids], dtype=float)
            m = iou_mat(boxes, tboxes)
            used_t, used_b = set(), set()
            for flat in np.argsort(-m, axis=None):
                i, j = divmod(int(flat), m.shape[1])
                if i in used_b or j in used_t or m[i, j] < self.iou_thr:
                    continue
                assigned[i] = tids[j]
                used_b.add(i); used_t.add(j)
                alive[tids[j]]["box"] = boxes[i]
                alive[tids[j]]["last"] = frame_idx
        for i, box in enumerate(boxes):
            if assigned[i] == -1:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = {"box": box, "last": frame_idx}
                assigned[i] = tid
        for tid in list(self.tracks):
            if frame_idx - self.tracks[tid]["last"] > self.max_age:
                del self.tracks[tid]
        return assigned


HTML_TMPL = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>安全帽违规事件 · P2 Demo</title>
<style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:24px;background:#f6f7f9;color:#222}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#666;font-size:13px;margin-bottom:18px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
.card{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;overflow:hidden;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
.card img{{width:100%;display:block;background:#eee}}
.meta{{padding:10px 12px;font-size:13px;line-height:1.7}}
.tag{{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:#ffece8;color:#c0392b}}
.tag.ok{{background:#e8f6ee;color:#1e8449}}
.empty{{padding:40px;text-align:center;color:#888}}
</style></head><body>
<h1>安全帽违规事件</h1>
<div class="sub">共 {n} 条 · 摄像头 {camera} · 判定：{window} 帧窗口内 ≥{ratio:.0%} 未戴帽 · 同人冷却 {cooldown:.0f}s</div>
<div class="grid">{cards}</div>
</body></html>"""

CARD_TMPL = """<div class="card"><img src="{capture}" alt="event {eid}">
<div class="meta"><b>#{eid}</b> <span class="tag">未戴安全帽</span><br>
时间：{t:.2f}s　轨迹：{tid}<br>
帧：{f0} — {f1}　判定比例：{ratio:.0%}</div></div>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--start", type=float, default=0.0, help="起始秒")
    p.add_argument("--end", type=float, default=0.0, help="结束秒（0=到结尾）")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "demo" / "p2_demo")
    p.add_argument("--camera", default="cam1")
    p.add_argument("--roi", type=Path, default=None,
                   help="ROI 文件（JSON）；给了就只报中心落在多边形内的人")
    p.add_argument("--head-conf", type=float, default=CONF,
                   help="头/帽检测的置信度阈值（默认 0.25；调高可压掉低置信误报，但会掉召回）")
    p.add_argument("--dedupe-iou", type=float, default=DEDUPE_IOU,
                   help="跨轨迹去重的 IoU 阈值（默认 0.3；调低更容易合并同一个人）")
    p.add_argument("--no-html", action="store_true")
    p.add_argument("--tracker", choices=["auto", "bytetrack", "simple"], default="auto",
                   help="auto = 装了 lap 就用 ByteTrack，否则退回简易 IoU 跟踪")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    video = args.video.expanduser().resolve()
    if not video.is_file():
        die(f"视频不存在：{video}")
    out = args.out.expanduser().resolve()
    (out / "captures").mkdir(parents=True, exist_ok=True)
    roi_data = roi_load(args.roi.expanduser().resolve()) if args.roi else {"cameras": {}}
    if roi_data.get("cameras"):
        cam = roi_data["cameras"].get(args.camera)
        if cam and cam.get("enabled"):
            print(f"  ROI：已启用（{len(cam.get('points', []))} 个点）")
        else:
            print(f"  ROI：文件里没有启用的 {args.camera} 配置，按不过滤处理")

    echo_config("P2 Demo · 事件提取", [
        ("视频", video.name),
        ("时段", f"{args.start:.1f}s — {'结尾' if not args.end else f'{args.end:.1f}s'}"),
        ("输出", str(out)),
        ("判定", f"窗口 {WINDOW} 帧 / 比例 ≥{VIOLATION_RATIO:.0%} / 冷却 {COOLDOWN_SEC:.0f}s"),
    ])

    require_torch("P2 Demo")
    from ultralytics import YOLO

    person = YOLO(str(PERSON_WEIGHTS))
    det = YOLO(str(DET_WEIGHTS))
    tracker = SimpleTracker()

    # ByteTrack 需要 lap；装上了就用真的，没装就退回简易 IoU 跟踪
    use_bytetrack = args.tracker == "bytetrack"
    if args.tracker == "auto":
        try:
            import lap  # noqa: F401
            use_bytetrack = True
        except ImportError:
            use_bytetrack = False
    print(f"  跟踪器：{'ByteTrack' if use_bytetrack else 'SimpleTracker（简易 IoU，未装 lap）'}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        die("打不开视频")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f_start = int(args.start * fps)
    f_end = int(args.end * fps) if args.end else total
    if args.max_frames:
        f_end = min(f_end, f_start + args.max_frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    cooldown_frames = int(COOLDOWN_SEC * fps)
    deduper = EventDeduper(dedupe_sec=DEDUPE_SEC, iou_thr=args.dedupe_iou, fps=fps)
    states: dict[int, deque] = {}
    last_event: dict[int, int] = {}
    events: list[dict] = []
    t_all: list[float] = []
    frame_idx = f_start
    seen_tracks: set[int] = set()

    bar = progress(total=max(1, f_end - f_start), desc="处理", unit="帧", disable=args.quiet)
    while frame_idx < f_end:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        # --- 人：跟踪 ---
        if use_bytetrack:
            rp = person.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                              conf=PERSON_CONF, imgsz=PERSON_IMGSZ, device=DEVICE, verbose=False)[0]
            pboxes = rp.boxes.xyxy.cpu().numpy().astype(float) if len(rp.boxes) else np.zeros((0, 4))
            if rp.boxes.id is None:
                pboxes, pids = np.zeros((0, 4)), []
            else:
                pids = rp.boxes.id.int().tolist()
        else:
            rp = person.predict(frame, imgsz=PERSON_IMGSZ, conf=PERSON_CONF, classes=[0],
                                device=DEVICE, verbose=False)[0]
            pboxes = rp.boxes.xyxy.cpu().numpy().astype(float) if len(rp.boxes) else np.zeros((0, 4))
            pids = tracker.update(pboxes, frame_idx)
        if len(pboxes):
            keep = (pboxes[:, 3] - pboxes[:, 1]) >= MIN_PERSON_H_RATIO * frame.shape[0]
            pboxes = pboxes[keep]
            pids = [p for p, k in zip(pids, keep) if k]
        # --- ROI：只保留中心落在工地多边形内的人 ---
        if len(pboxes) and roi_data.get("cameras"):
            h_img, w_img = frame.shape[:2]
            keep = [roi_allowed(roi_data, args.camera, (b[0] + b[2]) / 2 / w_img, (b[1] + b[3]) / 2 / h_img)
                    for b in pboxes]
            pboxes = pboxes[keep]
            pids = [p for p, k in zip(pids, keep) if k]

        # --- 头/帽：检测 ---
        rd = det.predict(frame, imgsz=IMGSZ, conf=args.head_conf, device=DEVICE, verbose=False)[0]
        hboxes = rd.boxes.xyxy.cpu().numpy().astype(float) if len(rd.boxes) else np.zeros((0, 4))
        hcls = rd.boxes.cls.cpu().numpy().astype(int) if len(rd.boxes) else np.zeros(0, int)

        # --- 归属：头/帽框挂到 person 上 ---
        if len(pids) and len(hboxes):
            m = iou_mat(hboxes, pboxes)
            owner = m.argmax(axis=1)
            owned = m.max(axis=1) > 0.01
        else:
            owner = np.zeros(0, int); owned = np.zeros(0, bool)

        for i, pid in enumerate(pids):
            seen_tracks.add(pid)
            dq = states.setdefault(pid, deque(maxlen=WINDOW))
            idxs = np.where(owned & (owner == i))[0] if len(owned) else np.zeros(0, int)
            if len(idxs) == 0:
                continue                      # 这一帧看不清这个人，不更新状态
            vals = hcls[idxs]
            dq.append(1 if (vals == 0).any() else 0)

            if (len(dq) >= WINDOW and statistics.mean(dq) >= VIOLATION_RATIO
                    and frame_idx - last_event.get(pid, -10 ** 9) > cooldown_frames
                    and pid in seen_tracks):
                x1, y1, x2, y2 = pboxes[i]
                hh, ww = frame.shape[:2]
                bbox = [x1 / ww, y1 / hh, x2 / ww, y2 / hh]
                # 跨轨迹去重：同一个人换了 track_id 也只报一次
                if deduper.is_duplicate(frame_idx, bbox):
                    last_event[pid] = frame_idx
                    continue
                deduper.add(frame_idx, bbox)
                eid = len(events) + 1
                head_boxes = [hboxes[j] for j in idxs]
                cx1, cy1, cx2, cy2 = capture_region(pboxes[i], head_boxes, frame.shape, CAPTURE_PAD)
                cap_name = f"captures/{eid:04d}.jpg"
                cv2.imwrite(str(out / cap_name), frame[cy1:cy2, cx1:cx2])
                events.append({
                    "event_id": eid, "camera": args.camera, "track_id": int(pid),
                    "start_frame": int(frame_idx - WINDOW + 1), "end_frame": int(frame_idx),
                    "start_sec": round((frame_idx - WINDOW + 1) / fps, 2),
                    "end_sec": round(frame_idx / fps, 2),
                    "ratio": round(float(statistics.mean(dq)), 2),
                    "capture": cap_name, "status": "open",
                    "bbox": [round(v, 4) for v in bbox],
                })
                last_event[pid] = frame_idx

        t_all.append((time.perf_counter() - t0) * 1000)
        frame_idx += 1
        bar.update(1)
    bar.close()
    cap.release()

    warm = t_all[10:] if len(t_all) > 20 else t_all
    summary = {
        "video": video.name, "camera": args.camera, "fps": fps,
        "start_sec": args.start, "frames": frame_idx - f_start,
        "tracks": len(seen_tracks), "events": len(events),
        "ms_per_frame": round(statistics.mean(warm), 1) if warm else None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "events.json").write_text(json.dumps(summary | {"items": events}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    if not args.no_html:
        cards = "".join(CARD_TMPL.format(capture=e["capture"], eid=e["event_id"], t=e["start_sec"],
                                         tid=e["track_id"], f0=e["start_frame"], f1=e["end_frame"],
                                         ratio=e["ratio"]) for e in events)
        if not cards:
            cards = '<div class="empty">这段视频没有产生事件</div>'
        (out / "index.html").write_text(HTML_TMPL.format(
            n=len(events), camera=args.camera, window=WINDOW, ratio=VIOLATION_RATIO,
            cooldown=COOLDOWN_SEC, cards=cards), encoding="utf-8")

    print(f"\n处理 {summary['frames']} 帧，跟踪到 {summary['tracks']} 个人，产生 {summary['events']} 条事件")
    print(f"  平均耗时 {summary['ms_per_frame']} ms/帧")
    print(f"  事件清单 {out / 'events.json'}")
    if not args.no_html:
        print(f"  网页     {out / 'index.html'}（双击打开）")
    for e in events[:5]:
        print(f"    #{e['event_id']}  {e['start_sec']}s—{e['end_sec']}s  track {e['track_id']}  比例 {e['ratio']:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""实时推理线程：读视频 → 两路检测 → ByteTrack → 事件判定 → 画框 → JPEG 帧。

设计：
- 后台线程循环播放（到结尾自动回到开头），持续更新 self.latest（最新一帧 JPEG）；
- 网页通过 /api/stream 读最新帧，多个客户端不会重复跑推理；
- 每产生一条事件，写库并抓拍，网页轮询 /api/events 就能看到。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# 判定参数（与 scripts/p2_events.py 保持一致）
WINDOW = 15
VIOLATION_RATIO = 0.60
COOLDOWN_SEC = 30.0
CAPTURE_PAD = 0.25
MIN_PERSON_H_RATIO = 0.08

IMGSZ = 1280
PERSON_IMGSZ = 960
CONF = 0.25
PERSON_CONF = 0.30


from .evt import EventDeduper, capture_region


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


class LiveWorker(threading.Thread):
    def __init__(self, video: Path, det_weights: Path, person_weights: Path,
                 camera: str = "moira", device: str = "0", on_event=None,
                 start_sec: float = 0.0, seg_len: float = 0.0):
        super().__init__(daemon=True)
        self.video = Path(video)
        self.det_weights = Path(det_weights)
        self.person_weights = Path(person_weights)
        self.camera = camera
        self.device = device
        self.on_event = on_event
        self.start_sec = float(start_sec)
        self.seg_len = float(seg_len)
        self.roi: dict = {"cameras": {}}      # 由 API 更新，判定前按 ROI 过滤
        self.conf = CONF                      # 可由设置页调整
        self.cooldown_sec = COOLDOWN_SEC
        self.min_person_h = MIN_PERSON_H_RATIO
        self._deduper = EventDeduper(dedupe_sec=30.0, iou_thr=0.3, fps=30.0)

        self.latest: bytes | None = None
        self.latest_id = 0
        self._lock = threading.Lock()
        self._running = False
        self.fps_real = 0.0
        self.events_emitted = 0

        self._det = None
        self._person = None
        self._tracker = None
        self._states: dict[int, deque] = {}
        self._last: dict[int, int] = {}

    # ---------- 初始化模型（放到线程里，避免阻塞启动） ----------
    def _ensure_models(self):
        if self._det is not None:
            return
        from ultralytics import YOLO

        from .live_tracker import SimpleTracker

        self._det = YOLO(str(self.det_weights))
        self._person = YOLO(str(self.person_weights))
        self._tracker = SimpleTracker()
        # 预热：第一次推理包含 CUDA/引擎初始化，先跑一张空图把它吃掉
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        self._person.predict(dummy, imgsz=PERSON_IMGSZ, device=self.device, verbose=False)
        self._det.predict(dummy, imgsz=IMGSZ, device=self.device, verbose=False)
        # 顺便把 ByteTrack 初始化也吃掉（第一次 track 调用很慢）
        self._person.track(dummy, persist=True, tracker="bytetrack.yaml", classes=[0],
                           conf=PERSON_CONF, imgsz=PERSON_IMGSZ, device=self.device, verbose=False)

    def run(self):
        self._running = True
        self._ensure_models()
        cap = cv2.VideoCapture(str(self.video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cooldown = int(self.cooldown_sec * fps)
        self._deduper = EventDeduper(dedupe_sec=30.0, iou_thr=0.3, fps=fps)
        start_f = int(self.start_sec * fps)
        end_f = start_f + int(self.seg_len * fps) if self.seg_len > 0 else total
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        frame_idx = start_f
        t_prev = time.perf_counter()
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok or frame_idx >= end_f:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                    frame_idx = start_f
                    self._states.clear()
                    self._last.clear()
                    continue
                frame_idx += 1

                # person + 跟踪
                rp = self._person.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                                        conf=PERSON_CONF, imgsz=PERSON_IMGSZ, device=self.device, verbose=False)[0]
                if rp.boxes.id is None:
                    pboxes, pids = np.zeros((0, 4)), []
                else:
                    pboxes = rp.boxes.xyxy.cpu().numpy().astype(float)
                    pids = rp.boxes.id.int().tolist()
                if len(pboxes):
                    keep = (pboxes[:, 3] - pboxes[:, 1]) >= self.min_person_h * frame.shape[0]
                    pboxes = pboxes[keep]
                    pids = [p for p, k in zip(pids, keep) if k]
                # ROI：只保留中心落在工地多边形内的人（挡掉马路上的路人）
                if len(pboxes) and self.roi.get("cameras"):
                    from .roi import allowed

                    h_img, w_img = frame.shape[:2]
                    keep = []
                    for b in pboxes:
                        cx = (b[0] + b[2]) / 2 / w_img
                        cy = (b[1] + b[3]) / 2 / h_img
                        keep.append(allowed(self.roi, self.camera, cx, cy))
                    pboxes = pboxes[keep]
                    pids = [p for p, k in zip(pids, keep) if k]

                # head/helmet
                rd = self._det.predict(frame, imgsz=IMGSZ, conf=self.conf, device=self.device, verbose=False)[0]
                hboxes = rd.boxes.xyxy.cpu().numpy().astype(float) if len(rd.boxes) else np.zeros((0, 4))
                hcls = rd.boxes.cls.cpu().numpy().astype(int) if len(rd.boxes) else np.zeros(0, int)

                owner = np.zeros(0, int); owned = np.zeros(0, bool)
                if len(pids) and len(hboxes):
                    m = iou_mat(hboxes, pboxes)
                    owner = m.argmax(axis=1); owned = m.max(axis=1) > 0.01

                # 状态 + 事件
                for i, pid in enumerate(pids):
                    dq = self._states.setdefault(pid, deque(maxlen=WINDOW))
                    idxs = np.where(owned & (owner == i))[0] if len(owned) else np.zeros(0, int)
                    if len(idxs):
                        dq.append(1 if (hcls[idxs] == 0).any() else 0)
                    if (len(dq) >= WINDOW and float(np.mean(dq)) >= VIOLATION_RATIO
                            and frame_idx - self._last.get(pid, -10 ** 9) > cooldown):
                        x1, y1, x2, y2 = pboxes[i]
                        hh, ww = frame.shape[:2]
                        bbox = [x1 / ww, y1 / hh, x2 / ww, y2 / hh]
                        self._last[pid] = frame_idx
                        if self._deduper.is_duplicate(frame_idx, bbox):
                            continue
                        self._deduper.add(frame_idx, bbox)
                        self.events_emitted += 1
                        head_boxes = [hboxes[j] for j in idxs] if len(idxs) else []
                        self._emit(frame, pboxes[i], head_boxes, pids[i], frame_idx, fps, float(np.mean(dq)))

                # 画框
                for b in pboxes:
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), 1)
                for b, c in zip(hboxes, hcls):
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if c == 0 else (0, 220, 0), 2)
                cv2.putText(frame, f"{self.camera}  live", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                ok2, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if ok2:
                    with self._lock:
                        self.latest = jpg.tobytes()
                        self.latest_id += 1
                now = time.perf_counter()
                self.fps_real = 0.9 * self.fps_real + 0.1 * (1.0 / max(1e-6, now - t_prev)) if self.fps_real else 1.0 / max(1e-6, now - t_prev)
                t_prev = now
        finally:
            cap.release()

    def _emit(self, frame, pbox, head_boxes, pid, frame_idx, fps, ratio):
        if self.on_event is None:
            return
        hh, ww = frame.shape[:2]
        cx1, cy1, cx2, cy2 = capture_region(pbox, head_boxes, frame.shape, CAPTURE_PAD)
        x1, y1, x2, y2 = pbox
        self.on_event({
            "camera": self.camera, "track_id": int(pid),
            "start_frame": int(frame_idx - WINDOW + 1), "end_frame": int(frame_idx),
            "start_sec": round((frame_idx - WINDOW + 1) / fps, 2), "end_sec": round(frame_idx / fps, 2),
            "ratio": round(ratio, 2), "status": "open",
            "bbox": [round(x1 / ww, 4), round(y1 / hh, 4), round(x2 / ww, 4), round(y2 / hh, 4)],
        }, frame[cy1:cy2, cx1:cx2])

    def set_roi(self, data: dict) -> None:
        """由 API 调用：更新工地范围。传空字典等于关闭过滤。"""
        self.roi = data if isinstance(data, dict) and data.get("cameras") else {"cameras": {}}

    def apply_settings(self, s: dict) -> None:
        """由设置页调用：更新阈值（下一帧生效）。"""
        if not isinstance(s, dict):
            return
        for key, attr in (("conf", "conf"), ("cooldown_sec", "cooldown_sec"), ("min_person_h", "min_person_h")):
            if key in s:
                try:
                    setattr(self, attr, float(s[key]))
                except (TypeError, ValueError):
                    pass

    def stop(self):
        self._running = False


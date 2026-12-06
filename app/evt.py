# -*- coding: utf-8 -*-
"""事件后处理小工具：跨轨迹去重 + 抓拍范围（保证头在框里）。

为什么要跨轨迹去重
------------------
跟踪断了会换新 track_id，同一个人被报 3 次。冷却是按 track 的，拦不住。
这里改成按「空间重叠 + 时间接近」合并：30 秒内、两个事件的人框 IoU ≥0.3 视为同一人。
"""

from __future__ import annotations

import numpy as np


def _iou(a, b) -> float:
    """a/b 为归一化 [x1, y1, x2, y2]。"""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class EventDeduper:
    """跨轨迹去重：同一个人（空间重叠）在 DEDUPE_SEC 内只报一次。"""

    def __init__(self, dedupe_sec: float = 30.0, iou_thr: float = 0.3, fps: float = 30.0):
        self.window = dedupe_sec * fps
        self.iou_thr = iou_thr
        self.recent: list[tuple[float, list[float]]] = []   # (frame_idx, bbox)

    def is_duplicate(self, frame_idx: float, bbox: list[float]) -> bool:
        self.recent = [(f, b) for f, b in self.recent if frame_idx - f <= self.window]
        return any(_iou(bbox, b) >= self.iou_thr for _, b in self.recent)

    def add(self, frame_idx: float, bbox: list[float]) -> None:
        self.recent.append((frame_idx, bbox))


def capture_region(person_box, head_boxes, shape, pad: float = 0.25):
    """抓拍范围 = 人框 ∪ 归属到头/帽的框，再外扩 pad，并裁到画面内。

    person_box: (x1, y1, x2, y2) 像素
    head_boxes: list[(x1, y1, x2, y2)] 像素（可以为空）
    """
    x1, y1, x2, y2 = person_box
    for hb in head_boxes:
        x1 = min(x1, hb[0]); y1 = min(y1, hb[1])
        x2 = max(x2, hb[2]); y2 = max(y2, hb[3])
    w = x2 - x1
    h = y2 - y1
    H, W = shape[:2]
    cx1 = int(max(0, x1 - w * pad)); cy1 = int(max(0, y1 - h * pad))
    cx2 = int(min(W, x2 + w * pad)); cy2 = int(min(H, y2 + h * pad))
    return cx1, cy1, cx2, cy2
